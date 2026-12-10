#!/usr/bin/env python3
"""Compare CPU and CUDA RUN using identical persisted matrices."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import random
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import time

# Protocol helpers are in the same directory.
from validate_nnsd import send, receive, TRAIN, RUN, ERROR, FINISHED



def generate(path, width, outputs, count, seed):
    rng = random.Random(seed)
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        for _ in range(count):
            inputs = [rng.randrange(-1000, 1001) / 1000 for _ in range(width)]
            targets = [inputs[j] + 0.5 * inputs[j + 1] for j in range(outputs)]
            writer.writerow((targets if outputs else []) + inputs)


def job(root, architecture, kind, source, timeout, categorical=False):
    netid = secrets.randbelow(900000000) + 100000000
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen(32)
        packet = dict(packetType=kind, netID=netid, ccode=0, status='',
                      src='127.0.0.1', dest='127.0.0.1',
                      neurons=list(architecture) + [0] * (8-len(architecture)),
                      layers=len(architecture), callbackPort=listener.getsockname()[1],
                      infile='/' + source.name, mtxfile='/model.mtx', outfile='/output.csv',
                      stsfile='/stats.csv', failedfactsfile='/failed.csv',
                      inputFileHasHeader=0, groundTruthFirst=int(kind == TRAIN),
                      categoricalOutput=int(categorical), outputLabelFirst=0, activationFunction=0,
                      learningRate=0.01, momentum=0.0, trainingSuccessPercentage=100,
                      trainingTimeout=timeout, maxEpochs=1, useAdam=0,
                      dropoutRate=0.0, weightDecay=0.0, nudgeAmount=0.0)
        if kind == TRAIN and not categorical:
            packet['outputTolerances'] = [0.0] * architecture[-1]
        for name in ('output.csv', 'stats.csv', 'failed.csv'):
            (root / name).unlink(missing_ok=True)
        started = time.monotonic()
        with socket.create_connection(('127.0.0.1', 2122), timeout=timeout) as conn:
            send(conn, packet)
            ack = receive(conn)
        if ack.get('ccode') != 0:
            raise RuntimeError(ack)
        deadline = started + timeout
        while time.monotonic() < deadline:
            listener.settimeout(max(0.001, deadline-time.monotonic()))
            with listener.accept()[0] as conn:
                conn.settimeout(30)
                reply = receive(conn)
                send(conn, reply)
            if reply.get('netID') != netid:
                continue
            if reply.get('ccode', 0) or reply.get('packetType') == ERROR:
                raise RuntimeError(reply)
            if reply.get('packetType') == FINISHED:
                return netid, (time.monotonic()-started)*1000
        raise TimeoutError(netid)


def timing(log, offset, netid, rows):
    with log.open('rb') as stream:
        stream.seek(offset)
        messages = stream.read().decode(errors='replace')
    result = {}
    for label in ('SETUP', 'TIMING'):
        matches = re.findall(rf'RUN {label} netID={netid} ([^\n]+)', messages)
        if len(matches) != 1:
            raise RuntimeError(f'missing or duplicate RUN {label} for {netid}')
        result.update({key: float(value) for key, value in re.findall(r'(\w+)=([0-9.]+)', matches[0])})
    if result.pop('rows') != rows:
        raise RuntimeError('timing row count mismatch')
    return result


from contextlib import contextmanager

@contextmanager
def daemon(binary, root, backend):
    config = root / 'nnsd.conf'
    config.write_text('runAsDaemon=false\n')
    env = os.environ.copy()
    env['NNSD_INFERENCE_BACKEND'] = backend
    if backend == 'CPU':
        env['CUDA_VISIBLE_DEVICES'] = ''
    with (root / 'daemon.log').open('w') as stream:
        process = subprocess.Popen([str(binary), '-config', str(config),
                                    '-mountPoint', str(root), '-networkInterface',
                                    'lo', '-restPort', '0'], stdout=stream,
                                   stderr=stream, env=env)
        try:
            deadline = time.monotonic() + 20
            while True:
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError('daemon startup failed')
                try:
                    with socket.create_connection(('127.0.0.1', 2122), timeout=1):
                        break
                except OSError:
                    time.sleep(.1)
            yield
        except Exception:
            print((root / 'daemon.log').read_text(errors='replace')[-16000:], file=sys.stderr)
            raise
        finally:
            process.kill()
            process.wait(timeout=10)


def read_output(path, source, arch, categorical):
    with path.open() as stream:
        reader = csv.reader(stream)
        header = [f'Input{i}' for i in range(arch[0])] + (
            ['PredictedClass'] if categorical else [f'Output{i}' for i in range(arch[-1])])
        actual_header = next(reader)
        if actual_header != header:
            raise ValueError(f'unexpected RUN header: expected {header!r}, got {actual_header!r}')
        data = list(reader)
    with source.open() as stream:
        inputs = list(csv.reader(stream))
    if len(data) != len(inputs):
        raise ValueError('RUN row count mismatch')
    outputs = []
    for index, (row, original) in enumerate(zip(data, inputs)):
        if len(row) != len(header):
            raise ValueError(f'wrong output width at {index}')
        values = list(map(float, row))
        if not all(map(math.isfinite, values)):
            raise ValueError(f'nonfinite value at {index}')
        if any(not math.isclose(a, float(b), abs_tol=2e-6, rel_tol=1e-6)
               for a, b in zip(values[:arch[0]], original)):
            raise ValueError(f'input order/value mismatch at {index}')
        result = values[arch[0]:]
        if categorical and result[0] not in range(max(2, arch[-1])):
            raise ValueError(f'invalid class at {index}')
        outputs.append(result)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--timeout', type=int, default=120)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    log = Path('/opt/neural/logs/nns.log')
    counts = (1, 255, 256, 257, 511, 512, 513, 10000, 1)
    cases = [('scalar', (8, 16, 1), False), ('multi', (8, 16, 8, 3), False),
             ('binary', (8, 16, 1), True), ('multiclass', (8, 16, 8, 3), True)]
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('0.0.0.0', 2122))
    with tempfile.TemporaryDirectory(prefix='nnsd-equivalence-') as directory:
        root = Path(directory)
        for name, arch, categorical in cases:
            matrix = root / 'model.mtx'
            matrix.unlink(missing_ok=True)
            source = root / 'train.csv'
            if categorical:
                rng = random.Random(1234)
                with source.open('w') as stream:
                    writer = csv.writer(stream, lineterminator='\n')
                    for i in range(96):
                        label = i % max(2, arch[-1])
                        writer.writerow([label] + [rng.uniform(-1, 1) for _ in range(arch[0])])
            else:
                generate(source, arch[0], arch[-1], 96, 1234)
            baseline = []
            for backend in ('CPU', 'CUDA'):
                with daemon(binary, root, backend):
                    if backend == 'CPU':
                        job(root, arch, TRAIN, source, args.timeout, categorical)
                        digest = hashlib.sha256(matrix.read_bytes()).digest()
                    for index, count in enumerate(counts):
                        run = root / 'run.csv'
                        generate(run, arch[0], 0, count, 5678 + index)
                        offset = log.stat().st_size
                        netid, _ = job(root, arch, RUN, run, args.timeout, categorical)
                        timing(log, offset, netid, count)
                        with log.open('rb') as stream:
                            stream.seek(offset)
                            messages = stream.read().decode(errors='replace')
                        if re.findall(r'RUN backend=(CPU|CUDA)', messages) != [backend]:
                            raise RuntimeError(f'backend not confirmed: {backend}, {netid}')
                        actual = read_output(root / 'output.csv', run, arch, categorical)
                        if hashlib.sha256(matrix.read_bytes()).digest() != digest:
                            raise RuntimeError('RUN modified matrix')
                        if backend == 'CPU':
                            baseline.append(actual)
                        else:
                            max_error = 0.0
                            for row, (expected, observed) in enumerate(zip(baseline[index], actual)):
                                for a, b in zip(expected, observed):
                                    max_error = max(max_error, abs(a-b))
                                    if not (a == b if categorical else math.isclose(a, b, abs_tol=1e-5, rel_tol=1e-5)):
                                        raise ValueError(f'{name} {count} row {row}: CPU {a}, CUDA {b}')
                            print(f'PASS {name} rows={count} max_abs_error={max_error:.9g}', flush=True)
    print('PASS: all 36 CPU/CUDA comparisons')


if __name__ == '__main__':
    main()
