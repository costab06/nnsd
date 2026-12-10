#!/usr/bin/env python3
"""Measure CPU or CUDA NNSD RUN throughput using a dedicated local daemon."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'validation'))
from validate_nnsd import send, receive, TRAIN, RUN, ERROR, FINISHED

ARCHITECTURES = [(16, 32, 4), (64, 128, 128, 4),
                 (128, 512, 512, 512, 8), (256, 1024, 1024, 1024, 16)]


def generate(path, width, outputs, count, seed):
    rng = random.Random(seed)
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        for _ in range(count):
            inputs = [rng.randrange(-1000, 1001) / 1000 for _ in range(width)]
            targets = [inputs[j] + 0.5 * inputs[j + 1] for j in range(outputs)]
            writer.writerow((targets if outputs else []) + inputs)


def job(root, architecture, kind, source, timeout):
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
                      categoricalOutput=0, outputLabelFirst=1, activationFunction=0,
                      learningRate=0.01, momentum=0.0, trainingSuccessPercentage=100,
                      trainingTimeout=timeout, maxEpochs=1, useAdam=0,
                      dropoutRate=0.0, weightDecay=0.0, nudgeAmount=0.0)
        if kind == TRAIN:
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


def timing(log, offset, netid, rows, backend):
    with log.open('rb') as stream:
        stream.seek(offset)
        messages = stream.read().decode(errors='replace')
    actual = re.findall(r'RUN backend=(CPU|CUDA)\b', messages)
    if actual != [backend.upper()]:
        raise RuntimeError(f'backend not confirmed: expected {backend}, got {actual}, netID={netid}')
    result = {}
    for label in ('SETUP', 'TIMING'):
        matches = re.findall(rf'RUN {label} netID={netid} ([^\n]+)', messages)
        if len(matches) != 1:
            raise RuntimeError(f'missing or duplicate RUN {label} for {netid}')
        result.update({key: float(value) for key, value in re.findall(r'(\w+)=([0-9.]+)', matches[0])})
    if result.pop('rows') != rows:
        raise RuntimeError('timing row count mismatch')
    return result


def verify(path, architecture, count):
    with path.open(newline='') as stream:
        reader = csv.reader(stream)
        expected = ([f'Input{i}' for i in range(architecture[0])] +
                    [f'Output{i}' for i in range(architecture[-1])])
        if next(reader) != expected:
            raise ValueError('unexpected output header')
        actual = 0
        for row in reader:
            if len(row) != len(expected) or not all(math.isfinite(float(x)) for x in row):
                raise ValueError('invalid output row')
            actual += 1
        if actual != count:
            raise ValueError(f'expected {count} rows, got {actual}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--report', type=Path, default=Path('inference-baseline.csv'))
    parser.add_argument('--rows', nargs='+', type=int, default=[1000, 10000, 100000])
    parser.add_argument('--sizes', nargs='+', type=int, choices=range(1, 5), default=[1, 2, 3, 4])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    if min(*args.rows, args.repeats, args.timeout) <= 0:
        parser.error('rows, repeats and timeout must be positive')
    binary = args.binary.resolve(strict=True)
    log = Path('/opt/neural/logs/nns.log')
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('0.0.0.0', 2122))
        probe.listen(1)
    with tempfile.TemporaryDirectory(prefix='nnsd-inference-') as directory:
        root = Path(directory)
        config = root / 'nnsd.conf'
        config.write_text('runAsDaemon=false\n')
        daemon_log = root / 'daemon.log'
        env = os.environ.copy()
        env['NNSD_INFERENCE_BACKEND'] = args.backend.upper()
        if args.backend == 'cpu':
            env['CUDA_VISIBLE_DEVICES'] = ''
        with daemon_log.open('w') as stream:
            process = subprocess.Popen([str(binary), '-config', str(config), '-mountPoint', str(root),
                                        '-networkInterface', 'lo', '-restPort', '0'],
                                       stdout=stream, stderr=stream,
                                       env=env)
        try:
            deadline = time.monotonic() + 15
            while True:
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError('daemon startup failed')
                try:
                    with socket.create_connection(('127.0.0.1', 2122), timeout=1):
                        break
                except OSError:
                    time.sleep(0.1)
            with args.report.open('x', newline='') as report:
                writer = None
                for size in args.sizes:
                    arch = ARCHITECTURES[size-1]
                    matrix = root / 'model.mtx'
                    matrix.unlink(missing_ok=True)
                    source = root / 'train.csv'
                    generate(source, arch[0], arch[-1], 32, 1234)
                    job(root, arch, TRAIN, source, args.timeout)
                    digest = hashlib.sha256(matrix.read_bytes()).digest()
                    for count in args.rows:
                        source = root / 'run.csv'
                        generate(source, arch[0], 0, count, 5678)
                        for repeat in range(args.repeats+1):
                            offset = log.stat().st_size
                            netid, elapsed = job(root, arch, RUN, source, args.timeout)
                            times = timing(log, offset, netid, count, args.backend)
                            verify(root / 'output.csv', arch, count)
                            if hashlib.sha256(matrix.read_bytes()).digest() != digest:
                                raise RuntimeError('RUN modified matrix')
                            if repeat == 0:
                                continue
                            record = dict(architecture='x'.join(map(str, arch)), rows=count,
                                          repeat=repeat, backend=args.backend, wall_ms=elapsed,
                                          facts_per_second=count*1000/elapsed, **times)
                            if writer is None:
                                writer = csv.DictWriter(report, fieldnames=list(record))
                                writer.writeheader()
                            writer.writerow(record)
                            report.flush()
                            print(record, flush=True)
        except Exception:
            print(daemon_log.read_text(errors='replace')[-16000:], file=sys.stderr)
            raise
        finally:
            process.kill()
            process.wait(timeout=10)


if __name__ == '__main__':
    main()
