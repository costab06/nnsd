#!/usr/bin/env python3
"""TCP recovery acceptance on a dedicated local NNSD daemon (standard library only)."""
import argparse
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import tempfile
import time

from validate_nnsd import send, receive, TRAIN, TEST, ERROR, FINISHED

CONTINUE = 103


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--backend', choices=['cpu', 'cuda'], required=True)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    # Never attach to an existing daemon or overwrite its files.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('0.0.0.0', 2122))
        probe.listen(1)
    with tempfile.TemporaryDirectory(prefix='nnsd-recovery-') as directory:
        root = Path(directory)
        env = os.environ.copy()
        if args.backend == 'cpu':
            env['CUDA_VISIBLE_DEVICES'] = ''
        config = root / 'nnsd.conf'
        config.write_text('runAsDaemon=false\n')
        source = root / 'train.csv'
        source.write_text(''.join(f'{i*i/17},{i/17},{(i%3)/3}\n' for i in range(1, 18)))
        process = None
        log = root / 'daemon.log'
        engine_log = Path('/opt/neural/logs/nns.log')

        def log_position(path):
            try:
                return path.stat().st_size
            except FileNotFoundError:
                return 0

        def log_since(path, position):
            try:
                with path.open('rb') as stream:
                    stream.seek(position)
                    return stream.read().decode(errors='replace')
            except FileNotFoundError:
                return ''

        def stop():
            nonlocal process
            if process is not None:
                process.kill()
                process.wait(timeout=10)
                process = None

        def start():
            nonlocal process
            with log.open('ab') as stream:
                process = subprocess.Popen([str(binary), '-config', str(config),
                    '-mountPoint', str(root), '-networkInterface', 'lo', '-restPort', '0'],
                    stdout=stream, stderr=stream, env=env)
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError('daemon exited during startup')
                try:
                    with socket.create_connection(('127.0.0.1', 2122), timeout=1):
                        return
                except OSError:
                    time.sleep(0.1)
            raise TimeoutError('daemon startup')

        def job(kind, matrix, epochs, adam, tag):
            positions = [(path, log_position(path)) for path in (log, engine_log)] if args.backend == 'cuda' and kind != TEST else []
            with socket.socket() as listener:
                listener.bind(('127.0.0.1', 0))
                listener.listen(32)
                netid = secrets.randbelow(1000000000) + 1
                packet = dict(packetType=kind, netID=netid, ccode=0, status='',
                    src='127.0.0.1', dest='127.0.0.1', neurons=[2, 4, 1, 0, 0, 0, 0, 0],
                    layers=3, callbackPort=listener.getsockname()[1], infile='/train.csv',
                    mtxfile='/' + matrix.name, outfile='/' + tag + '.csv',
                    stsfile='/' + tag + '_stats.csv', failedfactsfile='/' + tag + '_failed.csv',
                    inputFileHasHeader=0, groundTruthFirst=1, categoricalOutput=0,
                    outputLabelFirst=1, activationFunction=0, learningRate=0.01,
                    momentum=0.5, trainingSuccessPercentage=100, trainingTimeout=30,
                    maxEpochs=epochs, useAdam=adam, adamBeta1=0.9, adamBeta2=0.999,
                    adamEpsilon=1e-8, dropoutRate=0.2, weightDecay=0.001, nudgeAmount=0.0)
                if kind == TRAIN:
                    packet['outputTolerances'] = [0.0]
                with socket.create_connection(('127.0.0.1', 2122), timeout=10) as conn:
                    send(conn, packet)
                    ack = receive(conn)
                if ack.get('ccode') != 0:
                    raise RuntimeError(f'{tag}: {ack}')
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    listener.settimeout(max(0.001, deadline - time.monotonic()))
                    with listener.accept()[0] as conn:
                        conn.settimeout(10)
                        reply = receive(conn)
                        send(conn, reply)
                    if reply.get('netID') != netid:
                        continue
                    if reply.get('ccode', 0) or reply.get('packetType') == ERROR:
                        raise RuntimeError(f'{tag}: {reply}')
                    if reply.get('packetType') == FINISHED:
                        if kind != TEST and reply.get('numberOfPasses') != epochs:
                            raise AssertionError(f'{tag}: unexpected epoch count: {reply}')
                        if positions:
                            messages = '\n'.join(log_since(path, offset) for path, offset in positions)
                            if ('CUDA GPU context initialized' not in messages or
                                    'falling back to CPU path' in messages or
                                    f'TRAIN FINISH netID={netid} passes={epochs} ' not in messages):
                                raise AssertionError(f'{tag}: CUDA execution was not confirmed')
                        return
                raise TimeoutError(tag)

        try:
            start()
            for adam in (0, 1):
                initial = root / f'initial-{adam}.mtx'
                direct = root / f'direct-{adam}.mtx'
                resumed = root / f'resumed-{adam}.mtx'
                job(TRAIN, initial, 1, adam, f'initial-{adam}')
                shutil.copyfile(initial, direct)
                shutil.copyfile(initial, resumed)
                job(CONTINUE, direct, 5, adam, f'direct-{adam}')
                job(CONTINUE, resumed, 3, adam, f'split-{adam}')
                stop()
                start()
                job(CONTINUE, resumed, 5, adam, f'resumed-{adam}')
                if direct.read_bytes() != resumed.read_bytes():
                    raise AssertionError(f'optimizer {adam}: checkpoint mismatch')
                job(TEST, resumed, 0, adam, f'test-{adam}')
                if direct.read_bytes() != resumed.read_bytes():
                    raise AssertionError('TEST modified checkpoint')
                print(f'{args.backend}: {"Adam" if adam else "SGD"} recovery passed', flush=True)
        except Exception:
            print(log.read_text(errors='replace')[-16000:])
            raise
        finally:
            stop()


if __name__ == '__main__':
    main()
