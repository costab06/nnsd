#!/usr/bin/env python3
"""Measure CPU/CUDA crossover with identical matrices and input populations."""
import argparse
import csv
import hashlib
from pathlib import Path
import socket
import statistics
import tempfile

from benchmark_inference import ARCHITECTURES, generate, job, timing, verify, TRAIN, RUN
from validate_inference import daemon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--rows', nargs='+', type=int,
                        default=[1, 4, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384])
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    if min(*args.rows, args.repeats, args.timeout) <= 0 or len(set(args.rows)) != len(args.rows):
        parser.error('positive unique row counts and positive repeats/timeout required')
    binary = args.binary.resolve(strict=True)
    log = Path('/opt/neural/logs/nns.log')
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('0.0.0.0', 2122))
    with tempfile.TemporaryDirectory(prefix='nnsd-crossover-') as directory, args.report.open('x', newline='') as report:
        root = Path(directory)
        writer = None
        for index, arch in enumerate(ARCHITECTURES):
            name = 'x'.join(map(str, arch))
            matrix = root / 'model.mtx'
            matrix.unlink(missing_ok=True)
            source = root / 'train.csv'
            generate(source, arch[0], arch[-1], 32, 1234)
            with daemon(binary, root, 'CPU'):
                job(root, arch, TRAIN, source, args.timeout)
            digest = hashlib.sha256(matrix.read_bytes()).hexdigest()
            measurements = {}
            # Reverse backend order on alternating architectures to reduce order bias.
            backends = ('cpu', 'cuda') if index % 2 == 0 else ('cuda', 'cpu')
            for backend in backends:
                with daemon(binary, root, backend.upper()):
                    for count in sorted(args.rows):
                        source = root / 'run.csv'
                        generate(source, arch[0], 0, count, 5678)
                        for repeat in range(args.repeats + 1):
                            offset = log.stat().st_size
                            netid, elapsed = job(root, arch, RUN, source, args.timeout)
                            times = timing(log, offset, netid, count, backend)
                            verify(root / 'output.csv', arch, count)
                            if hashlib.sha256(matrix.read_bytes()).hexdigest() != digest:
                                raise RuntimeError('RUN modified matrix')
                            if repeat == 0:
                                continue
                            record = dict(architecture=name, rows=count, repeat=repeat,
                                          backend=backend, matrix_sha256=digest,
                                          wall_ms=elapsed, facts_per_second=count*1000/elapsed, **times)
                            if writer is None:
                                writer = csv.DictWriter(report, fieldnames=list(record))
                                writer.writeheader()
                            writer.writerow(record)
                            report.flush()
                            measurements.setdefault((backend, count), []).append(record)
                        print(f'{name} {backend} rows={count} complete', flush=True)
            print(f'\n{name}: rows, CPU/GPU forward speedup, CPU/GPU wall speedup', flush=True)
            for count in sorted(args.rows):
                cpu = measurements['cpu', count]
                gpu = measurements['cuda', count]
                def speedup(key):
                    return statistics.median(r[key] for r in cpu) / max(1e-9, statistics.median(r[key] for r in gpu))
                print(f'{count:6d} {speedup("forward_ms"):9.3f} {speedup("wall_ms"):9.3f}', flush=True)


if __name__ == '__main__':
    main()
