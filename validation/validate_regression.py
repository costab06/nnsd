#!/usr/bin/env python3
"""End-to-end NNSD regression validation."""

import argparse
import csv
import hashlib
import json
import math
import random
import secrets
import struct
import time

from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from validate_nnsd import Client, TRAIN, TEST, write


DATASETS = {
    "california_housing": {
        "width": 8,
        "architecture": [8, 64, 32, 1],
        "rows": 20640,
        "units": "100000 USD",
    },
    "superconductivity": {
        "width": 81,
        "architecture": [81, 128, 64, 1],
        "rows": 21263,
        "units": "Kelvin",
    },
}


def fp32(x):
    return struct.unpack("!f", struct.pack("!f", float(x)))[0]


def feature_key(row):
    values = [
        0.0 if float(x) == 0 else float(x)
        for x in row[1:]
    ]

    return hashlib.sha256(
        struct.pack(f"!{len(values)}f", *values)
    ).digest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path, width, header=False):
    with path.open(newline="") as f:
        reader = csv.reader(f)

        if header:
            next(reader)

        result = []

        for i, row in enumerate(reader, 1):
            if len(row) != width + 1:
                raise ValueError(
                    f"{path}:{i}: invalid row width"
                )

            if not all(math.isfinite(float(x)) for x in row):
                raise ValueError(
                    f"{path}:{i}: nonfinite value"
                )

            result.append(row)

    return result


def composition_keys(base, data):
    path = base / "unique_m.csv"

    with path.open(newline="") as f:
        reader = csv.DictReader(f)

        elements = [
            name for name in reader.fieldnames
            if name not in ("critical_temp", "material")
        ]

        keys = []

        for row, original in zip_longest(reader, data):

            if row is None or original is None:
                raise ValueError("composition row count mismatch")

            if not math.isclose(
                float(row["critical_temp"]),
                float(original[0]),
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError("composition target mismatch")

            quantities = [float(row[e]) for e in elements]

            total = sum(quantities)

            if total <= 0:
                raise ValueError("invalid composition")

            # Group equivalent stoichiometric ratios.
            keys.append(tuple(
                round(x / total, 10)
                for x in quantities
            ))

    return keys


def partition(base, data, dest, seed, material_grouping):

    # Union-find combines both grouping constraints:
    # identical features OR equivalent compositions.

    parent = list(range(len(data)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)

        if a != b:
            parent[b] = a

    seen = {}

    for i, row in enumerate(data):
        key = feature_key(row)

        if key in seen:
            union(i, seen[key])
        else:
            seen[key] = i

    if material_grouping:
        seen = {}

        for i, key in enumerate(composition_keys(base, data)):
            if key in seen:
                union(i, seen[key])
            else:
                seen[key] = i

    groups = defaultdict(list)

    for i, row in enumerate(data):
        groups[find(i)].append(row)

    groups = list(groups.values())

    rng = random.Random(seed)
    rng.shuffle(groups)

    train, validation, test = [], [], []

    validation_target = round(len(data) * 0.15)
    test_target = round(len(data) * 0.15)

    for group in groups:

        if len(test) < test_target:
            test.extend(group)

        elif len(validation) < validation_target:
            validation.extend(group)

        else:
            train.extend(group)

    partitions = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    info = {}
    hashes = {}

    for name, records in partitions.items():

        if not records:
            raise ValueError(f"empty partition: {name}")

        rng.shuffle(records)

        path = dest / f"{name}.csv"

        write(path, records)

        targets = [float(r[0]) for r in records]

        hashes[name] = {
            feature_key(r) for r in records
        }

        info[name] = {
            "rows": len(records),
            "target_min": min(targets),
            "target_max": max(targets),
            "target_mean": math.fsum(targets) / len(targets),
            "sha256": file_hash(path),
        }

    for a, b in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:
        if hashes[a] & hashes[b]:
            raise ValueError(f"feature leakage: {a}/{b}")

    info["groups"] = len(groups)
    info["largest_group"] = max(map(len, groups))
    info["composition_grouping"] = material_grouping

    return info


def regression_metrics(y, pred, lo, hi, tolerance):

    if not y or len(y) != len(pred):
        raise ValueError("prediction count mismatch")

    if not all(math.isfinite(x) for x in y + pred):
        raise ValueError("nonfinite predictions or targets")

    scale = hi - lo

    if scale <= 0:
        raise ValueError("constant training target")

    n = len(y)

    residuals = [p - t for t, p in zip(y, pred)]

    mse = math.fsum(e * e for e in residuals) / n
    mae = math.fsum(abs(e) for e in residuals) / n

    mean = math.fsum(y) / n

    sst = math.fsum((t - mean)**2 for t in y)

    correct = sum(
        abs(e) <= tolerance
        for e in residuals
    )

    return {
        "rows": n,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": mae,
        "r2": 1 - n * mse / sst if sst > 0 else None,
        "mean_residual": math.fsum(residuals) / n,
        "normalized_mse": mse / scale**2,
        "within_tolerance_pct": 100 * correct / n,
        "absolute_tolerance": tolerance,
        "prediction_min": min(pred),
        "prediction_max": max(pred),
        "targets_below_training_min": sum(t < lo for t in y),
        "targets_above_training_max": sum(t > hi for t in y),
    }


def evaluate(client, source, arch, tag, lo, hi):

    out, packet = client.job(TEST, source, arch, tag)

    originals = load_rows(source, arch[0])

    y, pred = [], []

    with out.open(newline="") as f:
        reader = csv.reader(f)
        first = next(reader, None)

        if first is None:
            raise ValueError("empty regression output")

        expected_header = (
            [f"Input{i}" for i in range(arch[0])]
            + ["Output0", "ExpectedOutput0"]
        )

        if first != expected_header:
            raise ValueError(
                f"unexpected regression output header: {first}"
            )

        results = reader

        for original, result in zip_longest(originals, results):

            if original is None or result is None:
                raise ValueError("output row count mismatch")

            if len(result) != arch[0] + 2:
                raise ValueError("output row width mismatch")

            prediction, target = map(float, result[-2:])

            if not math.isfinite(prediction):
                raise ValueError("nonfinite prediction")

            if not math.isclose(
                target,
                fp32(original[0]),
                rel_tol=2e-6,
                abs_tol=2e-6,
            ):
                raise ValueError("output target mismatch")

            for expected, actual in zip(original[1:], result[:-2]):

                if not math.isclose(
                    fp32(expected),
                    float(actual),
                    rel_tol=2e-6,
                    abs_tol=2e-6,
                ):
                    raise ValueError("output feature mismatch")

            y.append(fp32(original[0]))
            pred.append(prediction)

    metrics = regression_metrics(
        y, pred, lo, hi,
        client.a.output_tolerance,
    )

    # Retain the complete server response for an independent
    # comparison of its reported error statistics.

    metrics["server_completion"] = packet

    for server_key, independent_key in (
        ("meanSumSquaredError", "normalized_mse"),
        ("mae", "mae"),
        ("rmse", "rmse"),
    ):
        reported = packet.get(server_key)
        independent = metrics[independent_key]

        if reported is None or not math.isfinite(reported):
            raise ValueError(
                f"missing or invalid server statistic: {server_key}"
            )

        if not math.isclose(
            reported,
            independent,
            rel_tol=1e-4,
            abs_tol=2e-6,
        ):
            raise ValueError(
                f"{server_key} disagrees: "
                f"server={reported}, "
                f"independent={independent}"
            )


    server_correct = packet.get("percentFactsCorrect")

    if server_correct is not None:

        # Account for output CSV rounding near the tolerance
        # boundary. Do not silently accept larger differences.

        boundary = sum(
            abs(
                abs(p - t)
                - client.a.output_tolerance
            ) <= 1e-5 * (hi - lo)
            for t, p in zip(y, pred)
        )

        allowed = 0.02 + 100 * boundary / len(y)

        difference = abs(
            server_correct - metrics["within_tolerance_pct"]
        )

        if difference > allowed:
            raise ValueError(
                f"server tolerance statistic disagrees: "
                f"{server_correct} vs "
                f"{metrics['within_tolerance_pct']}"
            )

    return metrics


def reference_models(dest, arch, lo, hi, args):

    import numpy as np

    from sklearn.linear_model import LinearRegression
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import MinMaxScaler

    def load(name):
        data = np.loadtxt(
            dest / f"{name}.csv",
            delimiter=",",
        )
        return data[:, 1:], data[:, 0]

    X, y = load("train")

    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)

    normalized_y = (y - lo) / (hi - lo)

    models = {
        "linear": LinearRegression(),
        "mlp": MLPRegressor(
            hidden_layer_sizes=tuple(arch[1:-1]),
            activation="logistic",
            solver="adam",
            alpha=0.0,
            learning_rate_init=args.lr,
            batch_size=512,
            max_iter=200,
            random_state=args.seed,
            early_stopping=False,
            shuffle=True,
        ),
    }

    result = {}

    for name, model in models.items():

        print(f"Training reference: {name}", flush=True)

        start = time.perf_counter()
        model.fit(X, normalized_y)
        elapsed = time.perf_counter() - start

        result[name] = {
            "training_seconds": elapsed,
            "iterations": getattr(model, "n_iter_", None),
        }

        partitions = ["validation"]

        if args.final_test:
            partitions.append("test")

        for partition_name in partitions:

            X_test, y_test = load(partition_name)

            pred = (
                model.predict(scaler.transform(X_test))
                * (hi - lo) + lo
            )

            result[name][partition_name] = regression_metrics(
                y_test.tolist(),
                pred.tolist(),
                lo, hi,
                args.output_tolerance,
            )

    return result


def main():

    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument("dataset", choices=DATASETS)
    p.add_argument("--root", type=Path,
                   default=Path("/opt/neural/data"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--callback-ip", default="127.0.0.1")
    p.add_argument("--seconds", type=int, default=120)
    p.add_argument("--target", type=float, default=80.0)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-tolerance", type=float, required=True,
                   help="Absolute tolerance in original target units")
    p.add_argument("--arch",
                   type=lambda s: list(map(int, s.split(","))))
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--final-test", action="store_true")
    p.add_argument("--reference", action="store_true")

    a = p.parse_args()

    a.categorical = False

    spec = DATASETS[a.dataset]
    arch = a.arch or spec["architecture"]

    if (
        not 2 <= len(arch) <= 8
        or min(arch) <= 0
        or arch[0] != spec["width"]
        or arch[-1] != 1
    ):
        p.error("invalid architecture")

    if (
        a.seconds <= 0
        or not 0 < a.target <= 100
        or not math.isfinite(a.lr)
        or a.lr <= 0
        or not math.isfinite(a.output_tolerance)
        or a.output_tolerance < 0
    ):
        p.error("invalid training configuration")

    base = a.root / a.dataset

    data = load_rows(
        base / "data.csv",
        spec["width"],
        header=True,
    )

    if len(data) != spec["rows"]:
        raise ValueError("unexpected dataset size")

    dest = base / "validation_runs" / (
        a.dataset + "_"
        + time.strftime("%Y%m%d_%H%M%S")
        + "_" + secrets.token_hex(3)
    )

    dest.mkdir(parents=True)

    split = partition(
        base, data, dest, a.seed,
        a.dataset == "superconductivity",
    )

    lo = fp32(split["train"]["target_min"])
    hi = fp32(split["train"]["target_max"])

    report = {
        "dataset": a.dataset,
        "task": "regression",
        "units": spec["units"],
        "architecture": arch,
        "parameters": sum(
            (i + 1) * j
            for i, j in zip(arch, arch[1:])
        ),
        "seed": a.seed,
        "learning_rate": a.lr,
        "training_seconds_limit": a.seconds,
        "training_target": a.target,
        "output_tolerance": a.output_tolerance,
        "training_target_range": [lo, hi],
        "split": split,
    }

    def save():
        text = json.dumps(
            report, indent=2, allow_nan=False
        )

        (dest / "report.json").write_text(text + "\n")

        print(text, flush=True)

    print("Artifacts:", dest, flush=True)

    save()

    if a.prepare_only:
        return

    client = Client(a, dest)

    start = time.perf_counter()

    _, packet = client.job(
        TRAIN, dest / "train.csv", arch, "train"
    )

    report["training_wall_seconds"] = (
        time.perf_counter() - start
    )

    report["training_completion"] = packet

    report["training_target_reached"] = (
        packet.get("percentFactsCorrect", 0) >= a.target
    )

    save()

    report["validation"] = evaluate(
        client, dest / "validation.csv",
        arch, "validation", lo, hi,
    )

    save()

    if a.final_test:

        report["test"] = evaluate(
            client, dest / "test.csv",
            arch, "test", lo, hi,
        )

        save()

    if a.reference:

        report["reference"] = reference_models(
            dest, arch, lo, hi, a
        )

        save()


if __name__ == "__main__":
    main()
