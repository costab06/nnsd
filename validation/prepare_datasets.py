#!/usr/bin/env python3

import csv
import hashlib
import io
import json
import math
import tarfile
import tempfile
import urllib.request
import zipfile

from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_california_housing


REPO = Path(__file__).resolve().parents[1]
DEST = REPO / "src" / "data"

DEST.mkdir(parents=True, exist_ok=True)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def package(directory):
    archive = DEST / f"{directory.name}.tar.gz"
    temporary = archive.with_suffix(".gz.tmp")

    with tarfile.open(temporary, "w:gz") as tar:
        tar.add(directory, arcname=directory.name)

    temporary.replace(archive)

    print(
        f"Created {archive.name}: "
        f"{archive.stat().st_size:,} bytes"
    )


def write_metadata(directory, metadata):
    path = directory / "metadata.json"

    path.write_text(
        json.dumps(metadata, indent=2) + "\n"
    )


def prepare_california_housing(work):

    directory = work / "california_housing"
    directory.mkdir()

    data = fetch_california_housing(
        data_home=str(work / "sklearn_cache")
    )

    X = data.data
    y = data.target

    assert X.shape == (20640, 8)
    assert y.shape == (20640,)
    assert np.isfinite(X).all()
    assert np.isfinite(y).all()

    # Target first, followed by the input features.
    # Target remains in units of $100,000.

    with (directory / "data.csv").open(
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            ["MedHouseVal"] + list(data.feature_names)
        )

        for features, target in zip(X, y):
            writer.writerow(
                [target] + features.tolist()
            )

    write_metadata(directory, {
        "dataset": "California Housing",
        "task": "regression",
        "rows": 20640,
        "inputs": 8,
        "outputs": 1,
        "architecture": [8, 64, 32, 1],
        "groundTruthFirst": True,
        "inputFileHasHeader": True,
        "categoricalOutput": False,
        "target_units": "100000 USD",
        "source": (
            "https://scikit-learn.org/stable/modules/"
            "generated/sklearn.datasets."
            "fetch_california_housing.html"
        ),
        "citation": (
            "Pace, R. Kelley and Ronald Barry, "
            "Sparse Spatial Autoregressions, "
            "Statistics & Probability Letters, "
            "33:291-297, 1997."
        ),
        "redistribution": "Review required",
        "sha256": sha256(directory / "data.csv")
    })

    package(directory)


def prepare_superconductivity(work):

    directory = work / "superconductivity"
    directory.mkdir()

    url = (
        "https://archive.ics.uci.edu/static/public/"
        "464/superconductivty+data.zip"
    )

    archive = work / "superconductivity.zip"

    print("Downloading superconductivity dataset")

    urllib.request.urlretrieve(url, archive)

    with zipfile.ZipFile(archive) as z:

        members = {
            Path(name).name: name
            for name in z.namelist()
        }

        assert "train.csv" in members
        assert "unique_m.csv" in members

        with z.open(members["train.csv"]) as raw:

            reader = csv.reader(
                io.TextIOWrapper(raw, encoding="utf-8-sig")
            )

            header = next(reader)

            assert len(header) == 82
            assert header[-1] == "critical_temp"

            count = 0

            with (directory / "data.csv").open(
                "w", newline=""
            ) as f:

                writer = csv.writer(f)

                writer.writerow(
                    [header[-1]] + header[:-1]
                )

                for row in reader:

                    assert len(row) == 82
                    assert all(
                        math.isfinite(float(v))
                        for v in row
                    )

                    writer.writerow(
                        [row[-1]] + row[:-1]
                    )

                    count += 1

            assert count == 21263

        # Retain chemical composition metadata for
        # duplicate and material-group leakage analysis.

        (directory / "unique_m.csv").write_bytes(
            z.read(members["unique_m.csv"])
        )

    write_metadata(directory, {
        "dataset": "Superconductivity",
        "task": "regression",
        "rows": 21263,
        "inputs": 81,
        "outputs": 1,
        "architecture": [81, 128, 64, 1],
        "groundTruthFirst": True,
        "inputFileHasHeader": True,
        "categoricalOutput": False,
        "target_units": "Kelvin",
        "source": url,
        "doi": "10.24432/C53P47",
        "citation": (
            "Hamidieh, K. (2018). "
            "Superconductivty Data. "
            "UCI Machine Learning Repository."
        ),
        "license": "CC BY 4.0",
        "license_url": (
            "https://creativecommons.org/licenses/by/4.0/"
        ),
        "modifications": (
            "Moved target column to first position. "
            "No numerical preprocessing."
        ),
        "source_sha256": sha256(archive),
        "sha256": sha256(directory / "data.csv")
    })

    package(directory)


def main():

    with tempfile.TemporaryDirectory() as tmp:

        work = Path(tmp)

        prepare_california_housing(work)
        prepare_superconductivity(work)

    print("Regression datasets prepared successfully")


if __name__ == "__main__":
    main()
