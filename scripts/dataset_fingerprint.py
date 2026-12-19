"""Compute a serialization-independent fingerprint for a feature CSV."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetFingerprint:
    rows: int
    columns: int
    nan_cells: int
    sha256: str


def fingerprint_dataframe(data: pd.DataFrame) -> DatasetFingerprint:
    """Hash canonicalized table content, independent of CSV row/column order."""
    if "window_id" not in data.columns:
        raise ValueError("Feature data must include a 'window_id' column")

    canonical = data.copy()
    canonical = canonical.sort_values("window_id", kind="mergesort")
    canonical = canonical.reindex(sorted(canonical.columns), axis=1)
    float_columns = canonical.select_dtypes(include=["floating"]).columns
    canonical.loc[:, float_columns] = canonical.loc[:, float_columns].round(10)
    canonical = canonical.reset_index(drop=True)

    row_hashes = pd.util.hash_pandas_object(canonical, index=False).to_numpy(
        dtype=np.uint64
    )
    # Fix byte order and representation before combining row hashes.
    digest = hashlib.sha256(row_hashes.astype("<u8", copy=False).tobytes()).hexdigest()
    return DatasetFingerprint(
        rows=len(canonical),
        columns=len(canonical.columns),
        nan_cells=int(canonical.isna().to_numpy().sum()),
        sha256=digest,
    )


def fingerprint_csv(path: str | Path) -> DatasetFingerprint:
    """Read and fingerprint a feature CSV."""
    return fingerprint_dataframe(pd.read_csv(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="Feature CSV to fingerprint")
    args = parser.parse_args()
    result = fingerprint_csv(args.file)
    print(f"Rows x columns: {result.rows} x {result.columns}")
    print(f"NaN cells: {result.nan_cells}")
    print(f"Content fingerprint: {result.sha256}")


if __name__ == "__main__":
    main()
