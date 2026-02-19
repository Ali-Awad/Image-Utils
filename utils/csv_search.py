"""Search CSV files for filename matches and extract metadata.

Looks up files from a directory in one or more CSV databases, collecting
associated metadata columns into a unified results CSV.

Example:
    python -m utils.csv_search \
        --search-dir data/images \
        --csvs labels_a.csv labels_b.csv \
        --match-columns "Unnamed: 0" "Image Path" \
        --value-columns Usability Usability \
        --output search_results.csv
"""

from __future__ import annotations

import argparse
import os

import pandas as pd


def search_csvs(
    search_dir: str,
    csv_paths: list[str],
    match_columns: list[str],
    value_columns: list[str],
    output: str,
) -> pd.DataFrame:
    """Search multiple CSVs for filenames found in a directory."""
    files = os.listdir(search_dir)
    dfs = [pd.read_csv(p) for p in csv_paths]

    results = []
    for filename in files:
        row = {"filename": filename}
        for df, match_col, val_col, csv_path in zip(dfs, match_columns, value_columns, csv_paths):
            match = df[df[match_col] == filename]
            csv_name = os.path.splitext(os.path.basename(csv_path))[0]
            row[f"{csv_name}_{val_col}"] = (
                match[val_col].values[0] if not match.empty else None
            )
        results.append(row)

    result_df = pd.DataFrame(results)
    result_df.to_csv(output, index=False)
    print(f"Saved {len(result_df)} results to {output}")
    return result_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search CSV files for filename matches")
    parser.add_argument("--search-dir", required=True, help="Directory with files to search for")
    parser.add_argument("--csvs", nargs="+", required=True, help="CSV files to search in")
    parser.add_argument("--match-columns", nargs="+", required=True,
                        help="Column name in each CSV to match filenames against")
    parser.add_argument("--value-columns", nargs="+", required=True,
                        help="Column name in each CSV to extract values from")
    parser.add_argument("--output", default="search_results.csv")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    search_csvs(args.search_dir, args.csvs, args.match_columns, args.value_columns, args.output)
