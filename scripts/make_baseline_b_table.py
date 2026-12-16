"""
Build the Baseline B sine-ambiguity summary table -- CSV-only, no model
loading, no checkpoints.

Reads:
  - results/task2_baseline_b_sine_ambiguity.csv -- per (dataset, seed)
    ambiguity_rate, ambiguity_cost, mean_angular_error_naive/oracle for
    Baseline B (see task2.md, "Sine-only ambiguity measurement").

Aggregates over seeds 0-9, one row per dataset (A_1073, B_576, C_290):
  - ambiguity_rate (mean +/- std)
  - ambiguity_cost (rad) (mean +/- std)
  - mean_angular_error_naive (rad) (mean +/- std)
  - mean_angular_error_oracle (rad) (mean +/- std)

Guards:
  - Always prints how many seeds were found per dataset, so an
    incomplete sweep is visible rather than silently averaged over.

Prints the table only -- no output file is written.

Usage:
    python scripts/make_baseline_b_table.py
"""
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

AMBIGUITY_CSV = REPO_ROOT / 'results' / 'task2_baseline_b_sine_ambiguity.csv'

DATASETS = ['A_1073', 'B_576', 'C_290']
EXPECTED_SEEDS = set(range(10))

METRICS = [
    'ambiguity_rate',
    'ambiguity_cost',
    'mean_angular_error_naive',
    'mean_angular_error_oracle',
]


def load_csv(path):
    if not path.exists():
        sys.exit(f"File not found: {path}")
    return pd.read_csv(path)


def seed_set(df, dataset):
    return set(df.loc[df['dataset'] == dataset, 'seed'].tolist())


def main():
    ambiguity = load_csv(AMBIGUITY_CSV)

    missing_cols = [m for m in METRICS if m not in ambiguity.columns]
    if missing_cols:
        sys.exit(f"{AMBIGUITY_CSV} is missing expected columns: {missing_cols}")

    print(f"Loaded {len(ambiguity)} rows from {AMBIGUITY_CSV}\n")

    print("Seeds found per dataset (expect 10 each):")
    rows = []
    for dataset in DATASETS:
        seeds = seed_set(ambiguity, dataset)
        flag = '' if len(seeds) == 10 else '   <-- NOT 10, check for missing/dup runs'
        print(f"  {dataset}: {len(seeds)}{flag}")
        rows.append((dataset, seeds))
    print()

    unexpected = {ds: seeds - EXPECTED_SEEDS for ds, seeds in rows if seeds - EXPECTED_SEEDS}
    if unexpected:
        print(f"(note: seeds outside 0-9 found: {unexpected})\n")

    for dataset, seeds in rows:
        group = ambiguity[ambiguity['dataset'] == dataset]
        print(f"=== Dataset {dataset}  (n_seeds={len(seeds)}) ===")
        for m in METRICS:
            vals = group[m]
            mean = vals.mean()
            std = vals.std(ddof=1) if len(vals) > 1 else float('nan')
            print(f"  {m:28s} {mean:.4f} +/- {std:.4f}")
        print()


if __name__ == '__main__':
    main()
