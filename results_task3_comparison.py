
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = REPO_ROOT / 'results' / 'task3_stratified_vs_random.csv'

# Headline metrics for the side-by-side / delta table. Edit this list if you
# want to add/drop columns there.
METRICS = [
    'phase_loss',
    'mean_angular_error_rad',
    'median_angular_error_rad',
    'phase_r2_circular',
    'amplitude_mse',
]
# Carried through per-group and printed, but not featured in the headline
# table -- see module docstring.
EXTRA_METRICS = ['amplitude_r2']

GROUP_COLS = ['split_type', 'dataset']
SPLIT_ORDER = ['random_original', 'stratified']


def load(path):
    path = Path(path)
    if not path.exists():
        sys.exit(f"File not found: {path}")
    if path.suffix.lower() in ('.xlsx', '.xls'):
        return pd.read_excel(path)
    return pd.read_csv(path)


def summarise(df, metrics):
    """(split_type, dataset) -> {metric: (mean, std_sample), '_n': count}."""
    stats = {}
    for key, group in df.groupby(GROUP_COLS):
        stats[key] = {m: (group[m].mean(), group[m].std(ddof=1))
                      for m in metrics if m in group.columns}
        stats[key]['_n'] = len(group)
    return stats


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH
    df = load(path)

    print(f"Loaded {len(df)} rows from {path}\n")

    if 'model' in df.columns:
        models = df['model'].unique().tolist()
        if len(models) > 1:
            print(f"(note: multiple models found in this file: {models} -- "
                  "this script only compares split_type x dataset, not model)\n")

    # Sanity check: how many seeds per (split_type, dataset)? Should be 10 each.
    counts = df.groupby(GROUP_COLS).size()
    print("Runs per split_type/dataset (expect 10 each):")
    for (split_type, ds), c in counts.items():
        flag = '' if c == 10 else '   <-- NOT 10, check for missing/dup runs'
        print(f"  {split_type} / {ds}: {c}{flag}")
    print()

    metrics = [m for m in METRICS if m in df.columns]
    missing = [m for m in METRICS if m not in df.columns]
    if missing:
        print(f"(note: these requested columns aren't in the file, skipped: {missing})\n")
    extra_metrics = [m for m in EXTRA_METRICS if m in df.columns]

    stats = summarise(df, metrics + extra_metrics)
    datasets = sorted({ds for (_, ds) in stats})

    for ds in datasets:
        present_splits = [s for s in SPLIT_ORDER if (s, ds) in stats]
        print(f"=== Dataset {ds} -- stratified vs. random_original ===")

        for split_type in present_splits:
            key = (split_type, ds)
            print(f"  -- {split_type} (n_runs={stats[key]['_n']}) --")
            for m in metrics:
                if m not in stats[key]:
                    continue
                mean, std = stats[key][m]
                print(f"    {m:28s} {mean:.4f}  ± {std:.4f} (sample)")

        if len(present_splits) == 2:
            print("  -- delta (stratified - random_original) --")
            random_stats = stats[('random_original', ds)]
            strat_stats = stats[('stratified', ds)]
            for m in metrics:
                if m not in random_stats or m not in strat_stats:
                    continue
                delta = strat_stats[m][0] - random_stats[m][0]
                print(f"    {m:28s} {delta:+.4f}")

        # Amplitude R^2: carried through, not featured -- see module docstring.
        for split_type in present_splits:
            key = (split_type, ds)
            for m in extra_metrics:
                if m not in stats[key]:
                    continue
                mean, std = stats[key][m]
                print(f"    [{split_type}] {m:20s} {mean:.4f}  ± {std:.4f} (sample)")
        print()


if __name__ == '__main__':
    main()
