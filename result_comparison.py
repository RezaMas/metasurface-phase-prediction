
import sys
from pathlib import Path

import pandas as pd

# Columns to summarise. Edit this list if you want to add/drop metrics.
METRICS = [
    'phase_loss',
    'amplitude_mse',
    'mean_angular_error_rad',
    'median_angular_error_rad',
    'phase_r2_circular',
]

DEFAULT_PATH = Path('results') / 'task2_baseline_results.csv'


def load(path):
    path = Path(path)
    if not path.exists():
        sys.exit(f"File not found: {path}")
    if path.suffix.lower() in ('.xlsx', '.xls'):
        return pd.read_excel(path)
    return pd.read_csv(path)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH
    df = load(path)

    print(f"Loaded {len(df)} rows from {path}\n")

    # Sanity check: how many seeds per (model, dataset)? Should be 10 each.
    counts = df.groupby(['model', 'dataset']).size()
    print("Runs per model/dataset (expect 10 each):")
    for (model, ds), c in counts.items():
        flag = '' if c == 10 else '   <-- NOT 10, check for missing/dup runs'
        print(f"  {model} / {ds}: {c}{flag}")
    print()

    # Keep only metric columns that actually exist in the file.
    metrics = [m for m in METRICS if m in df.columns]
    missing = [m for m in METRICS if m not in df.columns]
    if missing:
        print(f"(note: these requested columns aren't in the file, skipped: {missing})\n")

    for (model, ds), group in df.groupby(['model', 'dataset']):
        print(f"=== Model {model}, Dataset {ds}  (n_runs={len(group)}) ===")
        for m in metrics:
            vals = group[m]
            mean = vals.mean()
            std_sample = vals.std(ddof=1)   # pandas default: sample std
            #std_pop = vals.std(ddof=0)      # numpy default: population std
            print(f"  {m:28s} {mean:.4f}  "
                  f"± {std_sample:.4f} (sample)  "
                  #f"± {std_pop:.4f} (pop)"
                  )
        print(f"  {'min/max phase_r2_circular':28s} "
              f"{group['phase_r2_circular'].min():.4f} / "
              f"{group['phase_r2_circular'].max():.4f}"
              if 'phase_r2_circular' in group else "")
        print()


if __name__ == '__main__':
    main()
