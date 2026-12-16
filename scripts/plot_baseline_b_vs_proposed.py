"""
Figure generation: proposed model vs. Baseline B (sine-only phase prediction).

Load-only -- this script never trains anything. For a given (dataset, seed)
it loads each model's saved `best_model.weights.h5`, rebuilds the exact test
split via the shared MetalensDataLoader and confirms it against each
checkpoint's `split_indices.npz` (see data_loader.verify_against_saved), and
draws three side-by-side comparison figures on that test split only.

Structure mirrors scripts/plot_baseline_a_vs_proposed.py (read that first).
Differences, per Baseline B's sine-only output:
  - Baseline B's raw output is sin(phi) (a single tanh node), not phase in
    radians. Phase is recovered via src/evaluation/sine_ambiguity.py's
    naive_phase_from_sin() (arcsin, principal branch, wrapped to [0, 2*pi))
    -- the exact conversion Baseline B's metrics in
    results/task2_baseline_results.csv were scored on. That conversion is
    imported, not reimplemented.
  - Figure 2 replaces Baseline A's error histogram with a naive-vs-oracle
    scatter: phi_naive (what Baseline B actually outputs) next to the
    oracle-best-of-two recovery (whichever of phi_naive / pi - phi_naive is
    closer to phi_true), to show the sin(phi) == sin(pi - phi) ambiguity
    folding the naive scatter and the oracle snapping it back to the
    diagonal. The oracle pick itself is a two-line comparison using
    sine_ambiguity.circular_angular_error (same errors sine_ambiguity_metrics
    uses internally), not a new formula.
  - Figure 1 and Figure 3 keep Baseline A's panel formulas/styling exactly
    (subplot-221-style phase scatter coloured by sin/cos error, and the
    gap-vs-phase overlay), with Baseline B's naive phase substituted for
    Baseline A's raw linear output. Baseline B's phase is left exactly as
    naive_phase_from_sin produces it -- no wrap/correction beyond that
    convention -- so the fold near phi = pi/2 (where phi and pi-phi are both
    plausible) is visible rather than hidden.
  - Metric annotations use src/evaluation/metrics.py's circular_phase_metrics
    directly, so the numbers on these figures agree with
    results/task2_baseline_results.csv exactly.

Usage:
    python scripts/plot_baseline_b_vs_proposed.py --dataset A_1073 --seed 0

--dataset must be one of A_1073, B_576, C_290 (matching the checkpoint
directory names used by scripts/run_proposed_model.py and
scripts/run_baseline_b.py). --seed selects which of the 10 saved runs
(0-9) to draw from; no seed is hardcoded, so this can be re-run across
seeds to pick a representative one.

Requires a matching checkpoint (best_model.weights.h5 + split_indices.npz)
for BOTH models at the requested (dataset, seed) -- as of writing,
checkpoints_proposed_model/C_290 has no saved runs, so C_290 will raise a
clear error rather than silently falling back to anything.

Writes (under figures/baseline_b_comparison/), one call = 3 files:
    <dataset>_seed<seed>_phase_scatter.png        -- Figure 1
    <dataset>_seed<seed>_naive_vs_oracle.png       -- Figure 2
    <dataset>_seed<seed>_gap_phase.png             -- Figure 3
"""
import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))  # so `import src...` works regardless of cwd

# Must run before numpy/tensorflow are imported -- see src/utils/determinism.py
from src.utils.determinism import force_cpu_and_hash_determinism, enable_full_op_determinism
force_cpu_and_hash_determinism()

os.environ.setdefault('MPLBACKEND', 'Agg')

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

enable_full_op_determinism()

from src.data.data_loader import MetalensDataLoader
from src.models.base_model import BaseMetalensModel
from src.models.baseline_b_sine_only import BaselineBSineOnly
from src.evaluation.metrics import circular_phase_metrics
from src.evaluation.sine_ambiguity import naive_phase_from_sin, circular_angular_error


# Must match scripts/run_proposed_model.py / scripts/run_baseline_b.py --
# the saved split depends on val_split/test_split as well as seed, and the
# model constructors need a value even though it's unused at inference time.
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
INPUT_DIM = 4
VAL_SPLIT, TEST_SPLIT = 0.2, 0.1

DATASETS = {
    'A_1073': 'DatasetA.xlsx',
    'B_576': 'DatasetB.xlsx',
    'C_290': 'DatasetC.xlsx',
}

PROPOSED_CKPT_ROOT = REPO_ROOT / 'checkpoints_proposed_model'
BASELINE_B_CKPT_ROOT = REPO_ROOT / 'checkpoints_baseline_b'
OUT_DIR = REPO_ROOT / 'figures' / 'baseline_b_comparison'

# Same palette as src/utils/visualization.py, so these read as the same
# figure family as the ones main.py already produces.
TRUE_COLOR = '#CA6C0F'
PRED_COLOR = '#007C89'


def _require_checkpoint(ckpt_dir, model_label):
    weights = ckpt_dir / 'best_model.weights.h5'
    split = ckpt_dir / 'split_indices.npz'
    missing = [p for p in (weights, split) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{model_label} checkpoint incomplete at {ckpt_dir}: "
            f"missing {[str(p.name) for p in missing]}. "
            "This script only loads saved checkpoints and will not train one."
        )


def load_test_split(dataset_name, seed, proposed_ckpt_dir, baseline_b_ckpt_dir):
    """Rebuild the exact test split both models were evaluated on, and
    verify it against each checkpoint's saved split_indices.npz. Raises if
    either doesn't match -- never silently evaluate on the wrong partition."""
    excel_path = REPO_ROOT / DATASETS[dataset_name]
    loader = MetalensDataLoader(
        excel_path=excel_path, batch_size=BATCH_SIZE,
        val_split=VAL_SPLIT, test_split=TEST_SPLIT, seed=seed,
    )
    loader.load_data()
    loader.verify_against_saved(proposed_ckpt_dir / 'split_indices.npz')
    loader.verify_against_saved(baseline_b_ckpt_dir / 'split_indices.npz')
    _, _, test_data = loader.load_data()
    return test_data


def get_proposed_predictions(ckpt_dir, test_data):
    model = BaseMetalensModel(input_dim=INPUT_DIM, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
    model.model.load_weights(ckpt_dir / 'best_model.weights.h5')

    phase_true, phase_pred, amp_true, amp_pred, gaps = [], [], [], [], []
    for inputs, targets, metadata in test_data:
        amp_p, phase_components_p = model.call(inputs)
        phase_pred.append(model.convert_phase_components_to_angle(phase_components_p).numpy())
        phase_true.append(tf.cast(targets[:, 1], tf.float32).numpy())
        amp_pred.append(amp_p.numpy().flatten())
        amp_true.append(tf.cast(targets[:, 0], tf.float32).numpy())
        gaps.append((metadata['period'] - metadata['diameter']).numpy())

    return dict(
        phase_true=np.concatenate(phase_true), phase_pred=np.concatenate(phase_pred),
        amp_true=np.concatenate(amp_true), amp_pred=np.concatenate(amp_pred),
        gaps=np.concatenate(gaps),
    )


def get_baseline_b_predictions(ckpt_dir, test_data):
    """Run Baseline B and recover phase via the naive arcsin conversion plus
    the oracle-best-of-two, both from src/evaluation/sine_ambiguity.py."""
    model = BaselineBSineOnly(input_dim=INPUT_DIM, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
    model.model.load_weights(ckpt_dir / 'best_model.weights.h5')

    phase_true, sin_pred, amp_true, amp_pred, gaps = [], [], [], [], []
    for inputs, targets, metadata in test_data:
        amp_p, sin_p = model.call(inputs)
        sin_pred.append(tf.reshape(sin_p, [-1]).numpy())
        phase_true.append(tf.cast(targets[:, 1], tf.float32).numpy())
        amp_pred.append(amp_p.numpy().flatten())
        amp_true.append(tf.cast(targets[:, 0], tf.float32).numpy())
        gaps.append((metadata['period'] - metadata['diameter']).numpy())

    phase_true = np.concatenate(phase_true)
    sin_pred = np.concatenate(sin_pred)

    # phi_naive -- the same arcsin -> [0, 2*pi) conversion Baseline B's
    # primary metrics were scored on. Not reimplemented here.
    phase_naive = naive_phase_from_sin(sin_pred)
    phase_other = np.pi - phase_naive  # sin(pi - phi_naive) == sin(phi_naive) always

    err_naive = circular_angular_error(phase_true, phase_naive)
    err_other = circular_angular_error(phase_true, phase_other)
    oracle_picks_other = err_other < err_naive
    phase_oracle = np.where(oracle_picks_other, phase_other, phase_naive)

    return dict(
        phase_true=phase_true, phase_pred=phase_naive, phase_oracle=phase_oracle,
        amp_true=np.concatenate(amp_true), amp_pred=np.concatenate(amp_pred),
        gaps=np.concatenate(gaps),
    )


def _sin_cos_point_errors(phase_true, phase_pred):
    """Euclidean error in sin/cos space -- same formula as
    circular_phase_metrics()/plot_phase_prediction_comparison(), so the
    colouring here agrees with phase_loss in the results CSV."""
    sin_t, cos_t = np.sin(phase_true), np.cos(phase_true)
    sin_p, cos_p = np.sin(phase_pred), np.cos(phase_pred)
    return np.sqrt((cos_p - cos_t) ** 2 + (sin_p - sin_t) ** 2)


def _angular_errors(phase_true, phase_pred):
    """Same formula as circular_phase_metrics()'s angular_diff."""
    sin_t, cos_t = np.sin(phase_true), np.cos(phase_true)
    sin_p, cos_p = np.sin(phase_pred), np.cos(phase_pred)
    return np.arccos(np.clip(cos_t * cos_p + sin_t * sin_p, -1.0, 1.0))


def plot_phase_scatter(proposed, baseline_b, dataset_name, seed, out_path):
    """Figure 1 -- true vs. predicted phase, coloured by sin/cos error.
    Same panel as phase_comparison.png's subplot 221 (Figure V-b), drawn
    side by side for both models. Baseline B uses phi_naive, left exactly
    as the naive arcsin convention produces it -- the fold/lambda shape
    around pi/2 (where phi and pi-phi are both plausible) is the thing
    this figure must show, so it is not wrapped or corrected further."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, results, title in [
        (axes[0], proposed, 'Proposed model'),
        (axes[1], baseline_b, 'Baseline B (sine-only)'),
    ]:
        errors = _sin_cos_point_errors(results['phase_true'], results['phase_pred'])
        sc = ax.scatter(results['phase_true'], results['phase_pred'], c=errors,
                         alpha=1, s=40, cmap='viridis')
        ax.plot([0, 2 * np.pi], [0, 2 * np.pi], color='#a90505', linestyle='--')
        m = circular_phase_metrics(results['phase_true'], results['phase_pred'])
        ax.set_xlabel('True Phase (radians)')
        ax.set_ylabel('Predicted Phase (radians)')
        # Metrics live in the title block, above the axes, so they never
        # sit over data points.
        ax.set_title(
            f"{title}\n"
            f"Mean err: {m['mean_angular_error_rad']:.4f} rad  |  "
            f"Median err: {m['median_angular_error_rad']:.4f} rad  |  "
            f"R2: {m['phase_r2_circular']:.4f}",
            fontsize=10,
        )
        ax.grid(True)
        fig.colorbar(sc, ax=ax, label='Error in sine/cosine space')
    fig.suptitle(f'True vs. Predicted Phase -- {dataset_name}, seed {seed}')
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight', dpi=300)
    plt.close(fig)


def plot_naive_vs_oracle(baseline_b, dataset_name, seed, out_path):
    """Figure 2 -- Baseline B's naive recovery vs. the oracle-best-of-two.
    Replaces Baseline A's error histogram: the point here is the phi vs.
    pi-phi ambiguity, not the error distribution. Same scatter style as
    Figure 1 (coloured by sin/cos error, red dashed diagonal) so the two
    panels read as directly comparable -- naive folds off the diagonal
    near pi/2, oracle snaps back onto it."""
    phase_true = baseline_b['phase_true']
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, phase_pred, title in [
        (axes[0], baseline_b['phase_pred'], 'Naive recovery (arcsin)'),
        (axes[1], baseline_b['phase_oracle'], 'Oracle best-of-two'),
    ]:
        errors = _sin_cos_point_errors(phase_true, phase_pred)
        # Display-only: the oracle branch (pi - phi_naive) can be negative
        # (down to -pi) since phase_naive is wrapped to [0, 2*pi) but pi -
        # phase_naive is not. Wrapping here only re-locates points by 2*pi
        # for the scatter -- sin/cos-based errors and colouring above are
        # already invariant to this, so nothing computed is affected.
        phase_plot = np.mod(phase_pred, 2 * np.pi)
        sc = ax.scatter(phase_true, phase_plot, c=errors, alpha=1, s=40, cmap='viridis')
        ax.plot([0, 2 * np.pi], [0, 2 * np.pi], color='#a90505', linestyle='--')
        mean_err = float(np.mean(_angular_errors(phase_true, phase_pred)))
        ax.set_xlabel('True Phase (radians)')
        ax.set_ylabel('Recovered Phase (radians)')
        ax.set_title(f"{title}\nMean angular error: {mean_err:.4f} rad", fontsize=10)
        ax.grid(True)
        fig.colorbar(sc, ax=ax, label='Error in sine/cosine space')
    fig.suptitle(f'Baseline B: Naive vs. Oracle Phase Recovery -- {dataset_name}, seed {seed}')
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight', dpi=300)
    plt.close(fig)


def plot_gap_phase(proposed, baseline_b, dataset_name, seed, out_path):
    """Figure 3 -- gap size vs. phase, true vs. predicted overlaid. Same
    panel as gap_phase_relationship.png (Figure V-a), drawn side by side.
    Baseline B uses phi_naive (unmodified naive convention)."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, results, title in [
        (axes[0], proposed, 'Proposed model'),
        (axes[1], baseline_b, 'Baseline B (sine-only)'),
    ]:
        gaps = results['gaps']
        sort_idx = np.argsort(gaps)
        sorted_gaps = gaps[sort_idx]
        sorted_true = results['phase_true'][sort_idx]
        sorted_pred = results['phase_pred'][sort_idx]

        ax.scatter(sorted_gaps, sorted_true, label='True Phase', alpha=0.8,
                   marker='o', color=TRUE_COLOR)
        ax.scatter(sorted_gaps, sorted_pred % (2 * np.pi), label='Predicted Phase',
                   alpha=0.6, marker='x', color=PRED_COLOR)
        ax.set_xlabel('Gap Size (nm)')
        ax.set_ylabel('Phase (radians)')
        ax.set_title(title)
        ax.legend()
        ax.grid(True)
    fig.suptitle(f'Gap Size vs. Phase Relationship -- {dataset_name}, seed {seed}')
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight', dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description='Draw proposed-vs-Baseline-B comparison figures from saved checkpoints only.'
    )
    parser.add_argument('--dataset', required=True, choices=sorted(DATASETS.keys()))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR)
    args = parser.parse_args()

    proposed_ckpt_dir = PROPOSED_CKPT_ROOT / args.dataset / f'seed_{args.seed}'
    baseline_b_ckpt_dir = BASELINE_B_CKPT_ROOT / args.dataset / f'seed_{args.seed}'
    _require_checkpoint(proposed_ckpt_dir, 'Proposed model')
    _require_checkpoint(baseline_b_ckpt_dir, 'Baseline B')

    print(f'Loading test split for {args.dataset}, seed {args.seed} (verified against both checkpoints)...')
    test_data = load_test_split(args.dataset, args.seed, proposed_ckpt_dir, baseline_b_ckpt_dir)

    print('Running proposed model on the test split...')
    proposed = get_proposed_predictions(proposed_ckpt_dir, test_data)
    print('Running Baseline B on the test split...')
    baseline_b = get_baseline_b_predictions(baseline_b_ckpt_dir, test_data)
    print(f'n_test = {len(proposed["phase_true"])}')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f'{args.dataset}_seed{args.seed}'

    plot_phase_scatter(proposed, baseline_b, args.dataset, args.seed,
                        args.out_dir / f'{prefix}_phase_scatter.png')
    plot_naive_vs_oracle(baseline_b, args.dataset, args.seed,
                          args.out_dir / f'{prefix}_naive_vs_oracle.png')
    plot_gap_phase(proposed, baseline_b, args.dataset, args.seed,
                    args.out_dir / f'{prefix}_gap_phase.png')

    print(f'Saved 3 figures to {args.out_dir}')


if __name__ == '__main__':
    main()
