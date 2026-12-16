# Reza Masoudian

"""
Determinism / CPU-only enforcement, shared by every entry-point script
(main.py, scripts/run_proposed_model.py, scripts/run_baseline_a.py, and any
future Task 2 script). Centralised here so all entry points lock down
reproducibility identically instead of drifting across separately-edited
copies.

Call order, from the top of each entry-point script:

1. force_cpu_and_hash_determinism() -- must run before numpy/tensorflow/
   pandas are imported. Sets PYTHONHASHSEED, CUDA_VISIBLE_DEVICES and
   TF_ENABLE_ONEDNN_OPTS, none of which are safe to set mid-process (see
   below), re-executing the interpreter once if they weren't already
   correct.
2. enable_full_op_determinism() -- called once, right after
   `import tensorflow as tf`, before any data loading or model building.
   Confirms CPU-only actually took effect and turns on TensorFlow's
   deterministic-op mode.

Per-run reseeding (inside run_one() / main()) uses seed_everything(seed).
"""

import os
import sys

# Why these three specifically, and why a re-exec instead of just assigning
# os.environ mid-script:
#
# - PYTHONHASHSEED only takes effect if set before the interpreter starts.
#   Assigning os.environ['PYTHONHASHSEED'] during a running process does
#   NOT change that process's own hash seed -- only a child process's. The
#   only way to actually guarantee it for the current run is to re-exec.
# - CUDA_VISIBLE_DEVICES must be set before `import tensorflow` -- TF reads
#   it once at import/init time to decide which devices exist.
# - TF_ENABLE_ONEDNN_OPTS=0 disables TensorFlow's oneDNN CPU kernels, which
#   TF itself warns reorder floating-point operations ("you may see
#   slightly different numerical results due to floating-point round-off
#   errors from different computation orders") -- confirmed present on
#   import in this environment's TF 2.18 build. This is a real, measured
#   source of run-to-run drift on CPU, not a theoretical one, so it must
#   also be set before TF is imported.
_REQUIRED_ENV = {
    'PYTHONHASHSEED': '0',
    'CUDA_VISIBLE_DEVICES': '-1',   # hide all GPUs from TensorFlow/CUDA
    'TF_ENABLE_ONEDNN_OPTS': '0',   # disable non-deterministic oneDNN CPU kernels
}


def force_cpu_and_hash_determinism():
    """Ensure PYTHONHASHSEED / CUDA_VISIBLE_DEVICES / TF_ENABLE_ONEDNN_OPTS
    are correct for this process, re-executing once if they weren't
    already (see module docstring for why re-exec is required).

    Must be called before numpy/tensorflow/pandas are imported anywhere in
    the process.
    """
    if all(os.environ.get(k) == v for k, v in _REQUIRED_ENV.items()):
        return
    print(
        'Re-executing with PYTHONHASHSEED/CUDA_VISIBLE_DEVICES/'
        'TF_ENABLE_ONEDNN_OPTS set for determinism (one-time restart)...',
        flush=True,
    )
    os.environ.update(_REQUIRED_ENV)
    # os.execv does not quote arguments on Windows, so any path containing
    # a space (this repo's own path does: "...\1- Starting project\ML\...")
    # gets silently mis-split into multiple argv entries in the re-exec'd
    # process. subprocess.run() builds the Windows command line correctly
    # (via list2cmdline) and is just as correct on POSIX, so it's used
    # unconditionally here rather than only as a Windows special-case.
    import subprocess
    result = subprocess.run([sys.executable] + sys.argv)
    sys.exit(result.returncode)


def enable_full_op_determinism():
    """Call once, after `import tensorflow as tf`, before any data/model
    work. Confirms CPU-only actually took effect and enables TensorFlow's
    deterministic-op mode.
    """
    import tensorflow as tf

    visible_gpus = tf.config.list_physical_devices('GPU')
    assert not visible_gpus, (
        f'GPU still visible despite CPU-only enforcement: {visible_gpus}. '
        'force_cpu_and_hash_determinism() must run before `import tensorflow`.'
    )
    tf.config.experimental.enable_op_determinism()
    print('CPU-only confirmed (no GPU visible); TF op determinism enabled.', flush=True)


def seed_everything(seed):
    """Seed every RNG source used anywhere in the pipeline: stdlib random,
    numpy's global state, and TensorFlow's global generator. Call once per
    model/run -- e.g. once in main(), or once per (dataset, seed) inside
    run_one() in the Task 2 sweep scripts.

    Note: MetalensDataLoader's train/val/test split does NOT depend on
    this -- it uses its own dedicated np.random.RandomState(seed),
    independent of the global numpy state seeded here (see
    src/data/data_loader.py). This function is unrelated to and does not
    change that split logic.
    """
    import random
    import numpy as np
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
