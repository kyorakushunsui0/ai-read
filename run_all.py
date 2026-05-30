"""
One-click runner for the full experiment pipeline.

Steps:
    1. sanity_check        — verify data integrity + physical params
    2. train LSTM          — generate dataset + train
    3. train GRU, Transformer, Mamba
    4. evaluate            — unified evaluation (NMSE, PhaseErr, AlignedGain, Rate, plots)
    5. exp_nmse_vs_horizon (NMSE vs prediction horizon K = [1,5,10,20,30])
    6. exp_rate_vs_horizon (Rate vs prediction horizon K = [1,5,10,20,30])

Before running, clean old artifacts:
    rm -f data/*.npz results/checkpoints/*.pt results/logs/*.json results/figures/*.png

Usage:
    python run_all.py
"""

import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> int:
    print(f"\n{'=' * 60}")
    print(f"RUN: {' '.join(cmd)}")
    print("=" * 60)
    result = subprocess.run(cmd, shell=False)
    if result.returncode != 0:
        print(f"Command failed with code {result.returncode}: {' '.join(cmd)}")
    return result.returncode


def main():
    project_root = Path(__file__).resolve().parent
    config = str(project_root / "configs" / "default.yaml")

    # 1. Sanity check (prints physical params + data verification)
    print("\n[Step 1/6] Running sanity check ...")
    code = run([sys.executable, str(project_root / "sanity_check.py"), "--config", config])
    if code != 0:
        print("Sanity check found issues. Review warnings above.")

    # 2. Generate dataset + train LSTM
    print("\n[Step 2/6] Generating dataset + training LSTM ...")
    code = run([sys.executable, str(project_root / "train.py"),
                "--model", "lstm", "--config", config])
    if code != 0:
        print("LSTM training failed. Aborting.")
        sys.exit(code)

    # 3. Train remaining models
    print("\n[Step 3/6] Training remaining models ...")
    for model in ["gru", "transformer", "mamba"]:
        code = run([sys.executable, str(project_root / "train.py"),
                    "--model", model, "--config", config])
        if code != 0:
            print(f"WARNING: training {model} exited with code {code}, continuing ...")

    # 4. Evaluate (NMSE, PhaseErr, AlignedGain, Rate, plots)
    print("\n[Step 4/6] Running evaluation ...")
    code = run([sys.executable, str(project_root / "evaluate.py"), "--config", config])
    if code != 0:
        print("Evaluation failed.")
        sys.exit(code)

    # 5. NMSE vs horizon  K = [1, 5, 10, 20, 30]
    print("\n[Step 5/6] Running NMSE vs horizon experiment ...")
    code = run([sys.executable, str(project_root / "experiments" / "exp_nmse_vs_horizon.py"),
                "--config", config])
    if code != 0:
        print(f"WARNING: exp_nmse_vs_horizon exited with code {code}, continuing ...")

    # 6. Rate vs horizon  K = [1, 5, 10, 20, 30]
    print("\n[Step 6/6] Running Rate vs horizon experiment ...")
    code = run([sys.executable, str(project_root / "experiments" / "exp_rate_vs_horizon.py"),
                "--config", config])
    if code != 0:
        print(f"WARNING: exp_rate_vs_horizon exited with code {code}, continuing ...")

    # Print output paths
    print("\n" + "=" * 60)
    print("Pipeline complete. Results:")
    print(f"  Checkpoints:  {project_root / 'results' / 'checkpoints'}")
    print(f"  Logs:         {project_root / 'results' / 'logs'}")
    print(f"  Figures:      {project_root / 'results' / 'figures'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
