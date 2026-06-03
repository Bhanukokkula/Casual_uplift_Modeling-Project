"""Top-level entry point: run the full pipeline in order."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SCRIPTS = [
    "scripts/01_download_data.py",
    "scripts/02_run_psm.py",
    "scripts/03_estimate_ate.py",
    "scripts/04_run_uplift.py",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument(
        "--from-step",
        type=int,
        default=1,
        choices=[1, 2, 3, 4],
        help="Start from this step (1=download, 2=PSM, 3=ATE, 4=uplift).",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    scripts = SCRIPTS[args.from_step - 1:]

    for script in scripts:
        cmd = [sys.executable, script, "--config", args.config]
        print(f"\n{'='*60}\nRunning: {' '.join(cmd)}\n{'='*60}")
        result = subprocess.run(cmd, cwd=root)
        if result.returncode != 0:
            print(f"Step failed: {script}", file=sys.stderr)
            sys.exit(result.returncode)

    print("\nAll steps completed.")


if __name__ == "__main__":
    main()
