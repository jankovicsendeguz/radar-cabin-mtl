"""A három tanítási mód (occupancy_only, living_only, multitask) futtatása egymás után."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-root", default=str(ROOT / "runs"))
    a, extra = p.parse_known_args()
    if any(x in ["--mode", "--out", "--check-only"] for x in extra):
        p.error("Mode/out/check-only cannot be overridden")
    root = Path(a.runs_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "experiment_lock.json"
    if lock.exists():
        raise FileExistsError("Runner does not resume/overwrite existing experiments: " + str(lock))
    snapshot = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in ROOT.glob("*.py")}
    lock.write_text(
        json.dumps(
            {
                "source_sha256": snapshot,
                "training_args": extra,
                "modes": ["occupancy_only", "living_only", "multitask"],
            },
            indent=2,
        )
    )
    for mode in ["occupancy_only", "living_only", "multitask"]:
        if snapshot != {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in ROOT.glob("*.py")}:
            raise RuntimeError("Source changed during controlled experiment")
        subprocess.run(
            [sys.executable, str(ROOT / "train_cv.py"), "--mode", mode, "--out", str(root / mode), *extra],
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "compare_results.py"),
            "--runs-root",
            str(root),
            "--out",
            str(root / "tradeoff_comparison.json"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
