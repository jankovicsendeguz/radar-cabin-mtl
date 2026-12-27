#!/usr/bin/env python3
"""A három modell újratanítása a family-clean foldokon, változatlan beállításokkal."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from audit_split import audit, read_csv
from project_paths import DATA, PROJECTS

ROOT = Path(__file__).resolve().parent


def hash_sources(p):
    return {
        str(f.relative_to(p)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(p.rglob("*.py"))
        if not any(x in f.parts for x in ("runs", "__pycache__", ".venv", "venv"))
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz-dir", default=str(DATA / "processed_v3_3_static3d"))
    ap.add_argument("--out", default=str(ROOT / "runs/family_clean"))
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument(
        "--include-mtl-controls",
        action="store_true",
        help="5 models x 5 folds instead of the 3 main models x 5 folds",
    )
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="Validate metadata/project entrypoints and required NPZ existence; do not train",
    )
    a = ap.parse_args()
    r = audit(ROOT / "split_audit")
    projects = {k: folder for k, (folder, _) in PROJECTS.items()}
    entries = {k: script for k, (_, script) in PROJECTS.items()}
    ref = DATA
    npz = Path(a.npz_dir).expanduser().resolve()
    rows = [
        x
        for x in read_csv(ref / "labels_windows.csv")
        if x["Sequence_Type"].strip() == "STANDARD"
        and x["Label_Uncertain"].strip().lower() in ("0", "0.0", "false")
    ]
    missing = [x["Filename"] for x in rows if not (npz / x["Filename"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} NPZ hiányzik a {npz} alatt. Első 5: {missing[:5]}")
    # Hiányzó függőség már a hosszú futás előtt kiderül.
    for k, p in projects.items():
        subprocess.run(
            [sys.executable, str(p / entries[k]), "--help"], cwd=p, check=True, stdout=subprocess.DEVNULL
        )
    print(
        "CHECK PASSED: 100 recording, 732 window, 32 family, nincs dokumentált family/scenario overlap.",
        flush=True,
    )
    if a.check_only:
        return
    out = Path(a.out).expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Új output mappát adj meg: {out}")
    for p in [*projects.values(), npz, DATA]:
        if out == p or out in p.parents:
            raise ValueError("Output cannot contain source/input")
    source = {k: hash_sources(p) for k, p in projects.items()}
    shared = [
        "--npz-dir",
        str(npz),
        "--csv",
        str(ref / "labels_windows.csv"),
        "--folds-json",
        str(ref / "folds_family_clean.json"),
        "--family-map",
        str(ref / "families_used.csv"),
        "--device",
        a.device,
        "--skip-profile",
    ]
    modes = [
        (
            "clean_occupancy",
            "occupancy",
            [
                "--output-dir",
                str(out / "clean_occupancy"),
                "--baseline-predictions",
                str(ROOT / "NO_CROSS_PROTOCOL_BASELINE.csv"),
            ],
        ),
        (
            "clean_living",
            "living",
            [
                "--out",
                str(out / "clean_living"),
                "--reference-predictions",
                str(ROOT / "NO_CROSS_PROTOCOL_BASELINE.csv"),
            ],
        ),
        ("multitask", "mtl", ["--mode", "multitask", "--out", str(out / "multitask")]),
    ]
    if a.include_mtl_controls:
        modes.extend(
            (mode, "mtl", ["--mode", mode, "--out", str(out / mode)])
            for mode in ["occupancy_only", "living_only"]
        )
    out.mkdir(parents=True)
    lock = {
        "split_sha256": r["split_sha256"],
        "source_sha256": source,
        "projects": {k: str(v) for k, v in projects.items()},
        "models": [v[0] for v in modes],
    }
    (out / "experiment_lock.json").write_text(json.dumps(lock, indent=2))
    for name, key, extra in modes:
        if source != {k: hash_sources(p) for k, p in projects.items()}:
            raise RuntimeError("Project source changed during validation")
        cmd = [sys.executable, str(projects[key] / entries[key]), *shared, *extra]
        (out / (name + "_command.json")).write_text(json.dumps(cmd, indent=2))
        print("\nSTART " + name, flush=True)
        with (out / (name + "_console.log")).open("w") as log:
            p = subprocess.Popen(
                cmd, cwd=projects[key], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            for line in p.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = p.wait()
        if code:
            raise subprocess.CalledProcessError(code, cmd)
        # Az eredeti foldokhoz mért automatikus összehasonlítás itt nem érvényes viszonyítási alap,
        # ezért a fájlnévben is jelöljük.
        old = out / name / "comparison_vs_single_task.json"
        if old.exists():
            old.rename(out / name / "CROSS_PROTOCOL_NOT_PRIMARY_comparison_vs_single_task.json")
    subprocess.run(
        [sys.executable, str(ROOT / "summarize_family_clean.py"), "--runs-root", str(out)], check=True
    )
    print(f"FINISHED: {out}", flush=True)


if __name__ == "__main__":
    main()
