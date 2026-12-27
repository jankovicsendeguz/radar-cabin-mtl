"""Az MTL modell összevetése a clean modellekkel és az azonos architektúrájú kontrollokkal."""

import argparse
import csv
import json
from pathlib import Path

import common
import numpy as np
from evaluation import arrays

ROOT = Path(__file__).resolve().parent


def compare_baselines(summary, current_rows=None):
    result = {}
    for task in summary["active_tasks"]:
        old = json.loads((ROOT / "reference" / f"clean_{task}_summary.json").read_text())
        a, b = old["pooled_oof"], summary[task]["pooled_oof"]
        keys = [
            "macro_auc",
            "macro_balanced_accuracy",
            "exact_seat_match",
            "living_count_mae" if task == "living" else "count_mae",
        ]
        if a["recordings"] != b["recordings"]:
            result[task] = {"comparison_refused": "recording count differs"}
            continue
        support = "human_positive_support" if task == "living" else "occupied"
        if any(a["per_seat"][s][support] != b["per_seat"][s][support] for s in common.SEATS):
            result[task] = {"comparison_refused": "seat label support differs"}
            continue
        result[task] = {
            "clean_single_task": {k: a[k] for k in keys},
            "mtl_backbone": {k: b[k] for k in keys},
            "delta_new_minus_clean": {
                k: b[k] - a[k] if a[k] is not None and b[k] is not None else None for k in keys
            },
        }
    if current_rows is not None and "living" in summary["active_tasks"]:
        reference = read_rows(ROOT / "reference/clean_living_oof.csv")
        ref = {r["Recording_ID"]: r for r in reference}
        valid = set(ref) == {r["Recording_ID"] for r in current_rows}
        keys = ["fold"] + [f"{p}_{s}" for p in ["Type", "LiveTrue"] for s in common.SEATS]
        valid = valid and all(str(ref[r["Recording_ID"]][k]) == str(r[k]) for r in current_rows for k in keys)
        if valid:
            pp = np.array(
                [[float(ref[r["Recording_ID"]]["LiveProb_" + s]) for s in common.SEATS] for r in current_rows]
            )
            q, y, _ = arrays(current_rows, "living")
            a = ((pp >= 0.5) == y).all(1)
            b = ((q >= 0.5) == y).all(1)
            result["living"]["paired_exact_improved"] = int((~a & b).sum())
            result["living"]["paired_exact_worsened"] = int((a & ~b).sum())
            result["living"]["paired_ids_labels_folds_verified"] = True
        else:
            result["living"]["paired_comparison_unavailable"] = "OOF recording IDs, labels or folds differ"
    result["historical_v11_occupancy"] = json.loads(
        (ROOT / "reference/historical_v11_occupancy_summary.json").read_text()
    )["pooled_oof"]
    return result


def read_rows(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if len({r["Recording_ID"] for r in rows}) != len(rows):
        raise ValueError("Duplicate OOF ID")
    return rows


def validate_pair(left, right):
    a = {r["Recording_ID"]: r for r in left}
    b = {r["Recording_ID"]: r for r in right}
    if set(a) != set(b):
        raise ValueError("OOF recording mismatch")
    for rid in a:
        for key in ["fold"] + [f"{p}_{s}" for p in ["Type", "OccTrue", "LiveTrue"] for s in common.SEATS]:
            if str(a[rid][key]) != str(b[rid][key]):
                raise ValueError(f"OOF label/fold mismatch {rid}/{key}")
    return [a[k] for k in sorted(a)], [b[k] for k in sorted(a)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--out", default="runs/tradeoff_comparison.json")
    a = ap.parse_args()
    root = Path(a.runs_root)
    loaded = {}
    rows = {}
    for mode in ["occupancy_only", "living_only", "multitask"]:
        folder = root / mode
        loaded[mode] = json.loads((folder / "cv_summary.json").read_text())
        rows[mode] = read_rows(folder / "all_folds_test_predictions_recording.csv")
    result = {
        "external_single_task_comparison": compare_baselines(loaded["multitask"], rows["multitask"]),
        "same_architecture_controls": {},
    }
    for task in ["occupancy", "living"]:
        mode = task + "_only"
        aa, bb = validate_pair(rows[mode], rows["multitask"])
        # A kontrollok csak a veszteségben térhetnek el, minden más beállításnak egyeznie kell.
        ca = json.loads((root / mode / "args.json").read_text())
        cb = json.loads((root / "multitask" / "args.json").read_text())
        for key in ["seed", "epochs", "patience", "batch_size", "lr", "dropout", "no_amp"]:
            if ca[key] != cb[key]:
                raise ValueError("Control training config differs: " + key)
        pa = json.loads((root / mode / "provenance.json").read_text())
        pb = json.loads((root / "multitask" / "provenance.json").read_text())
        for key in ["source_sha256", "feature_sha256", "input_manifest_sha256"]:
            if pa[key] != pb[key]:
                raise ValueError("Control provenance differs: " + key)
        for k in range(1, 6):
            fa = root / mode / f"fold_{k}"
            fb = root / "multitask" / f"fold_{k}"
            for name in ["split_recordings.json", "normalization.json"]:
                if json.loads((fa / name).read_text()) != json.loads((fb / name).read_text()):
                    raise ValueError("Control split/norm differs")
            if (
                json.loads((fa / "selection.json").read_text())["initial_state_sha256"]
                != json.loads((fb / "selection.json").read_text())["initial_state_sha256"]
            ):
                raise ValueError("Control initialization differs")
        old, new = loaded[mode][task]["pooled_oof"], loaded["multitask"][task]["pooled_oof"]
        keys = [
            "macro_auc",
            "macro_balanced_accuracy",
            "exact_seat_match",
            "living_count_mae" if task == "living" else "count_mae",
        ]
        p, y, _ = arrays(aa, task)
        q, _, _ = arrays(bb, task)
        ok = ((p >= 0.5) == y).all(1)
        nk = ((q >= 0.5) == y).all(1)
        result["same_architecture_controls"][task] = {
            "single_loss": {k: old[k] for k in keys},
            "multitask": {k: new[k] for k in keys},
            "delta_mtl_minus_single_loss": {
                k: new[k] - old[k] if new[k] is not None and old[k] is not None else None for k in keys
            },
            "exact_improved": int((~ok & nk).sum()),
            "exact_worsened": int((ok & ~nk).sum()),
        }
    profile = root / "multitask" / "resource_profile.json"
    if profile.exists():
        result["resources"] = json.loads(profile.read_text())
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    common.save_json(out, result)
    table = []
    for task in ["occupancy", "living"]:
        old = json.loads((ROOT / "reference" / f"clean_{task}_summary.json").read_text())["pooled_oof"]
        for name, m in [
            ("clean_single_task", old),
            (task + "_only_backbone", loaded[task + "_only"][task]["pooled_oof"]),
            ("multitask", loaded["multitask"][task]["pooled_oof"]),
        ]:
            table.append(
                {
                    "task": task,
                    "model": name,
                    "macro_auc": m["macro_auc"],
                    "macro_ba": m["macro_balanced_accuracy"],
                    "exact": m["exact_seat_match"],
                    "count_mae": m.get("living_count_mae", m.get("count_mae")),
                }
            )
    common.save_csv(out.with_suffix(".csv"), table)
    print(out)


if __name__ == "__main__":
    main()
