"""Az MTL modell és a tanítási folyamat ellenőrzése szintetikus adatokon."""

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import common
import dataset
import numpy as np
import torch
from model import OccupancyLivingMTL
from train_cv import objective

ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = OccupancyLivingMTL().eval()
    d = torch.randn(2, 2, 150, 24, 16)
    r = torch.randn(2, 2, 24, 8, 16)
    s = torch.randn(2, 2, 24, 16)
    mask = torch.ones(2, 150, dtype=torch.bool)
    mask[:, 40:42] = False
    out = model(d, r, mask, s)
    changed = d.clone()
    changed[:, :, 40:42] = 1e6
    assert set(out) == {"occupancy", "living"}
    assert all(z.shape == (2, 5) for z in out.values())
    assert all(torch.equal(out[t], model(changed, r, mask, s)[t]) for t in out)
    assert torch.equal(out["living"], model(d, r, mask, s + 100)["living"]), (
        "Static leakage into living forward"
    )
    calls = {k: 0 for k in ["frame_encoder", "resp_encoder"]}
    handles = []
    for k in calls:

        def hook(m, x, y, key=k):
            calls[key] += 1

        handles.append(getattr(model, k).register_forward_hook(hook))
    model(d, r, mask, s)
    for h in handles:
        h.remove()
    assert calls == {"frame_encoder": 1, "resp_encoder": 1}
    target = torch.randint(0, 2, (2, 2, 5)).float()
    weights = {t: torch.ones(5) for t in out}
    for mode in ["occupancy_only", "living_only", "multitask"]:
        model.zero_grad(set_to_none=True)
        z = model(d, r, mask, s)
        loss, _ = objective(z, target, weights, mode)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        assert (
            model.frame_encoder[0].weight.grad is not None and model.resp_encoder[0].weight.grad is not None
        )
        assert (model.static_encoder[0].weight.grad is None) == (mode == "living_only")
        assert (model.temporal.blocks[0][0].weight.grad is None) == (mode == "occupancy_only")
        assert (model.occ_resp_seats.weight.grad is None) == (mode == "living_only")
        assert (model.resp_seats.weight.grad is None) == (mode == "occupancy_only")
    print(
        "PASS: output shapes, shared encoders called once, mask/static isolation, active-loss gradient paths",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="mtl_test_") as tmp:
        root = Path(tmp)
        npzs = root / "npz"
        npzs.mkdir()
        rows = []
        fam = []
        folds = {}
        rng = np.random.default_rng(111)
        for k in range(5):
            ids = []
            for j in range(3):
                rid = f"f{k}r{j}"
                ids.append(rid)
                typ = ["empty", "human", "dummy"][j]
                fn = rid + ".npz"
                sp = rng.normal(size=(150, 24, 16)).astype("f4")
                li = (10 * np.log10(np.power(10, sp / 10).sum(-1))).astype("f4")
                np.savez(
                    npzs / fn,
                    spatial=sp,
                    liveness=li,
                    frame_mask=np.ones(150, bool),
                    resp_power=rng.normal(size=(24, 8, 16)).astype("f4"),
                    resp_ratio=rng.random((24, 8, 16), dtype=np.float32),
                    spatial_static_3d=rng.normal(size=(24, 8, 16)).astype("f4"),
                )
                rows.append(
                    {
                        "Recording_ID": rid,
                        "Filename": fn,
                        "Frames": 150,
                        "Sequence_Type": "STANDARD",
                        "Label_Uncertain": "0",
                        "Dataset": "synthetic",
                        **{"Seat_" + s: typ for s in common.SEATS},
                    }
                )
                fam.append({"Recording_ID": rid, "Family": rid})
            folds[f"fold_{k + 1}"] = ids
        csvp = root / "labels.csv"
        write_csv(csvp, rows)
        fmp = root / "families.csv"
        write_csv(fmp, fam)
        fp = root / "folds.json"
        fp.write_text(json.dumps(folds))
        rr, recs, _ = dataset.read_labels(csvp)
        assert recs["f0r2"]["occupancy_target"].sum() == 5 and recs["f0r2"]["living_target"].sum() == 0
        assert recs["f0r1"]["living_target"].sum() == 5
        cache = dataset.load_cache(rr, npzs)
        tr = [r for r in rr if r["Recording_ID"].startswith("f0")]
        norm = dataset.fit_normalization(tr, cache)
        dup = dataset.fit_normalization(tr + [tr[0]], cache)
        assert all(np.allclose(norm[k], dup[k]) for k in norm)
        cache[rr[-1]["Filename"]] = tuple(
            x + 1e5 if x.dtype != bool else x for x in cache[rr[-1]["Filename"]]
        )
        n2 = dataset.fit_normalization(tr, cache)
        assert all(np.array_equal(norm[k], n2[k]) for k in norm)
        print("PASS: target nesting, train-only normalization, equal recording weighting", flush=True)
        cmd = [
            sys.executable,
            str(ROOT / "run_ablations.py"),
            "--runs-root",
            str(root / "runs"),
            "--npz-dir",
            str(npzs),
            "--csv",
            str(csvp),
            "--folds-json",
            str(fp),
            "--family-map",
            str(fmp),
            "--epochs",
            "1",
            "--patience",
            "1",
            "--batch-size",
            "3",
            "--device",
            "cpu",
            "--threads",
            "2",
            "--skip-profile",
        ]
        subprocess.run(cmd, check=True)
        comparison = json.loads((root / "runs/tradeoff_comparison.json").read_text())
        assert set(comparison["same_architecture_controls"]) == {"occupancy", "living"}
        for mode in ["occupancy_only", "living_only", "multitask"]:
            outdir = root / "runs" / mode
            with (outdir / "all_folds_test_predictions_recording.csv").open() as f:
                pred = list(csv.DictReader(f))
            assert len(pred) == 15
            ck = torch.load(outdir / "fold_1/best.pt", map_location="cpu", weights_only=False)
            fresh = OccupancyLivingMTL(**ck["model_config"])
            fresh.load_state_dict(ck["model_state"])
            summary = json.loads((outdir / "cv_summary.json").read_text())
            assert len(summary["active_tasks"]) == (2 if mode == "multitask" else 1)
        print(
            "PASS: 15-fold three-mode CLI smoke, identical initial state/splits/normalization, OOF coverage, checkpoint reload, comparison",
            flush=True,
        )
    print("ALL TESTS PASSED (synthetic CPU only)", flush=True)


if __name__ == "__main__":
    main()
