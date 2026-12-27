"""A clean living modell és a tanítási folyamat ellenőrzése szintetikus adatokon."""

import csv
import json
import sys
import tempfile
from pathlib import Path

import common
import dataset
import numpy as np
import torch
import train_cv
from metrics import compare_reference, evaluate, read_predictions
from model import LivingSeatNet
from profile_resources import profile_living


def write_csv(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cli(main, args):
    old = sys.argv
    try:
        sys.argv = args
        main()
    finally:
        sys.argv = old


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    row = {"Recording_ID": "r", "types": ["human", "dummy", "object", "child_seat", "empty"]}
    assert dataset.living_target(row).tolist() == [1, 0, 0, 0, 0]
    try:
        dataset.living_target({**row, "Live_D": "0"})
    except ValueError:
        pass
    else:
        raise AssertionError("Conflicting living label accepted")
    model = LivingSeatNet().eval()
    d = torch.randn(2, 2, 150, 24, 16)
    r = torch.randn(2, 2, 24, 8, 16)
    mask = torch.ones(2, 150, dtype=torch.bool)
    mask[:, 40:42] = False
    p = model(d, r, mask)
    assert p.shape == (2, 5) and torch.isfinite(p).all()
    altered = d.clone()
    altered[:, :, 40:42] = 100000.0
    assert torch.equal(p, model(altered, r, mask)), "Masked frame affects prediction"
    target = torch.tensor([[1.0, 0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0, 0.0]])
    torch.nn.functional.binary_cross_entropy_with_logits(p, target).backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    assert not any("occupancy" in n or "count_head" in n for n, _ in model.named_parameters())
    tokens = torch.randn(2, 150, 5, 16)
    order = torch.randperm(150)
    a = model.temporal(tokens, mask)
    b = model.temporal(tokens[:, order], mask[:, order])
    assert not torch.allclose(a, b, atol=1e-6), "Temporal order lost before encoding"
    print(
        "PASS: target semantics/conflicts; only Bx5 logits; gradients; repaired-frame invariance; temporal order sensitivity"
    )
    truth = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]])
    types = np.where(truth == 1, "human", "empty")
    pred = truth * 0.8 + 0.1
    m = evaluate(pred, truth, types)
    assert m["exact_correct"] == 2 and m["living_count_mae"] == 0 and m["macro_auc"] == 1
    assert m["per_seat"]["RL"]["roc_auc"] is None
    print("PASS: known metrics and undefined single-class AUC are handled explicitly")
    with tempfile.TemporaryDirectory(prefix="living_clean_test_") as tmp:
        root = Path(tmp)
        raw = root / "npz"
        raw.mkdir()
        rng = np.random.default_rng(32)
        rows = []
        families = []
        folds = {}
        for k in range(5):
            ids = []
            for j in range(2):
                rid = f"fold{k}_rec{j}"
                ids.append(rid)
                typ = ["empty"] * 5 if not j else ["human"] * 5
                families.append({"Recording_ID": rid, "Family": rid})
                for w in range(2):
                    filename = f"{rid}_w{w}.npz"
                    rows.append(
                        {
                            "Recording_ID": rid,
                            "Filename": filename,
                            "Start_Frame": w * 75,
                            "Frames": 150,
                            "Dataset": "synthetic",
                            "Scenario_ID": rid,
                            "Sequence_Type": "STANDARD",
                            "Label_Uncertain": "0",
                            **{f"Seat_{s}": t for s, t in zip(common.SEATS, typ)},
                        }
                    )
                    spatial = rng.normal(size=(150, 24, 16)).astype("f4")
                    power = np.power(10.0, spatial / 10.0)
                    live = (10 * np.log10(power.sum(-1))).astype("f4")
                    valid = np.ones(150, bool)
                    valid[40:42] = False
                    np.savez(
                        raw / filename,
                        spatial=spatial,
                        liveness=live,
                        frame_mask=valid,
                        resp_power=rng.normal(size=(24, 8, 16)).astype("f4"),
                        resp_ratio=rng.random((24, 8, 16), dtype=np.float32),
                    )
            folds[f"fold_{k + 1}"] = ids
        manifest = root / "labels.csv"
        write_csv(manifest, rows)
        fm = root / "families.csv"
        write_csv(fm, families)
        fp = root / "folds.json"
        fp.write_text(json.dumps(folds))
        rr, recs, _ = dataset.read_labels(manifest)
        assert all("target" not in row for row in rr)
        cache = dataset.load_cache(rr, raw)
        tr = common.make_split(list(folds.values()), 0)["train"]
        train_rows = [r for r in rr if r["Recording_ID"] in tr]
        norm = dataset.fit_normalization(train_rows, cache)
        heldout = next(r for r in rr if r["Recording_ID"] not in tr)
        name = heldout["Filename"]
        saved = cache[name]
        cache[name] = (saved[0] + 9999, saved[1] + 9999, saved[2])
        n2 = dataset.fit_normalization(train_rows, cache)
        assert all(np.array_equal(norm[k], n2[k]) for k in norm), "Held-out features influence normalization"
        cache[name] = saved
        # Egy felvétel ablakainak megkettőzése nem változtathatja meg a normalizációt.
        norm2 = dataset.fit_normalization(
            train_rows + [r for r in train_rows if r["Recording_ID"] == train_rows[0]["Recording_ID"]], cache
        )
        assert all(np.allclose(norm[k], norm2[k], atol=1e-6) for k in norm)
        invalid = raw / "bad.npz"
        np.savez(
            invalid,
            spatial=np.zeros((150, 24, 16)),
            liveness=np.zeros((150, 24)),
            frame_mask=np.zeros(150, bool),
            resp_power=np.zeros((24, 8, 16)),
            resp_ratio=np.zeros((24, 8, 16)),
        )
        try:
            dataset.load_window(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("All-invalid window accepted")
        bad = dict(folds)
        bad["fold_1"] = folds["fold_1"] + folds["fold_2"][:1]
        bp = root / "bad_folds.json"
        bp.write_text(json.dumps(bad))
        try:
            common.load_folds(bp, recs)
        except ValueError:
            pass
        else:
            raise AssertionError("Overlapping split accepted")
        print(
            "PASS: no occupancy target/static feature needed; train-only and equal-recording normalization; mask/split rejection"
        )
        out = root / "run"
        args = [
            "train_cv.py",
            "--csv",
            str(manifest),
            "--npz-dir",
            str(raw),
            "--folds-json",
            str(fp),
            "--family-map",
            str(fm),
            "--out",
            str(out),
            "--epochs",
            "1",
            "--patience",
            "1",
            "--batch-size",
            "2",
            "--threads",
            "2",
            "--device",
            "cpu",
            "--skip-profile",
            "--reference-predictions",
            str(root / "missing.csv"),
        ]
        cli(train_cv.main, args)
        summary = json.loads((out / "cv_summary.json").read_text())
        assert summary["pooled_oof"]["recordings"] == 10
        allrows = read_predictions(out / "all_folds_test_predictions_recording.csv")
        assert len(allrows) == len({r["Recording_ID"] for r in allrows}) == 10
        comparison = compare_reference(out / "all_folds_test_predictions_recording.csv", allrows)
        assert all(v == 0 for v in comparison["delta_new_minus_reference"]["pooled_oof"].values())
        ckpath = out / "fold_1/best_living_only.pt"
        ck = torch.load(ckpath, map_location="cpu", weights_only=False)
        reloaded = LivingSeatNet(**ck["model_config"])
        reloaded.load_state_dict(ck["model_state"], strict=True)
        resources = profile_living(
            root / "resources.json",
            "cpu",
            warmup=1,
            repeats=2,
            checkpoint=ckpath,
            sample_npz=raw / rr[0]["Filename"],
        )
        assert resources["total_parameters"] == 45085
        assert resources["peak_gpu_allocated_bytes"] is None and resources["conv_linear_macs"] > 0
        print(
            "PASS: five CLI training folds; checkpoint reload; delayed final OOF; actual-reference pairing; NPZ-backed resource profiling"
        )
    print("ALL TESTS PASSED. No real-dataset training accuracy claimed.")


if __name__ == "__main__":
    main()
