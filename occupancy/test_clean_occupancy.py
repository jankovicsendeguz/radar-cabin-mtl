"""A clean occupancy modell ellenőrzése az eredeti V11-hez képest, szintetikus adatokon."""

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import occupancy_data as data
import torch
import train_adc_v11_occupancy_only as trainer
from compare_occupancy import compare
from occupancy_model import initialize_like_original, load_retained_state, original_module
from occupancy_runtime import build_dataset


def run_cli(main, argv):
    old = sys.argv
    try:
        sys.argv = argv
        main()
    finally:
        sys.argv = old


def main():
    torch.set_num_threads(2)
    source = original_module()
    torch.manual_seed(42)
    original = source.JointNet(0.2)
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    clean = initialize_like_original(0.2)
    assert torch.equal(rng, torch.get_rng_state())
    for k, v in clean.state_dict().items():
        assert torch.equal(v, original.state_dict()[k]), k
    assert not any(any(x in k for x in ("living_head", "attention", "nonliving")) for k in clean.state_dict())
    assert sum(p.numel() for p in original.parameters()) == 157369
    assert sum(p.numel() for p in clean.parameters()) == 150001
    assert torch.count_nonzero(clean.grid_readout.linear.weight).item() == 0
    # Nem nulla súlyokkal is egyeznie kell.
    with torch.no_grad():
        for n, p in original.named_parameters():
            if n.startswith(("grid_readout", "modal_occupancy", "joint_occupancy")):
                p.normal_(0, 0.02)
        original.living_head[-1].bias.fill_(8.0)
        original.nonliving_residual_raw.fill_(0.5)
    load_retained_state(clean, original.state_dict())
    original.eval()
    clean.eval()
    xx = (
        torch.randn(2, 2, 24, 16),
        torch.randn(2, 2, 24, 16),
        torch.randn(2, 1, 150, 24),
        torch.randn(2, 2, 24, 8, 16),
    )
    parts = original(*xx, return_parts=True)
    raw = clean(*xx)
    assert torch.equal(raw, parts[3]), float((raw - parts[3]).abs().max())
    assert not torch.allclose(raw, parts[0]), (
        "Removing living boost must be distinguished from full-forward identity"
    )
    target = torch.tensor([[1.0, 0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0, 0.0]])
    torch.nn.functional.binary_cross_entropy_with_logits(raw, target).backward()
    torch.nn.functional.binary_cross_entropy_with_logits(parts[3], target).backward()
    for n, p in clean.named_parameters():
        ref = dict(original.named_parameters())[n]
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
        assert torch.allclose(p.grad, ref.grad, atol=1e-6, rtol=1e-5), n
    print(
        "PASS: seeded retained weights/RNG; eval logit and gradient equivalence; final boost difference; parameter counts"
    )
    with tempfile.TemporaryDirectory(prefix="v11_occ_clean_") as tmp:
        root = Path(tmp)
        rawdir = root / "npz"
        rawdir.mkdir()
        rng_np = np.random.default_rng(7)
        manifest, folds, family = [], {}, []
        for k in range(5):
            ids = []
            for j in range(2):
                rid = f"fold{k}_recording{j}"
                ids.append(rid)
                name = rid + ".npz"
                typ = ["empty"] * 5 if j == 0 else ["human", "object", "dummy", "child_seat", "human"]
                row = {
                    "Filename": name,
                    "Recording_ID": rid,
                    "Sequence_Type": "STANDARD",
                    "Label_Uncertain": "0",
                    "Dataset": "synthetic",
                    "Scenario_ID": rid,
                    **{"Seat_" + s: t for s, t in zip(data.SEATS, typ)},
                }
                manifest.append(row)
                family.append({"Recording_ID": rid, "Family": rid})
                np.savez(
                    rawdir / name,
                    spatial_static_3d=rng_np.normal(2, 1, (24, 8, 16)).astype("f4"),
                    spatial=rng_np.normal(0, 1, (150, 24, 16)).astype("f4"),
                    frame_mask=np.array([1] * 148 + [0] * 2, bool),
                    liveness=rng_np.normal(0, 1, (150, 24)).astype("f4"),
                    resp_power=rng_np.normal(0, 1, (24, 8, 16)).astype("f4"),
                    resp_ratio=rng_np.random((24, 8, 16), dtype=np.float32),
                )
            folds[f"fold_{k + 1}"] = ids
        csvpath = root / "labels.csv"
        with csvpath.open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest[0]))
            w.writeheader()
            w.writerows(manifest)
        family_path = root / "families.csv"
        with family_path.open("w") as f:
            w = csv.DictWriter(f, fieldnames=["Recording_ID", "Family"])
            w.writeheader()
            w.writerows(family)
        fp = root / "folds.json"
        fp.write_text(json.dumps(folds))
        rows, records, _ = data.read_manifest(csvpath)
        loadedfolds = data.load_folds(fp, records)
        maps = data.prepare_features_v33_elevation_split(rows, folds, rawdir)
        mod = data.load_modalities(rows, rawdir, 150)
        legacy_mod = source.data_helpers.load_modalities(rows, rawdir, 150)
        for row in rows:
            name = row["Filename"]
            assert np.array_equal(maps[name], source.summarize_npz_v33_elevation_split(rawdir / name))
            for a, b in zip(mod[name], legacy_mod[name]):
                assert np.array_equal(a, b)
        part = [r for r in rows if r["Recording_ID"] in loadedfolds[0]]
        norm = data.fit_norm(part, mod)
        md, sd = data.fit_normalization(part, {n: x[2:] for n, x in maps.items()})
        ms, ss = data.fit_normalization(part, {n: x[:2] for n, x in maps.items()})
        m, s = np.r_[ms, md], np.r_[ss, sd]
        for row in part:
            row["live_target"] = np.array([t == "human" for t in row["types"]], np.float32)
        oldds = source.build_dataset(part, maps, mod, norm, m, s)
        newds = build_dataset(part, maps, mod, norm, m, s)
        for a, b in zip(newds.tensors, oldds.tensors[:5]):
            assert torch.equal(a, b)
        print(
            "PASS: original-vs-clean feature extraction, modality preprocessing and normalized input tensors"
        )
        out = root / "run"
        run_cli(
            trainer.main,
            [
                "train",
                "--csv",
                str(csvpath),
                "--npz-dir",
                str(rawdir),
                "--folds-json",
                str(fp),
                "--family-map",
                str(family_path),
                "--output-dir",
                str(out),
                "--epochs",
                "1",
                "--patience",
                "1",
                "--batch-size",
                "2",
                "--device",
                "cpu",
                "--skip-profile",
                "--baseline-predictions",
                str(root / "none.csv"),
            ],
        )
        summary = json.loads((out / "cv_summary.json").read_text())
        assert summary["pooled_oof"]["recordings"] == 10
        assert len(list(out.glob("fold_*/best_adc_v11_occupancy_only.pt"))) == 5
        oldpred = out / "all_folds_test_predictions_recording.csv"
        result = compare(oldpred, oldpred, root / "self_comparison.json")
        assert result["exact_improved_recordings"] == result["exact_worsened_recordings"] == 0
        assert all(v == 0 for v in result["delta_clean_minus_original"]["pooled_oof"].values())
        print("PASS: all five training folds including epoch zero, checkpoints, OOF metrics and pairing")
    print("ALL TESTS PASSED. No new real-dataset accuracy claimed.")


if __name__ == "__main__":
    main()
