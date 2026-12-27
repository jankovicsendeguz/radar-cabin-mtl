"""A family-clean felosztás ellenőrzése: nincs közös felvétel, család vagy forgatókönyv a részek között."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEATS = ("D", "FP", "RL", "RC", "RR")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def audit(out=None):
    ref = ROOT.parent / "data"
    folds = json.loads((ref / "folds_family_clean.json").read_text())
    assert set(folds) == {f"fold_{k}" for k in range(1, 6)}
    raw = read_csv(ref / "labels_windows.csv")
    rows = [
        r
        for r in raw
        if r["Sequence_Type"].strip() == "STANDARD"
        and r["Label_Uncertain"].strip().lower() in ("0", "0.0", "false")
    ]
    records = {}
    windows = Counter()
    for r in rows:
        rid = r["Recording_ID"]
        typ = tuple(r["Seat_" + s].strip().lower() for s in SEATS)
        if rid in records and records[rid]["types"] != typ:
            raise ValueError("Recording label conflict")
        if any(t not in ("human", "empty", "dummy", "object", "child_seat") for t in typ):
            raise ValueError("Unknown occupant type")
        records[rid] = {"types": typ, "campaign": r.get("Dataset", ""), "scenario": r.get("Scenario_ID", "")}
        windows[rid] += 1
    fmrows = read_csv(ref / "families_used.csv")
    fm = {r["Recording_ID"]: r["Family"] for r in fmrows}
    if len(fm) != len(fmrows) or set(fm) != set(records):
        raise ValueError("Family coverage/uniqueness mismatch")
    ids = [r for v in folds.values() for r in v]
    if len(set(ids)) != len(ids) or set(ids) != set(records):
        raise ValueError("Fold coverage/overlap mismatch")
    explicit = json.loads((ref / "splits_family_clean.json").read_text())
    splits = {}
    support = []
    keys = [f"fold_{k}" for k in range(1, 6)]
    for k, name in enumerate(keys):
        parts = {
            "test": sorted(folds[name]),
            "val": sorted(folds[keys[(k + 1) % 5]]),
            "train": sorted(r for j, n in enumerate(keys) if j not in (k, (k + 1) % 5) for r in folds[n]),
        }
        if any(set(parts[p]) != set(explicit[name][p]) for p in parts):
            raise ValueError("Explicit and cyclic splits differ")
        groups = {p: {fm[r] for r in rr} for p, rr in parts.items()}
        scenarios = {
            p: {(records[r]["campaign"], records[r]["scenario"]) for r in rr if records[r]["scenario"]}
            for p, rr in parts.items()
        }
        pairs = [("train", "val"), ("train", "test"), ("val", "test")]
        overlap = {
            a + "_" + b: {
                "recordings": sorted(set(parts[a]) & set(parts[b])),
                "families": sorted(groups[a] & groups[b]),
                "scenario_ids": [list(x) for x in sorted(scenarios[a] & scenarios[b])],
            }
            for a, b in pairs
        }
        if any(v for d in overlap.values() for v in d.values()):
            raise ValueError("Recording/family/scenario leakage: " + name)
        splits[name] = {
            "parts": parts,
            "overlap": overlap,
            "families": {p: len(v) for p, v in groups.items()},
        }
        for part, rr in parts.items():
            for i, s in enumerate(SEATS):
                occ = sum(records[r]["types"][i] != "empty" for r in rr)
                live = sum(records[r]["types"][i] == "human" for r in rr)
                if part in ("train", "val") and (live in (0, len(rr)) or occ in (0, len(rr))):
                    raise ValueError("Missing train/validation class")
                support.append(
                    {
                        "fold": name,
                        "partition": part,
                        "seat": s,
                        "recordings": len(rr),
                        "windows": sum(windows[r] for r in rr),
                        "occupancy_positive": occ,
                        "occupancy_negative": len(rr) - occ,
                        "living_positive": live,
                        "living_negative": len(rr) - live,
                        "object_dummy_positive": sum(
                            records[r]["types"][i] in ("object", "dummy") for r in rr
                        ),
                    }
                )
    result = {
        "recordings": len(records),
        "windows": len(rows),
        "families": len(set(fm.values())),
        "fold_sizes": {k: len(v) for k, v in folds.items()},
        "all_recording_family_scenario_overlaps_zero": True,
        "split_sha256": hashlib.sha256((ref / "folds_family_clean.json").read_bytes()).hexdigest(),
        "input_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ref.iterdir() if p.is_file()
        },
        "splits": splits,
        "support": support,
    }
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
        with (out / "partition_support.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(support[0]))
            w.writeheader()
            w.writerows(support)
    return result


if __name__ == "__main__":
    r = audit(ROOT / "split_audit")
    print(
        json.dumps(
            {
                k: r[k]
                for k in [
                    "recordings",
                    "windows",
                    "families",
                    "fold_sizes",
                    "all_recording_family_scenario_overlaps_zero",
                ]
            },
            indent=2,
        )
    )
