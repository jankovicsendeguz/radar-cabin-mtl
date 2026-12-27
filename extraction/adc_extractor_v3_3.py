#!/usr/bin/env python3
"""Nyers ADC-felvételek átalakítása ablakonkénti jellemzőkké (V3.3).

A 2026. júliusi és szeptemberi mérési kampány eltérő mappaneveit közös címkesémára hozza.
Üléssorrend mindenhol: D, FP, RL, RC, RR.

Kimenet az --out mappában:
  <mérés>_win_XXX.npz   ablakonkénti jellemzők
  labels_windows.csv    ablakonkénti címkék és metaadatok
  recordings.csv        felvételenkénti összefoglaló
  meta.json             radar- és feldolgozási paraméterek

Használat:
  python adc_extractor_v3_3.py --raw <júliusi mappa> --raw <szeptemberi mappa> --out <kimenet>
  python adc_extractor_v3_3.py --raw ... --out ... --only 2-1-1
  python adc_extractor_v3_3.py --out ... --labels-only
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import tempfile
import traceback
import warnings

import numpy as np
import pandas as pd

TZ = dt.timezone(dt.timedelta(hours=2))
EXTRACTOR_VERSION = "adc-v3.3-static3d"

# --- Radar: AWRL6844EVM
NUM_RX, NUM_TX = 4, 4
ADC_SAMPLES = 256
CHIRPS_PER_FRAME = 16
SAMPLES_PER_FRAME = ADC_SAMPLES * NUM_RX * NUM_TX * CHIRPS_PER_FRAME  # 65536
TX_SIGN = np.array([1, -1, 1, -1], dtype=np.float32)  # SWRU630B Table 3-1 (Device+EVM)
TX_POS = [(0, 0), (0, 2), (2, 2), (2, 0)]  # 4x4 virtuális rács (sor=eleváció)
RX_POS = [(0, 0), (0, 1), (1, 1), (1, 0)]
FLIP_AZ = False
FLIP_EL = False
FRAME_PERIOD_S = 0.100  # feltételezett érték, a radar konfigurációs fájlja nem állt rendelkezésre

# --- Feldolgozási paraméterek
FRAMES_PER_WINDOW = 150  # 15 s, 10 frame/s
STEP_SIZE = 75  # 50% időbeli átfedés
RANGE_MIN_BIN, RANGE_MAX_BIN = 4, 28  # a kabin nagyjából az 5-15. bin között van
N_AZ, N_EL = 16, 8
RESP_BAND_BPM = (6, 54)
SKIP_FIRST_FRAMES = 2
SAVE_RECORDING_CUBE = False  # sok helyet foglal

# --- Címkék
SEATS = ["D", "FP", "RL", "RC", "RR"]  # üléssorrend mindenhol
EMPTY, HUMAN, DUMMY, OBJECT, CHILD_SEAT = "empty", "human", "dummy", "object", "child_seat"
NONLIVING = (DUMMY, OBJECT, CHILD_SEAT)

# 2026. júliusi mappanevek
OLD_RE = re.compile(
    r"^(?P<id>c\d+)_(?P<occ>.+?)_(?P<eng>E[01])_(?P<ac>AC[01])_(?P<door>\d+)"
    r"(?:_(?P<scen>.+))?$",
    re.IGNORECASE,
)
OLD_ROLES = {"P": HUMAN, "D": DUMMY, "C": CHILD_SEAT}
OLD_SEAT_ORDER = ["D", "FP", "RR", "RC", "RL"]  # a júliusi zónák sorrendje

# 2026. szeptemberi mappanevek
NEW_RE = re.compile(
    r"^(?P<sid>\d+(?:-\d+)+)_(?P<veh>[A-Za-z0-9]+)"
    r"_(?P<D>[EHDO])_(?P<FP>[EHDO])_(?P<RL>[EHDO])_(?P<RC>[EHDO])_(?P<RR>[EHDO])"
    r"_(?P<beh>[a-z]+)_(?P<out>out-[a-z]+)_(?P<win>[a-z]+)(?:_(?P<bpm>\d+))?$",
    re.IGNORECASE,
)
NEW_CODES = {"E": EMPTY, "H": HUMAN, "D": DUMMY, "O": OBJECT}


# Kézi címkejavítások: ha a fájlnév nem egyezik a mérési terv leírásával, a leírás számít.
# A javított sorokat a Label_Corrected oszlop jelöli. Kulcs: Scenario_ID.
LABEL_CORRECTIONS = {
    # A leírás szerint az első utasülésen is hátizsák van, a fájlnév szerint üres.
    "2_3_3_1": ({"FP": OBJECT}, "terv: dummy Driver; backpack Front passenger; backpack Rear right"),
    # A leírás szerint FP + RC, a fájlnév szerint FP + RR.
    "3_1_1": ({"RC": HUMAN, "RR": EMPTY}, "terv: Front passenger + Rear center, 14 BPM"),
    "3_1_2": ({"RC": HUMAN, "RR": EMPTY}, "terv: Front passenger + Rear center, 8 BPM"),
    "3_1_3": ({"RC": HUMAN, "RR": EMPTY}, "terv: Front passenger + Rear center, 26 BPM"),
    # A leírás szerint ember ül az RL ülésen, a fájlnév szerint üres a kocsi.
    "5_1_5": ({"RL": HUMAN}, "terv: Human rear left, phonecall, static, 0 BPM (légzés-visszatartás)"),
    # A leírásban az RL és az RR szerepe fel van cserélve a fájlnévhez képest.
    "3_3_4_2": ({"RL": HUMAN, "RR": OBJECT}, "terv: D+RL ember, FP+RR tárgy, RC dummy"),
    "3_3_4_3": ({"RL": DUMMY, "RR": OBJECT}, "terv: D+RC ember, FP+RR tárgy, RL dummy"),
}

# Ülésenkénti légzésszám a mérési terv leírása alapján.
PLAN_BPM_BY_SEAT = {
    **{f"2_1_1_{i}": {s: 16} for i, s in enumerate(SEATS, 1)},
    "2_1_2_1": {"RL": 10},
    "2_1_2_2": {"RL": 30},
    **{f"2_2_1_{i}": {s: 16} for i, s in enumerate(SEATS, 1)},
    **{f"2_3_1_{i}": {s: 16} for i, s in enumerate(SEATS, 1)},
    "2_3_2_1": {"RC": 10},
    "2_3_2_2": {"RC": 30},
    **{f"2_4_1_{i}": {s: 16} for i, s in enumerate(SEATS, 1)},
    "3_1_1": {"FP": 14, "RC": 14},
    "3_1_2": {"FP": 8, "RC": 8},
    "3_1_3": {"FP": 26, "RC": 26},
    "3_2_1": {"RL": 14, "RR": 14},
    "5_1_1": {"RR": 0},
    "5_1_2": {"RR": 0},
    "5_1_3": {"RL": 16},
    "5_1_5": {"RL": 0},
    "6_1_1": {"RL": 16},
    "6_1_2": {"RL": 16},
    "6_1_3": {"RL": 10},
    "6_1_4": {"RL": 10},
    "6_1_5": {"RL": 10},
    "6_2_1": {"RL": 15, "RR": 6},
    "6_2_2": {"FP": 12, "RC": 17},
    "6_3_1": {"D": 15, "RR": 24},
    "6_3_2": {"D": 17, "RR": 10},
    "6_3_3": {"FP": 10, "RL": 20},
    "6_3_4": {"FP": 4},
    "6_3_5": {"D": 12},
    "6_3_6": {"RL": 15},
    "6_3_7": {"RL": 14, "RR": 26},
}

PLAN_BEHAVIOUR_CORRECTIONS = {
    "6_1_4": "static",  # fájlnévben dynamic, a mérési leírás szerint az utas statikus
}

OLD_LABEL_CORRECTIONS = {
    # A fájlnév RL dummy-t ír, a júliusi napló szerint RC ember + RR dummy volt.
    "c14_pd-rc_and_rl_e0_ac0_0": ({"RL": EMPTY, "RC": HUMAN, "RR": DUMMY}, "napló: human RC + dummy RR"),
}


def _refresh_label(lab):
    lab["N_Human"] = sum(1 for st in SEATS if lab[f"Seat_{st}"] == HUMAN)
    lab["N_Object"] = sum(1 for st in SEATS if lab[f"Seat_{st}"] in NONLIVING)
    lab["Scene_Class"] = "Living" if lab["N_Human"] else ("Object" if lab["N_Object"] else "Empty")
    for st in SEATS:
        lab[f"Live_{st}"] = int(lab[f"Seat_{st}"] == HUMAN)
    return lab


def apply_corrections(lab, recording_name):
    """Címkejavítás a mérési terv és a napló alapján; a fájlnévből kapott értékek is megmaradnak."""
    for st in SEATS:
        lab[f"Filename_Seat_{st}"] = lab[f"Seat_{st}"]
    lab["BPM_Filename"] = lab.get("BPM", "")
    fixes = []
    if lab["Dataset"] == "2026_09" and lab.get("Scenario_ID") in LABEL_CORRECTIONS:
        fixes.append(LABEL_CORRECTIONS[lab["Scenario_ID"]])
    old_key = recording_name.lower()
    if old_key in OLD_LABEL_CORRECTIONS:
        fixes.append(OLD_LABEL_CORRECTIONS[old_key])

    changed, reasons = [], []
    for seats, why in fixes:
        reasons.append(why)
        for st, val in seats.items():
            if lab[f"Seat_{st}"] != val:
                changed.append(f"{st}: {lab[f'Seat_{st}']}->{val}")
            lab[f"Seat_{st}"] = val

    sid = lab.get("Scenario_ID")
    if sid in PLAN_BEHAVIOUR_CORRECTIONS:
        new_beh = PLAN_BEHAVIOUR_CORRECTIONS[sid]
        if lab["Behaviour"] != new_beh:
            changed.append(f"Behaviour: {lab['Behaviour']}->{new_beh}")
            lab["Behaviour"] = new_beh

    seat_bpms = PLAN_BPM_BY_SEAT.get(sid, {}) if lab["Dataset"] == "2026_09" else {}
    for st in SEATS:
        lab[f"BPM_{st}"] = seat_bpms.get(st, "")
    if seat_bpms:
        vals = sorted(set(seat_bpms.values()))
        lab["BPM"] = vals[0] if len(vals) == 1 else ""
        lab["BPM_Source"] = "measurement_description"
        if lab["BPM_Filename"] != "" and (len(vals) != 1 or lab["BPM_Filename"] != vals[0]):
            reasons.append(f"fájlnév BPM={lab['BPM_Filename']}, leírás BPM={seat_bpms}")
    else:
        lab["BPM_Source"] = "filename" if lab.get("BPM", "") != "" else "unknown"

    _refresh_label(lab)
    lab["Label_Corrected"] = "; ".join(changed)
    lab["Label_Source"] = "measurement_description" if fixes or seat_bpms else "filename"
    if reasons:
        old = lab.get("Label_Issues", "")
        lab["Label_Issues"] = "; ".join(x for x in [old, *reasons] if x)
    return lab


def _finish(seats, extra):
    n_human = sum(1 for v in seats.values() if v == HUMAN)
    n_obj = sum(1 for v in seats.values() if v in NONLIVING)
    return {
        **{f"Seat_{s}": seats[s] for s in SEATS},
        **{f"Live_{s}": int(seats[s] == HUMAN) for s in SEATS},
        "N_Human": n_human,
        "N_Object": n_obj,
        "Scene_Class": "Living" if n_human else ("Object" if n_obj else "Empty"),
        **extra,
    }


def parse_old(name):
    """Júliusi mappanév, például: c06_P-RL_E0_AC0_0."""
    fn = re.sub(r"(?<=_)EO(?=_)", "E0", name.strip(), flags=re.IGNORECASE)
    fn = re.sub(r"(?<=_)ACO(?=_)", "AC0", fn, flags=re.IGNORECASE)
    m = OLD_RE.match(fn)
    if not m:
        return None
    occ = m.group("occ").upper()
    seats = {s: EMPTY for s in SEATS}
    issues = []
    if occ != "0":
        roles, seat_part = occ.split("-", 1) if "-" in occ else ("P", occ)
        seat_list = [s for s in re.split(r"_AND_|_", seat_part) if s]
        role_seq = roles * len(seat_list) if len(roles) == 1 else roles
        if len(role_seq) != len(seat_list):
            issues.append(f"szerep/ülés eltérés: {occ}")
            role_seq = (roles + roles[-1] * len(seat_list))[: len(seat_list)]
        for r, st in zip(role_seq, seat_list):
            if st in SEATS and r in OLD_ROLES:
                seats[st] = OLD_ROLES[r]
            else:
                issues.append(f"ismeretlen: {r}-{st}")
    scen = (m.group("scen") or "").strip()
    door = int(m.group("door"))
    n_human = sum(1 for v in seats.values() if v == HUMAN)
    return _finish(
        seats,
        {
            "Dataset": "2026_07",
            "Scenario_ID": m.group("id").lower(),
            "Vehicle": "prius",
            "Behaviour": "dynamic" if "mozgas" in scen.lower() else "static",
            "Outside": "out-none",
            "Window": "closed",
            "Engine": int(m.group("eng")[1]),
            "AC": int(m.group("ac")[2]),
            "Door": door,
            "BPM": int(scen) if scen.isdigit() else "",
            "Scenario_Note": scen or "Standard",
            # be-/kiszállás közben az ablakcímke bizonytalan (nincs eseményidő)
            "Label_Uncertain": int((door == 10 and n_human > 0) or bool(issues)),
            "Label_Issues": "; ".join(issues),
        },
    )


def parse_new(name):
    """Szeptemberi mappanév, például: 2-1-1-3_prius_E_E_H_E_E_static_out-none_close_16."""
    m = NEW_RE.match(name.strip())
    if not m:
        return None
    g = m.groupdict()
    seats = {s: NEW_CODES[g[s].upper()] for s in SEATS}
    return _finish(
        seats,
        {
            "Dataset": "2026_09",
            "Scenario_ID": g["sid"].replace("-", "_"),
            "Vehicle": g["veh"].lower(),
            "Behaviour": g["beh"].lower(),
            "Outside": g["out"].lower(),
            "Window": "closed" if g["win"].lower().startswith("clos") else g["win"].lower(),
            "Engine": 0,
            "AC": 0,
            "Door": 0,
            "BPM": int(g["bpm"]) if g["bpm"] else "",
            "Scenario_Note": "",
            "Label_Uncertain": 0,
            "Label_Issues": "",
        },
    )


def parse_recording_name(name):
    lab = parse_new(name) or parse_old(name)
    return apply_corrections(lab, name) if lab else None


def _clean_cell(v):
    return "" if pd.isna(v) else str(v).strip()


def load_measurement_plan(path):
    """A szeptemberi mérési terv beolvasása."""
    if not path:
        return {}
    df = pd.read_excel(path, sheet_name="Measurements")
    required = {"Scenario_ID", "Scenario_Description", "Filename"}
    if not required.issubset(df.columns):
        raise ValueError(f"A mérési tervből hiányzik: {sorted(required - set(df.columns))}")
    out = {}
    for _, row in df.iterrows():
        sid = _clean_cell(row["Scenario_ID"]).replace("-", "_")
        if sid:
            out[sid] = {
                "Plan_Description": _clean_cell(row["Scenario_Description"]),
                "Plan_Filename": _clean_cell(row["Filename"]),
            }
    return out


OLD_LOG_NAMES = {
    "C01": ["c01_0_E0_AC0_0"],
    "C02": ["c02_0_E1_AC1_0"],
    "C03": ["c03_0_E0_AC0_10"],
    "C04": ["c04_C-RL_E0_AC0_0"],
    "C05": [
        "c05_D-D_E0_AC0_0",
        "c05_D-FP_E0_AC0_0",
        "c05_D-RL_E0_AC0_0",
        "c05_D-RC_E0_AC0_0",
        "c05_D-RR_E0_AC0_0",
    ],
    "C06": [
        "c06_P-D_E0_AC0_0",
        "c06_P-FP_E0_AC0_0",
        "c06_P-RL_E0_AC0_0",
        "c06_P-RC_E0_AC0_0",
        "c06_P-RR_E0_AC0_0",
    ],
    "C07": ["c07_P-RR_E0_AC0_0_12", "c07_P-RR_E0_AC0_0_18", "c07_P-RR_E0_AC0_0_24", "c07_P-RR_E0_AC0_0_30"],
    "C08": ["c08_P-RR_E0_AC0_0"],
    "C09": ["c09_P-RR_E0_AC0_0"],
    "C10": [
        "c10_P-RR_E0_AC0_0_elorehajolva",
        "c10_P-RR_E0_AC0_0_jobbradolve",
        "c10_P-RR_E0_AC0_0_balradolve",
        "c10_P-RR_E0_AC0_0_hatradolve_oldalasan",
    ],
    "C11": ["c11_P-RR_E0_AC0_0"],
    "C12": ["c12_P-RR_E0_AC0_0"],
    "C13": ["c13_P-RR_AND_RL_E0_AC0_0", "c13_P-RR_AND_RL_E0_AC0_0_mozgasban_RL"],
    "C14": ["c14_PD-RL_AND_FP_E0_AC0_0", "c14_PD-RR_AND_FP_E0_AC0_0", "c14_PD-RC_AND_RL_E0_AC0_0"],
    "C15": ["c15_P-D_E0_AC0_10", "c15_P-RR_E0_AC0_10"],
}


def load_old_log(path):
    """A júliusi mérési napló sorainak hozzárendelése a felvételekhez."""
    if not path:
        return {}
    df = pd.read_excel(path, sheet_name=0, header=1)
    df["Time"] = df["Time"].ffill()
    counters, out = {}, {}
    for _, row in df.iterrows():
        sid = _clean_cell(row.get("ID")).upper()
        if not sid:
            continue
        i = counters.get(sid, 0)
        counters[sid] = i + 1
        names = OLD_LOG_NAMES.get(sid, [])
        if i >= len(names):
            warnings.warn(f"Nincs név-hozzárendelés a naplósorhoz: {sid}[{i}]")
            continue
        when = row.get("Time")
        out[names[i].lower()] = {
            "Log_Date": when.strftime("%Y-%m-%d") if hasattr(when, "strftime") else _clean_cell(when),
            "Humidity": "" if pd.isna(row.get("Humidity")) else float(row["Humidity"]),
            "Temperature": "" if pd.isna(row.get("Temperature")) else float(row["Temperature"]),
            "Log_Comment": _clean_cell(row.get("Comment")),
        }
    return out


def enrich_label(name, lab, plan, old_log):
    lab.update(old_log.get(name.lower(), {}))
    p = plan.get(lab.get("Scenario_ID"), {}) if lab["Dataset"] == "2026_09" else {}
    lab.update(p)
    if p:
        lab["Filename_Matches_Plan"] = int(name.lower() == p["Plan_Filename"].lower())
        if not lab["Filename_Matches_Plan"]:
            issue = f"aktuális fájlnév eltér a tervben szereplőtől: {p['Plan_Filename']}"
            lab["Label_Issues"] = "; ".join(x for x in [lab.get("Label_Issues", ""), issue] if x)
            # Csak dokumentált kézi javítás mellett maradhat tanítható.
            if not lab.get("Label_Corrected"):
                lab["Label_Uncertain"] = 1
        lab["Label_Source"] = "measurement_description"
    else:
        lab["Filename_Matches_Plan"] = ""
        lab.setdefault("Plan_Description", "")
        lab.setdefault("Plan_Filename", "")
        if plan and lab["Dataset"] == "2026_09":
            issue = "Scenario_ID nem található a megadott mérési tervben"
            lab["Label_Issues"] = "; ".join(x for x in [lab.get("Label_Issues", ""), issue] if x)
            lab["Label_Uncertain"] = 1
    special = lab["Scenario_ID"].upper()
    if special == "C08":
        lab["Sequence_Type"] = "BREATH_HOLD"
    elif special == "C15":
        lab["Sequence_Type"] = "INGRESS_EGRESS"
    elif special.startswith("5_1_"):
        lab["Sequence_Type"] = "SPECIAL_LIVENESS"
    else:
        lab["Sequence_Type"] = "STANDARD"
    lab["Train_Static"] = int(
        lab["Behaviour"] == "static"
        and lab["Sequence_Type"] == "STANDARD"
        and not lab.get("Label_Uncertain", 0)
    )
    lab["Train_Liveness_Baseline"] = int(lab["Train_Static"] and lab["N_Human"] == 1)
    return lab


# --- Időbélyeg és fájlkeresés
TS_PATTERNS = ("timestamp", "time_stamp", "starttime", "start_time")


def read_timestamp(folder):
    for root, _, files in os.walk(folder):
        for fn in sorted(files):
            b = re.sub(r"[\s_\-()\[\]0-9]+$", "", os.path.splitext(fn)[0].lower())
            if b not in TS_PATTERNS:
                continue
            try:
                with open(os.path.join(root, fn), errors="ignore") as f:
                    txt = f.read()
            except OSError:
                continue
            for tok in re.findall(r"\d{9,10}(?:\.\d+)?", txt):
                if 1e9 < float(tok) < 4e9:
                    return float(tok)
    return None


def find_data_file(folder):
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower() in ("data.txt", "adc_data.txt", "adcdata.txt"):
                return os.path.join(root, f)
    return None


def find_radar_config(folder, explicit_path=None):
    """A mérésmappában lévő .cfg, ennek hiányában a megadott fájl."""
    candidates = []
    for root, _, files in os.walk(folder):
        candidates.extend(os.path.join(root, f) for f in files if f.lower().endswith(".cfg"))
    if candidates:
        return sorted(candidates)[0]
    return explicit_path if explicit_path and os.path.isfile(explicit_path) else None


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def quick_source_hash(path, chunk_size=1024 * 1024):
    """Hash a fájlméretből és a fájl elejéből, végéből."""
    size = os.path.getsize(path)
    digest = hashlib.sha256(str(size).encode())
    with open(path, "rb") as handle:
        digest.update(handle.read(chunk_size))
        if size > chunk_size:
            handle.seek(max(0, size - chunk_size))
            digest.update(handle.read(chunk_size))
    return digest.hexdigest()


def processing_fingerprint(data_path, config_path, parameters):
    stat = os.stat(data_path)
    payload = {
        "extractor_version": EXTRACTOR_VERSION,
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "source_quick_sha256": quick_source_hash(data_path),
        "radar_config_sha256": sha256_file(config_path) if config_path else "MISSING",
        "hardware": {
            "adc_samples": ADC_SAMPLES,
            "num_rx": NUM_RX,
            "num_tx": NUM_TX,
            "chirps_per_frame": CHIRPS_PER_FRAME,
            "tx_sign": TX_SIGN.tolist(),
            "tx_pos": TX_POS,
            "rx_pos": RX_POS,
        },
        "processing": parameters,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest(), payload


def pipeline_signature(parameters):
    payload = {
        "extractor_version": EXTRACTOR_VERSION,
        "hardware": {
            "adc_samples": ADC_SAMPLES,
            "num_rx": NUM_RX,
            "num_tx": NUM_TX,
            "chirps_per_frame": CHIRPS_PER_FRAME,
            "tx_sign": TX_SIGN.tolist(),
            "tx_pos": TX_POS,
            "rx_pos": RX_POS,
        },
        "processing": parameters,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def ensure_output_compatible(out_dir, signature):
    meta_path = os.path.join(out_dir, "meta.json")
    if not os.path.isfile(meta_path):
        return
    try:
        with open(meta_path, encoding="utf-8") as handle:
            old = json.load(handle)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"nem olvasható a meglévő meta.json: {error}") from error
    if old.get("pipeline_signature") != signature:
        raise ValueError(
            "A kimeneti mappa más extractorverzióból vagy paraméterezésből származik. "
            "Használj új --out mappát; régi és új feature-ök nem keverhetők."
        )


# --- Jelfeldolgozás
GRID_ROWS = np.array([t[0] + r[0] for t in TX_POS for r in RX_POS])
GRID_COLS = np.array([t[1] + r[1] for t in TX_POS for r in RX_POS])


def read_raw(path):
    """Szöveges ADC-fájl beolvasása; hibás vagy csonka adatnál hibát dob."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        raw = np.fromfile(path, dtype=np.float32, sep=" ")
    if raw.size == 0:
        raise ValueError("üres ADC-fájl")
    if not np.isfinite(raw).all():
        raise ValueError("NaN/Inf található az ADC-fájlban")
    residual = raw.size % SAMPLES_PER_FRAME
    if residual:
        raise ValueError(f"csonka frame: {raw.size} minta, maradék={residual}")
    return raw


def read_raw_cached(path, cache_dir=None, cache_key=None):
    """A szöveges fájl beolvasása int16 NPY gyorsítótárral."""
    if not cache_dir:
        return read_raw(path)
    os.makedirs(cache_dir, exist_ok=True)
    key = safe_name(cache_key or os.path.basename(os.path.dirname(path)))
    npy_path = os.path.join(cache_dir, key + ".npy")
    meta_path = os.path.join(cache_dir, key + ".json")
    stat = os.stat(path)
    expected = {
        "source_path": os.path.abspath(path),
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "source_quick_sha256": quick_source_hash(path),
    }
    try:
        with open(meta_path, encoding="utf-8") as handle:
            cached_meta = json.load(handle)
        if cached_meta == expected and os.path.isfile(npy_path):
            cached = np.load(npy_path, mmap_mode="r")
            if cached.dtype == np.int16 and cached.size % SAMPLES_PER_FRAME == 0:
                return cached
    except (OSError, ValueError, json.JSONDecodeError):
        pass

    raw = read_raw(path)
    rounded = np.rint(raw)
    if not np.array_equal(raw, rounded):
        raise ValueError("az ADC dump nem egész értékeket tartalmaz; int16 cache nem készíthető")
    if rounded.min() < -32768 or rounded.max() > 32767:
        raise ValueError("az ADC dump kívül esik az int16 tartományon")
    values = rounded.astype(np.int16)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".npy", dir=cache_dir)
    os.close(fd)
    try:
        np.save(tmp, values)
        os.replace(tmp, npy_path)
        atomic_json(expected, meta_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return np.load(npy_path, mmap_mode="r")


def range_process_recording(raw, n_frames):
    """Range FFT és Doppler FFT a teljes felvételre.

    rv: chirpekre átlagolt komplex jel, ebből készülnek a térbeli és a légzési jellemzők.
    range_doppler: a frame-en belüli 16 ismétlés Doppler-spektruma.
    """
    n_range = RANGE_MAX_BIN - RANGE_MIN_BIN
    rv = np.zeros((n_frames, n_range, NUM_TX * NUM_RX), dtype=np.complex64)
    range_doppler = np.zeros((n_frames, n_range, CHIRPS_PER_FRAME), dtype=np.float16)
    frame_rms = np.zeros(n_frames, dtype=np.float32)
    win = np.hanning(ADC_SAMPLES).astype(np.float32)
    for f0 in range(0, n_frames, 50):
        f1 = min(n_frames, f0 + 50)
        x = raw[f0 * SAMPLES_PER_FRAME : f1 * SAMPLES_PER_FRAME]
        x = x.reshape(f1 - f0, CHIRPS_PER_FRAME, NUM_TX, NUM_RX, ADC_SAMPLES)
        frame_rms[f0:f1] = np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=(1, 2, 3, 4)))
        x = (x - x.mean(axis=-1, keepdims=True)) * win
        X = np.fft.rfft(x, axis=-1)[..., RANGE_MIN_BIN:RANGE_MAX_BIN]
        X = X * TX_SIGN[None, None, :, None, None]

        # Doppler FFT a 16 TDM-MIMO loop mentén, nem-koherens antennaösszegzés.
        XD = np.fft.fftshift(np.fft.fft(X, axis=1), axes=1)
        power = np.sum(np.abs(XD) ** 2, axis=(2, 3))  # (f, doppler, range)
        range_doppler[f0:f1] = to_db(power.transpose(0, 2, 1)).astype(np.float16)

        zero_doppler = X.mean(axis=1)  # (f, TX, RX, range)
        rv[f0:f1] = zero_doppler.reshape(f1 - f0, NUM_TX * NUM_RX, n_range).transpose(0, 2, 1)
    return rv, range_doppler, frame_rms


def _candidate_cube(raw, frames, layout):
    values = np.asarray(raw[: frames * SAMPLES_PER_FRAME])
    if layout == "loop_tx_rx_sample":
        return values.reshape(frames, CHIRPS_PER_FRAME, NUM_TX, NUM_RX, ADC_SAMPLES)
    if layout == "sample_rx_tx_loop_c_order":
        return values.reshape(frames, ADC_SAMPLES, NUM_RX, NUM_TX, CHIRPS_PER_FRAME).transpose(0, 4, 3, 2, 1)
    if layout == "loop_rx_tx_sample":
        return values.reshape(frames, CHIRPS_PER_FRAME, NUM_RX, NUM_TX, ADC_SAMPLES).transpose(0, 1, 3, 2, 4)
    raise ValueError(layout)


def probe_data_file(path, max_frames=20):
    """Az ADC-adat lehetséges elrendezéseinek összehasonlítása."""
    raw = read_raw(path)
    frames = min(len(raw) // SAMPLES_PER_FRAME, max_frames)
    win = np.hanning(ADC_SAMPLES).astype(np.float32)
    layouts = {}
    for layout in ("loop_tx_rx_sample", "sample_rx_tx_loop_c_order", "loop_rx_tx_sample"):
        cube = _candidate_cube(raw, frames, layout).astype(np.float32)
        cube = (cube - cube.mean(axis=-1, keepdims=True)) * win
        spectrum = np.fft.rfft(cube, axis=-1)
        energy = np.mean(np.abs(spectrum) ** 2, axis=(0, 1, 2, 3))
        concentration = float(np.max(energy) / (np.sum(energy) + 1e-12))
        a, b = (
            spectrum[:, :-1].reshape(-1, spectrum.shape[-1]),
            spectrum[:, 1:].reshape(-1, spectrum.shape[-1]),
        )
        numerator = np.abs(np.sum(a * np.conj(b), axis=1))
        denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
        layouts[layout] = {
            "range_peak_bin": int(np.argmax(energy)),
            "range_peak_concentration": concentration,
            "median_adjacent_loop_coherence": float(np.median(numerator / denominator)),
        }
    return {
        "path": os.path.abspath(path),
        "samples": int(len(raw)),
        "frames": int(len(raw) // SAMPLES_PER_FRAME),
        "residual": int(len(raw) % SAMPLES_PER_FRAME),
        "minimum": float(np.min(raw)),
        "maximum": float(np.max(raw)),
        "int16_saturation_fraction": float(np.mean((raw <= -32768) | (raw >= 32767))),
        "tested_frames": frames,
        "layout_diagnostics": layouts,
        "note": "A legjobb layoutot több, eltérő jelenet közös eredménye és a CFG alapján kell kiválasztani.",
    }


def find_bad_frames(rv, frame_rms):
    """Hibás frame-ek keresése a jelenergia és a szomszédos frame-ek hasonlósága alapján."""
    F = rv.shape[0]
    flat = rv.reshape(F, -1)
    nrm = np.linalg.norm(flat, axis=1) + 1e-12
    loge = 20 * np.log10(nrm)
    med = np.median(loge)
    mad = 1.4826 * np.median(np.abs(loge - med)) + 1e-6
    bad = np.abs(loge - med) / mad > 8.0
    rms_med = np.median(frame_rms) + 1e-12
    bad |= (~np.isfinite(frame_rms)) | (frame_rms < 0.2 * rms_med)
    idx = np.arange(1, F - 1)

    def corr(a, b):
        return np.abs(np.sum(flat[a] * np.conj(flat[b]), axis=1)) / (nrm[a] * nrm[b])

    bad[idx] |= (corr(idx, idx - 1) < 0.8) & (corr(idx, idx + 1) < 0.8) & (corr(idx - 1, idx + 1) > 0.9)
    return bad


def beamform(rv_w):
    """(T, R, 16) -> (T, R, EL, AZ): 2D FFT a 4x4-es virtuális rácson."""
    grid = np.zeros(rv_w.shape[:-1] + (4, 4), dtype=np.complex64)
    grid[..., GRID_ROWS, GRID_COLS] = rv_w
    Y = np.fft.fftshift(np.fft.fft2(grid, s=(N_EL, N_AZ), axes=(-2, -1)), axes=(-2, -1))
    if FLIP_EL:
        Y = Y[..., ::-1, :]
    if FLIP_AZ:
        Y = Y[..., :, ::-1]
    return Y.astype(np.complex64)


def to_db(x):
    return (10 * np.log10(np.maximum(x, 1e-12))).astype(np.float32)


def respiration_maps(X, frame_period_s):
    T = X.shape[0]
    nfft = 256
    lo = RESP_BAND_BPM[0] / 60 * frame_period_s
    hi = RESP_BAND_BPM[1] / 60 * frame_period_s
    D = (X - X.mean(axis=0, keepdims=True)) * np.hanning(T).astype(np.float32)[:, None, None, None]
    # A jel komplex, ezért teljes FFT kell; a pozitív frekvenciákat használjuk.
    S = np.abs(np.fft.fft(D, n=nfft, axis=0)) ** 2
    fa = np.fft.fftfreq(nfft)
    resp_power = to_db(S[(fa >= lo) & (fa <= hi)].sum(axis=0) / nfft)
    dphi = np.angle(X[1:] * np.conj(X[:-1]))
    dphi = (dphi - dphi.mean(axis=0)) * np.hanning(T - 1).astype(np.float32)[:, None, None, None]
    Sp = np.abs(np.fft.rfft(dphi, n=nfft, axis=0)) ** 2
    f = np.fft.rfftfreq(nfft)
    ratio = Sp[(f >= lo) & (f <= hi)].sum(axis=0) / (Sp[f >= 0.005].sum(axis=0) + 1e-12)
    return resp_power, ratio.astype(np.float32)


def short_glitch_mask(bad, max_run=2):
    """A legfeljebb max_run hosszú hibaszakaszok kijelölése a teljes felvételen."""
    bad = np.asarray(bad, dtype=np.bool_)
    edges = np.diff(np.r_[False, bad, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    repair = np.zeros_like(bad)
    for start, end in zip(starts, ends):
        if end - start <= max_run:
            repair[start:end] = True
    return repair


def interpolate_bad_frames(rv_w, repair_w):
    """A rövid hibák pótlása a szomszédos frame-ek közötti interpolációval."""
    valid = np.flatnonzero(~repair_w)
    if not len(valid):
        return np.zeros_like(rv_w)
    if len(valid) == len(rv_w):
        return rv_w
    target = np.flatnonzero(repair_w)
    right_pos = np.searchsorted(valid, target)
    left = valid[np.clip(right_pos - 1, 0, len(valid) - 1)]
    right = valid[np.clip(right_pos, 0, len(valid) - 1)]
    weight = ((target - left) / np.maximum(right - left, 1)).astype(np.float32)
    result = rv_w.copy()
    result[target] = result[left] * (1 - weight[:, None, None]) + result[right] * weight[:, None, None]
    return result


def window_features(rv_w, range_doppler_w, frame_period_s, bad_w=None, repair_w=None):
    """Egy ablak jellemzőinek kiszámítása."""
    T = rv_w.shape[0]
    if bad_w is None:
        bad_w = np.zeros(T, dtype=np.bool_)
    bad_w = np.asarray(bad_w, dtype=np.bool_)
    if bad_w.shape != (T,):
        raise ValueError(f"Hibás bad-frame maszk: {bad_w.shape}, várt: {(T,)}")
    if repair_w is None:
        repair_w = short_glitch_mask(bad_w)
    repair_w = np.asarray(repair_w, dtype=np.bool_)
    if repair_w.shape != (T,) or np.any(repair_w & ~bad_w):
        raise ValueError("Hibás rövid-glitch javítási maszk")
    X = beamform(interpolate_bad_frames(rv_w, repair_w))
    p_static = np.abs(X) ** 2
    p_dyn = np.abs(X - X.mean(axis=0, keepdims=True)) ** 2
    resp_power, resp_ratio = respiration_maps(X, frame_period_s)
    f16 = np.float16
    return {
        "spatial": to_db(p_dyn.sum(axis=2)).astype(f16),  # (T, R, AZ)
        "spatial_el": to_db(p_dyn.sum(axis=3)).astype(f16),  # (T, R, EL)
        "spatial_static": to_db(p_static.sum(axis=2)).astype(f16),  # (T, R, AZ)
        # Időátlag lineáris teljesítményben, utána dB. Az eleváció és az azimut is megmarad.
        "spatial_static_3d": to_db(p_static.mean(axis=0)).astype(f16),  # (R, EL, AZ)
        "liveness": to_db(p_dyn.sum(axis=(2, 3))).astype(f16),  # (T, R)
        "range_doppler": interpolate_bad_frames(range_doppler_w, repair_w).astype(f16),  # (T,R,D)
        "resp_power": resp_power.astype(f16),  # (R, EL, AZ)
        "resp_ratio": resp_ratio.astype(f16),  # (R, EL, AZ)
        "frame_mask": ~repair_w,
        "anomaly_mask": bad_w,
        "repaired_mask": repair_w,
    }


# --- Felvételek feldolgozása
def safe_name(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def atomic_json(obj, path):
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_npz(path, **arrays):
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load_sidecar(path, lab, expected_fingerprint=None):
    try:
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        if expected_fingerprint is not None and obj.get("processing_fingerprint") != expected_fingerprint:
            return None
        if any(
            not os.path.isfile(os.path.join(os.path.dirname(path), r["Filename"]))
            for r in obj.get("windows", [])
        ):
            return None
        rows = [{**r, **lab} for r in obj.get("windows", [])]
        rec = {**obj.get("recording", {}), **lab}
        return rows, rec
    except (OSError, ValueError, KeyError, TypeError):
        return None


def process_recording(
    folder,
    name,
    lab,
    frame_period_s,
    out_dir,
    overwrite,
    window_frames,
    step_frames,
    max_bad_frames,
    save_cube,
    cache_dir=None,
):
    data_path = find_data_file(folder)
    rid = f"{lab['Dataset']}::{name}"
    key = safe_name(f"{lab['Dataset']}__{name}")
    sidecar = os.path.join(out_dir, f"{key}_recording.json")
    if data_path is None:
        return [], {"Recording_ID": rid, "Recording": name, "Status": "NO_DATA", **lab}
    parameters = {
        "frame_period_s": frame_period_s,
        "window_frames": window_frames,
        "step_frames": step_frames,
        "max_bad_frames": max_bad_frames,
        "skip_first_frames": SKIP_FIRST_FRAMES,
        "range_bins": [RANGE_MIN_BIN, RANGE_MAX_BIN],
        "n_az": N_AZ,
        "n_el": N_EL,
    }
    config_path = lab.get("Radar_Config_Path") or None
    fingerprint, fingerprint_payload = processing_fingerprint(data_path, config_path, parameters)
    if os.path.exists(sidecar) and not overwrite:
        old = load_sidecar(sidecar, lab, fingerprint)
        if old is not None:
            print(f"[=] {name}: kész, sidecarból visszatöltve")
            return old
        print(f"[~] {name}: a feldolgozási fingerprint változott, újrafeldolgozás")

    raw = read_raw_cached(data_path, cache_dir, key)
    total = len(raw) // SAMPLES_PER_FRAME
    if total <= SKIP_FIRST_FRAMES or total - SKIP_FIRST_FRAMES < window_frames:
        return [], {"Recording_ID": rid, "Recording": name, "N_Frames": total, "Status": "TOO_SHORT", **lab}

    rv, range_doppler, frame_rms = range_process_recording(raw, total)
    del raw
    bad = find_bad_frames(rv, frame_rms)
    repair = short_glitch_mask(bad)
    bad_idx = np.where(bad)[0]
    candidates = list(range(SKIP_FIRST_FRAMES, total - window_frames + 1, step_frames))
    starts = (
        candidates
        if max_bad_frames is None
        else [s for s in candidates if int(bad[s : s + window_frames].sum()) <= max_bad_frames]
    )
    rows = []
    for wi, s in enumerate(starts):
        feats = window_features(
            rv[s : s + window_frames],
            range_doppler[s : s + window_frames],
            frame_period_s,
            bad_w=bad[s : s + window_frames],
            repair_w=repair[s : s + window_frames],
        )
        fname = f"{key}_win_{wi:03d}.npz"
        atomic_npz(os.path.join(out_dir, fname), **feats)
        rows.append(
            {
                "Filename": fname,
                "Recording_ID": rid,
                "Recording": name,
                "Win_Idx": wi,
                "Start_Frame": s,
                "Frames": window_frames,
                "T_Start_s": round(s * frame_period_s, 2),
                "N_Bad_Frames": int(bad[s : s + window_frames].sum()),
                "N_Repaired_Frames": int(repair[s : s + window_frames].sum()),
                "N_Long_Anomaly_Frames": int(
                    (bad[s : s + window_frames] & ~repair[s : s + window_frames]).sum()
                ),
                "Processing_Fingerprint": fingerprint,
                "Extractor_Version": EXTRACTOR_VERSION,
                **lab,
            }
        )
    if save_cube:
        os.makedirs(os.path.join(out_dir, "_recordings"), exist_ok=True)
        atomic_npz(
            os.path.join(out_dir, "_recordings", f"{key}.npz"),
            rv=rv,
            range_doppler=range_doppler,
            bad=bad,
            frame_rms=frame_rms,
        )
    rec = {
        "Recording_ID": rid,
        "Recording": name,
        "N_Frames": total,
        "Residual": 0,
        "Bad_Frames": " ".join(map(str, bad_idx)),
        "N_Bad_Frames": len(bad_idx),
        "N_Candidate_Windows": len(candidates),
        "N_Windows": len(starts),
        "N_Skipped_Bad_Windows": len(candidates) - len(starts),
        "Status": "OK",
        "Processing_Fingerprint": fingerprint,
        "Extractor_Version": EXTRACTOR_VERSION,
        **lab,
    }
    atomic_json(
        {
            "source_data_path": os.path.abspath(data_path),
            "source_data_size": os.path.getsize(data_path),
            "processing_fingerprint": fingerprint,
            "fingerprint_payload": fingerprint_payload,
            "windows": rows,
            "recording": rec,
        },
        sidecar,
    )
    print(
        f"  {name[:52]:54s} {total:5d} frame  {len(starts):3d} ablak  "
        f"{lab['Scene_Class']:7s} ember={lab['N_Human']}"
        f"{'  hibás frame: ' + str(len(bad_idx)) if len(bad_idx) else ''}"
        f"{'  kihagyott ablak: ' + str(len(candidates) - len(starts)) if len(candidates) != len(starts) else ''}"
    )
    return rows, rec


def collect(raw_dirs, plan=None, old_log=None, radar_config=None, require_config=False):
    """A mérésmappák összegyűjtése."""
    found, seen = [], {}
    plan, old_log = plan or {}, old_log or {}
    for rd in raw_dirs:
        if not os.path.isdir(rd):
            print(f"[!] nincs ilyen mappa: {rd}")
            continue
        for p, dirs, files in os.walk(rd):
            d = os.path.basename(p)
            if d.startswith("_"):
                dirs[:] = []
                continue
            if not any(f.lower() in ("data.txt", "adc_data.txt", "adcdata.txt") for f in files):
                continue
            lab = parse_recording_name(d)
            if lab is None:
                print(f"[!] {d}: a név egyik konvenciónak sem felel meg, kihagyva")
                continue
            lab = enrich_label(d, lab, plan, old_log)
            ts = read_timestamp(p)
            lab["Timestamp"] = ts or ""
            lab["Timestamp_Status"] = "OK" if ts else "MISSING"
            lab["Session"] = dt.datetime.fromtimestamp(ts, TZ).strftime("%Y-%m-%d") if ts else lab["Dataset"]
            lab["Local_Time"] = dt.datetime.fromtimestamp(ts, TZ).strftime("%H:%M:%S") if ts else ""
            cfg = find_radar_config(p, radar_config)
            if require_config and cfg is None:
                raise ValueError(f"{d}: hiányzik a radar CFG (--require-config aktív)")
            lab["Radar_Config_Path"] = os.path.abspath(cfg) if cfg else ""
            lab["Radar_Config_SHA256"] = sha256_file(cfg) if cfg else ""
            lab["Radar_Config_Status"] = "OK" if cfg else "MISSING"
            rid = f"{lab['Dataset']}::{d}"
            if rid in seen and os.path.realpath(seen[rid]) != os.path.realpath(p):
                raise ValueError(f"duplikált mérésazonosító két helyen: {rid}\n  {seen[rid]}\n  {p}")
            seen[rid] = p
            found.append((p, d, lab))
    return sorted(found, key=lambda x: (x[2]["Dataset"], x[1].lower()))


def atomic_csv(rows, path):
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", dir=os.path.dirname(path))
    os.close(fd)
    try:
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def merge_manifest(path, new_rows, replaced_ids, key):
    old = pd.read_csv(path).to_dict("records") if os.path.isfile(path) else []
    keep = [r for r in old if str(r.get("Recording_ID", "")) not in replaced_ids]
    merged = keep + new_rows
    dedup = {}
    for row in merged:
        dedup[str(row.get(key, ""))] = row
    return list(dedup.values())


def write_outputs(
    out_dir,
    rows,
    recs,
    frame_period,
    frame_period_source,
    window_frames,
    step_frames,
    max_bad_frames,
    signature,
):
    atomic_csv(rows, os.path.join(out_dir, "labels_windows.csv"))
    atomic_csv(recs, os.path.join(out_dir, "recordings.csv"))
    meta = {
        "extractor_version": EXTRACTOR_VERSION,
        "pipeline_signature": signature,
        "seats": SEATS,
        "occupant_types": [EMPTY, HUMAN, DUMMY, OBJECT, CHILD_SEAT],
        "frame_period_s": frame_period,
        "frame_period_source": frame_period_source,
        "frames_per_window": window_frames,
        "step": step_frames,
        "max_bad_frames_per_window": max_bad_frames,
        "bad_frame_handling": (
            "keep_all_windows_interpolate_only_runs_at_most_2"
            if max_bad_frames is None
            else "discard_above_threshold_interpolate_only_runs_at_most_2"
        ),
        "frame_mask_meaning": "True: original signal; False: interpolated short glitch",
        "anomaly_mask_meaning": "True: detector flagged; long runs remain original signal",
        "range_bins": [RANGE_MIN_BIN, RANGE_MAX_BIN],
        "spatial_static_3d_shape": [RANGE_MAX_BIN - RANGE_MIN_BIN, N_EL, N_AZ],
        "spatial_static_3d_definition": "10log10(mean_over_frames(abs(beamform(rv))**2)); no physical angle calibration",
        "range_doppler_shape": ["frames", RANGE_MAX_BIN - RANGE_MIN_BIN, CHIRPS_PER_FRAME],
        "doppler_shifted": True,
        "n_az": N_AZ,
        "n_el": N_EL,
        "tx_pos": TX_POS,
        "rx_pos": RX_POS,
        "tx_sign": TX_SIGN.tolist(),
        "flip_az": FLIP_AZ,
        "flip_el": FLIP_EL,
        "hardware_calibration_status": "assumed_unverified",
        "label_policy": "measurement description is authoritative; filename retained for audit",
        "note": "Antenna geometry, TX_SIGN, range bins and frame period must be verified from CFG.",
    }
    atomic_json(meta, os.path.join(out_dir, "meta.json"))


def summarize(rows, recs):
    if not rows:
        return
    w = pd.DataFrame(rows)
    r = pd.DataFrame(recs)
    print("\n=== EGYESÍTETT ADATHALMAZ ===")
    print(f"{len(r)} mérés, {len(w)} ablak")
    print("\nkampányonként:")
    for ds, g in w.groupby("Dataset"):
        print(
            f"  {ds}: {g.Recording.nunique():3d} mérés, {len(g):4d} ablak, "
            f"{dict(g.Scene_Class.value_counts())}"
        )
    print("\nülésenkénti ÉLŐ lefedettség (mérés / ablak):")
    for s in SEATS:
        sub = w[w[f"Live_{s}"] == 1]
        by = {ds: g.Recording.nunique() for ds, g in sub.groupby("Dataset")}
        print(f"  {s:3s} összesen {sub.Recording.nunique():3d} mérés / {len(sub):4d} ablak   {by}")
    print("\nülésenkénti NEM ÉLŐ (dummy/tárgy/gyerekülés) mérés:")
    for s in SEATS:
        sub = w[w[f"Seat_{s}"].isin(NONLIVING)]
        print(f"  {s:3s} {sub.Recording.nunique():3d} mérés / {len(sub):4d} ablak")
    print("\nmérési naponként (élő / nem élő mérés):")
    for ses, g in r.groupby("Session"):
        c = g.Scene_Class.value_counts()
        living, non = c.get("Living", 0), c.get("Object", 0) + c.get("Empty", 0)
        flag = "   <<< csak egyféle címke" if living == 0 or non == 0 else ""
        print(f"  {ses}: {len(g):3d} mérés  élő={living:3d} nem élő={non:3d}{flag}")
    corr = w[w.Label_Corrected.fillna("") != ""]
    if len(corr):
        print("\ncímkejavítás a mérési terv leírása alapján:")
        for rec, g in corr.groupby("Recording"):
            print(f"  {rec}\n     {g.Label_Corrected.iloc[0]}")
    unc = w[w.Label_Uncertain == 1].Recording.nunique()
    if unc:
        print(f"\nbizonytalan címkéjű mérés: {unc} (a tanításnál kizárandó)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--raw", action="append", required=False, default=[], help="nyers mérésmappa (többször megadható)"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", help="csak az ezt a szöveget tartalmazó mérések")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--labels-only", action="store_true", help="csak a CSV-ket írja újra")
    ap.add_argument("--plan-2026-09", help="a 2026_09 mérési terv XLSX fájlja")
    ap.add_argument("--log-2026-07", help="a 2026_07 hőmérséklet/pára/komment XLSX fájlja")
    ap.add_argument("--radar-config", help="globális CFG fallback, ha a mérésmappában nincs .cfg")
    ap.add_argument("--require-config", action="store_true", help="CFG nélküli mérésnél álljon le")
    ap.add_argument(
        "--probe", action="store_true", help="csak ADC/layout diagnosztika, feature-extrakció nélkül"
    )
    ap.add_argument("--probe-max-recordings", type=int, default=8)
    ap.add_argument(
        "--cache-raw", action="store_true", help="ellenőrzött int16 NPY cache a lassú TXT helyett"
    )
    ap.add_argument("--frame-period-s", type=float, default=FRAME_PERIOD_S)
    ap.add_argument("--frame-period-source", choices=("assumed", "cfg", "timestamp"), default="assumed")
    ap.add_argument("--window-frames", type=int, default=FRAMES_PER_WINDOW)
    ap.add_argument("--step-frames", type=int, default=STEP_SIZE)
    ap.add_argument(
        "--max-bad-frames",
        type=int,
        default=None,
        help="opcionális elvetési határ; alapértelmezésben nincs elvetés, "
        "a rossz frame-ek maszkolva és interpolálva maradnak",
    )
    ap.add_argument("--save-recording-cube", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    plan = load_measurement_plan(a.plan_2026_09)
    old_log = load_old_log(a.log_2026_07)
    found = collect(a.raw, plan, old_log, a.radar_config, a.require_config)
    if a.only:
        found = [f for f in found if a.only in f[1]]
    if not found and not a.labels_only:
        raise SystemExit("Nincs feldolgozandó mérés.")
    print(f"[*] {len(found)} mérés {len(a.raw)} nyers könyvtárból\n")

    if a.probe:
        reports = []
        for folder, name, lab in found[: max(a.probe_max_recordings, 1)]:
            data_path = find_data_file(folder)
            report = probe_data_file(data_path)
            report.update(
                {
                    "recording": name,
                    "dataset": lab["Dataset"],
                    "radar_config_status": lab["Radar_Config_Status"],
                    "radar_config_sha256": lab["Radar_Config_SHA256"],
                }
            )
            reports.append(report)
            current = report["layout_diagnostics"]["loop_tx_rx_sample"]
            print(
                f"[probe] {name}: frames={report['frames']} residual={report['residual']} "
                f"coherence={current['median_adjacent_loop_coherence']:.3f} "
                f"peak_bin={current['range_peak_bin']} cfg={lab['Radar_Config_Status']}"
            )
        atomic_json(
            {
                "extractor_version": EXTRACTOR_VERSION,
                "reports": reports,
                "warning": "A probe diagnosztika; a CFG és több jelenet közös eredménye a mérvadó.",
            },
            os.path.join(a.out, "probe_report.json"),
        )
        print(f"[+] Probe riport: {os.path.join(a.out, 'probe_report.json')}")
        return

    if (
        a.frame_period_s <= 0
        or a.window_frames < 8
        or a.step_frames < 1
        or (a.max_bad_frames is not None and a.max_bad_frames < 0)
    ):
        raise SystemExit("Érvénytelen frame-/ablakparaméter.")
    fp = a.frame_period_s
    parameters = {
        "frame_period_s": fp,
        "window_frames": a.window_frames,
        "step_frames": a.step_frames,
        "max_bad_frames": a.max_bad_frames,
        "skip_first_frames": SKIP_FIRST_FRAMES,
        "range_bins": [RANGE_MIN_BIN, RANGE_MAX_BIN],
        "n_az": N_AZ,
        "n_el": N_EL,
    }
    signature = pipeline_signature(parameters)
    ensure_output_compatible(a.out, signature)
    print(f"[*] frame-periódus: {fp * 1000:.1f} ms ({a.frame_period_source})")
    print(
        f"[*] ablak: {a.window_frames} frame; lépés: {a.step_frames} frame; "
        f"hibásframe-szűrés: {'kikapcsolva' if a.max_bad_frames is None else a.max_bad_frames}"
    )
    if a.frame_period_source == "assumed":
        print("[!] A frame-idő és az antennageometria CFG hiányában még nem igazolt.\n")

    rows, recs = [], []
    if a.labels_only and not found:
        for fn in sorted(os.listdir(a.out)):
            if fn.endswith("_recording.json"):
                loaded = load_sidecar(os.path.join(a.out, fn), {})
                if loaded:
                    rr, rec = loaded
                    rows.extend(rr)
                    recs.append(rec)
        if not recs:
            raise SystemExit("--labels-only nyers mappák nélkül csak sidecarokból működik; nincs sidecar.")
    for p, name, lab in found:
        if a.labels_only:
            key = safe_name(f"{lab['Dataset']}__{name}")
            loaded = load_sidecar(os.path.join(a.out, f"{key}_recording.json"), lab)
            if loaded:
                rr, rec = loaded
                rows.extend(rr)
                recs.append(rec)
            continue
        try:
            rr, rec = process_recording(
                p,
                name,
                lab,
                fp,
                a.out,
                a.overwrite,
                a.window_frames,
                a.step_frames,
                a.max_bad_frames,
                a.save_recording_cube,
                os.path.join(a.out, "_raw_cache") if a.cache_raw else None,
            )
            rows.extend(rr)
            recs.append(rec)
        except Exception as e:
            print(f"  [!] {name}: {e}")
            traceback.print_exc()
            recs.append(
                {
                    "Recording_ID": f"{lab['Dataset']}::{name}",
                    "Recording": name,
                    "Status": f"ERROR: {e}",
                    **lab,
                }
            )

    replaced_ids = {f"{lab['Dataset']}::{name}" for _, name, lab in found}
    if not a.labels_only or found:
        rows = merge_manifest(os.path.join(a.out, "labels_windows.csv"), rows, replaced_ids, "Filename")
        recs = merge_manifest(os.path.join(a.out, "recordings.csv"), recs, replaced_ids, "Recording_ID")
    write_outputs(
        a.out,
        rows,
        recs,
        fp,
        a.frame_period_source,
        a.window_frames,
        a.step_frames,
        a.max_bad_frames,
        signature,
    )
    summarize(rows, recs)
    print(f"\n[+] Kimenet: {a.out}")


if __name__ == "__main__":
    main()
