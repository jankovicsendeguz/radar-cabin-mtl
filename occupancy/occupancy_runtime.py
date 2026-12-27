"""Adathalmaz-építés, inferencia és predikciós sorok az occupancy modellhez."""

import numpy as np
import occupancy_data as data
import torch
from torch.utils.data import TensorDataset


def build_dataset(rows, spatial, modalities, norm, mean, std):
    dynamic, static, live, resp, occupied = ([] for _ in range(5))
    for row in rows:
        name = row["Filename"]
        raw = np.clip((spatial[name] - mean[:, None, None]) / std[:, None, None], -8.0, 8.0).astype(
            np.float32
        )
        l, mask, r = modalities[name]
        nl = np.clip((l - norm["liveness_mean"]) / norm["liveness_std"], -8.0, 8.0).copy()
        nl[~mask] = 0
        nr = np.clip(
            (r - norm["resp_mean"][:, None, None, None]) / norm["resp_std"][:, None, None, None], -8.0, 8.0
        )
        dynamic.append(raw[2:])
        static.append(raw[:2])
        live.append(nl[None])
        resp.append(nr)
        occupied.append(row["target"])
    return TensorDataset(
        *(torch.from_numpy(np.stack(v).astype(np.float32)) for v in (dynamic, static, live, resp, occupied))
    )


def predict(model, loader, device, amp):
    model.eval()
    probs = []
    with torch.inference_mode():
        for batch in loader:
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(*(v.to(device) for v in batch[:4]))
            probs.append(logits.float().sigmoid().cpu().numpy())
    return np.concatenate(probs)


def recording_rows(ids, probs, records, fold):
    result = []
    for rid, p in zip(ids, probs):
        rec = records[rid]
        y = rec["target"]
        row = {
            "fold": fold,
            "Recording_ID": rid,
            "Dataset": rec.get("Dataset", ""),
            "Scenario_ID": rec.get("Scenario_ID", ""),
            "true_count": int(y.sum()),
            "pred_count": int((p >= 0.5).sum()),
            "occ_exact05": int(np.array_equal(p >= 0.5, y.astype(bool))),
        }
        for i, seat in enumerate(data.SEATS):
            row.update(
                {
                    f"Type_{seat}": rec["types"][i],
                    f"OccTrue_{seat}": int(y[i]),
                    f"OccProb_{seat}": float(p[i]),
                    f"OccPred05_{seat}": int(p[i] >= 0.5),
                }
            )
        result.append(row)
    return result


def bce(prob, y):
    p = np.clip(prob, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
