"""A három modell tanítószkriptje a repón belül."""

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
PROJECTS = {
    "occupancy": (REPO / "occupancy", "train_adc_v11_occupancy_only.py"),
    "living": (REPO / "living", "train_cv.py"),
    "mtl": (REPO / "multitask", "train_cv.py"),
}
