"""Central place for filesystem paths so every script agrees on the layout.

Override the data root with the CRACKSEG_DATA environment variable
(e.g. on Colab: /content/data, or a Drive folder).
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CRACKSEG_DATA", REPO / "data"))
RAW = DATA / "raw"
RESULTS = Path(os.environ.get("CRACKSEG_RESULTS", REPO / "results"))
CHECKPOINTS = Path(os.environ.get("CRACKSEG_CKPT", REPO / "checkpoints"))

# Normalised layout produced by download_data.py:
#   DATA/<dataset>/<split>/images/<id>.(jpg|png)
#   DATA/<dataset>/<split>/masks/<id>.png      (uint8, 0 = background, 255 = crack)
DATASETS = {
    "crack500": ["train", "val", "test"],
    "deepcrack": ["test"],
    "cfd": ["test"],
}
