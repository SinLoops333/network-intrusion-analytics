"""Project paths and modeling defaults for CICIDS2017 intrusion analytics."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
ASSETS = ROOT / "assets"
MODELS = ASSETS / "models"
METRICS = ASSETS / "metrics"

LABEL_COL = "Label"
BINARY_COL = "is_attack"

# CICIDS2017 quirks
KNOWN_INF_COLS = ("Flow Bytes/s", "Flow Packets/s")

# Modeling
RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.1  # of remaining train after test split
N_BOOTSTRAP = 200
SMOTE_RATIO = 0.5  # minority / majority after SMOTE (binary)
MAX_SHAP_SAMPLES = 2000
N_CLUSTERS = 5

# Keep only numeric features that usually survive cleaning
DROP_ALWAYS = {
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
    "Source Port",
    "Destination Port",
}

# Attack label normalization map (common CICIDS variants -> canonical)
LABEL_NORMALIZE = {
    "BENIGN": "BENIGN",
    "Benign": "BENIGN",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Web Attack – Brute Force": "WebAttack",
    "Web Attack – XSS": "WebAttack",
    "Web Attack – Sql Injection": "WebAttack",
    "Web Attack \x96 Brute Force": "WebAttack",
    "Web Attack \x96 XSS": "WebAttack",
    "Web Attack \x96 Sql Injection": "WebAttack",
    "Bot": "Bot",
    "Infiltration": "Infiltration",
    "Heartbleed": "Heartbleed",
}

CICIDS_EXPECTED_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]


def ensure_dirs() -> None:
    for p in (DATA_RAW, DATA_PROCESSED, FIGURES, MODELS, METRICS):
        p.mkdir(parents=True, exist_ok=True)
