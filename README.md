# Network Intrusion Analytics + AI/ML SOC Lab

End-to-end **cybersecurity data science** on [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) network flows: classical ML, neural nets, anomaly detection, SHAP explainability, drift monitoring, and a Plotly Dash SOC dashboard.

**Author:** Mohamed Y. Salem · [GitHub](https://github.com/SinLoops333) · [LinkedIn](https://www.linkedin.com/in/mohamed-salem12345/)

| Layer | What you get |
|---|---|
| Data | CICIDS2017 CSV ingest · Inf/NaN cleaning · stratified train/val/test · SMOTE |
| Classical ML | Logistic Regression, Decision Tree, Random Forest, **XGBoost** + bootstrap ROC-AUC CIs |
| Explainability | Global SHAP drivers for the best detector |
| Multiclass | Attack-family typing (DoS, DDoS, PortScan, BruteForce, Web Attack, …) |
| Neural + anomaly | MLP (128-64-32) + IsolationForest |
| Drift | PSI + Kolmogorov–Smirnov + Benign vs Attack feature-shift views |
| GenAI / RAG | TF-IDF playbook retrieval + MITRE-mapped incident narratives |
| Product | 8-tab interactive Dash SOC dashboard (Dockerized) |

---

## Results (CICIDS stratified sample, 200k flows)

Held-out **binary** detection (attack vs benign):

| Model | Test ROC-AUC | 95% CI | F1 |
|---|---:|---:|---:|
| **XGBoost (best)** | **0.9999** | **[0.9998, 1.0000]** | **0.997** |
| Random Forest | 0.9998 | [0.9997, 0.9999] | 0.993 |
| Decision Tree | 0.9987 | [0.9982, 0.9991] | 0.994 |
| Logistic Regression | 0.9753 | [0.9738, 0.9768] | 0.780 |
| MLP neural net | ~0.996 | — | — |
| IsolationForest (AUC) | ~0.75 | — | unsupervised baseline |

**Multiclass** attack typing: macro-F1 ≈ 0.59 (rare families remain hard).  
**Drift:** train/test PSI ≈ 0 and **0 drift flags** on a stratified split (expected stability).  
Artifacts: `assets/metrics/cicids_*.json` · figures under `reports/figures/` · dashboard screenshots under `reports/screenshots/`.

<p align="center">
  <img src="reports/screenshots/01_detection_ops.png" width="90%" alt="Detection Ops dashboard"/>
</p>

---

## Why this project (data + ML applicability)

This is not a single notebook classifier. It mirrors how a **security / reliability analytics** team would work:

1. **Problem framing** — binary intrusion detection + attack typing for SOC triage  
2. **Data quality** — handle Inf/NaN CICIDS fields, class imbalance, stratified evaluation  
3. **Model selection** — compare linear → tree → boosting → neural → unsupervised under the same split  
4. **Uncertainty** — bootstrap confidence intervals on ROC-AUC (not a single point estimate)  
5. **Explainability** — SHAP + what-if scoring for analyst trust  
6. **Operations** — threshold / alert-cost tradeoffs, live alert simulation, drift checks  
7. **Reporting** — RAG-style GenAI incident narratives mapped to MITRE techniques  

Relevant to automotive / enterprise cybersecurity analytics roles where labeled telemetry, model risk, and operator workflows matter.

---

## Reproducibility — exact steps

### 0) Prerequisites

- Python **3.11+** (tested on 3.12)
- ~4 GB RAM for sample mode; **16+ GB** recommended for CICIDS `--max-rows 200000`
- Optional: Docker + Docker Compose

### 1) Clone and install

```bash
git clone https://github.com/SinLoops333/network-intrusion-analytics.git
cd network-intrusion-analytics
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# or: make setup
```

### 2A) Fast offline demo (synthetic data — no download)

```bash
make sample          # or: python -m src.pipeline --mode sample --max-rows 50000
make dashboard-sample
# → http://127.0.0.1:8050
```

Sample train/test parquet files are committed under `data/processed/sample_*.parquet`. Prefer the full sample pipeline above so models, metrics, and dashboard artifacts stay in sync.

### 2B) Full CICIDS2017 pipeline (portfolio results)

1. Download **MachineLearningCSV** from [UNB CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) (or a Kaggle mirror).
2. Unzip the day CSVs into `data/raw/` (subfolders are fine — the loader uses recursive `*.csv` discovery). See `data/raw/README.md`.
3. Run:

```bash
make cicids          # python -m src.pipeline --mode cicids --max-rows 200000
export DASH_PREFIX=cicids
make dashboard       # → http://127.0.0.1:8050
```

Omit `--max-rows` for the full ~2.8M flows (needs substantial RAM/disk).

### 3) Tests

```bash
make test            # pytest -q
```

### 4) Docker

```bash
docker compose run --rm pipeline   # trains sample mode by default
docker compose up dashboard        # http://localhost:8050
```

Edit `docker-compose.yml` `command` to switch to `--mode cicids` after mounting raw CSVs.

---

## Pipeline stages (what each step does)

| Order | Module | Output |
|---|---|---|
| 1 | `src/data_load.py` | Load / synthesize flows → stratified splits → parquet |
| 2 | `src/eda.py` | Label balance, correlations, distribution plots |
| 3 | `src/features.py` | Feature bundle (impute / scale) + optional SMOTE |
| 4 | `src/train.py` | LogReg / Tree / RF / XGBoost + metrics JSON |
| 5 | `src/evaluate.py` | ROC / PR / confusion figures |
| 6 | `src/explain.py` | SHAP bar + summary plots |
| 7 | `src/cluster.py` | KMeans on attack traffic + PCA view |
| 8 | `src/multiclass.py` | Attack-family XGBoost + confusion |
| 9 | `src/anomaly.py` | IsolationForest novelty scores |
| 10 | `src/neural_net.py` | MLP detector |
| 11 | `src/drift.py` | PSI + KS drift report |
| 12 | `src/genai_soc.py` | TF-IDF RAG incident narratives |
| 13 | `dashboard/app.py` | Interactive SOC UI (8 tabs) |

One-shot entrypoint:

```bash
python -m src.pipeline --mode sample|cicids [--max-rows N] [--no-smote]
```

---

## Dashboard tabs

| # | Tab | Purpose |
|---|---|---|
| 1 | Detection Ops | Model leaderboard, SHAP drivers, attack-type mix |
| 2 | Threshold Lab | Precision/recall/F1 vs alert threshold + confusion |
| 3 | Live Alert Feed | Simulated streaming alerts above threshold |
| 4 | Attack Typing | Multiclass confusion + batch scoring |
| 5 | What-If Scorer | Percentile feature sliders → Δ attack probability |
| 6 | Neural + Anomaly | XGBoost vs MLP vs IsolationForest views |
| 7 | Drift Analytics | Benign/Attack shift, KS, PSI |
| 8 | GenAI SOC Analyst | Playbook retrieval + incident narrative |

<p align="center">
  <img src="reports/screenshots/02_threshold_lab.png" width="45%" alt="Threshold Lab"/>
  <img src="reports/screenshots/05_whatif_scorer.png" width="45%" alt="What-If Scorer"/>
</p>
<p align="center">
  <img src="reports/screenshots/07_drift_analytics.png" width="45%" alt="Drift Analytics"/>
  <img src="reports/screenshots/08_genai_soc_analyst.png" width="45%" alt="GenAI SOC Analyst"/>
</p>

---

## Repository layout

```
src/                 pipeline modules (data → models → analytics)
dashboard/           Plotly Dash app
notebooks/           EDA notebook
assets/metrics/      published JSON metrics (committed)
assets/knowledge/    MITRE-mapped attack playbooks for RAG
assets/models/       joblib models (gitignored — regenerate)
data/raw/            CICIDS CSVs (gitignored — download)
data/processed/      sample_*.parquet committed; cicids_* regenerated
reports/figures/     ROC/PR/SHAP/cluster plots
reports/screenshots/ dashboard captures
tests/               pytest smoke tests
Dockerfile           container image
docker-compose.yml   pipeline + dashboard services
Makefile             setup / sample / cicids / dashboard / test
```

---

## Data note & ethics

CICIDS2017 is a research benchmark of labeled network flows. This project is for **education and portfolio demonstration**. Do not use it as a production IDS without validation on your own telemetry. Raw CSVs are not redistributed here; obtain them from the dataset owners.

---

## License

MIT © Mohamed Y. Salem
