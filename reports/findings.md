# Findings Report — Network Intrusion Analytics (CICIDS2017)

**Author:** Mohamed Y. Salem  
**Audience:** security / data stakeholders  
**Run:** CICIDS2017 MachineLearningCSV · stratified sample of **200,000** flows (from ~2.83M)  
**Best binary model:** XGBoost  

## Executive summary

End-to-end intrusion analytics on real CICIDS2017 network flows: cleaned Inf/NaN telemetry, explored class imbalance, trained classical and neural detectors with SMOTE balancing, reported ROC-AUC with bootstrap 95% CIs, explained predictions with SHAP, typed attack families, scored unsupervised anomalies, monitored train/test drift (PSI/KS), and exposed results in an interactive Plotly Dash SOC dashboard.

## Key results

| Model | Test ROC-AUC | 95% CI | F1 |
|---|---:|---|---:|
| **XGBoost (best)** | **0.9999** | **[0.9998, 1.0000]** | **0.9974** |
| Random Forest | 0.9998 | [0.9997, 0.9999] | 0.9928 |
| Decision Tree | 0.9987 | [0.9982, 0.9991] | 0.9937 |
| Logistic Regression | 0.9753 | [0.9738, 0.9768] | 0.7796 |

Additional layers (same split):

- **MLP neural net:** ROC-AUC ≈ 0.996  
- **IsolationForest:** ROC-AUC ≈ 0.75 (unsupervised baseline)  
- **Multiclass attack typing:** macro-F1 ≈ 0.585 (rare classes weak)  
- **Drift:** 0 flags; train/test attack rate both ≈ 19.7%  

**Top SHAP drivers (XGBoost):** see `assets/metrics/cicids_shap.json` and `reports/figures/cicids_xgboost_shap_*.png`

**Clustering:** KMeans on attack traffic — silhouette ≈ **0.47**.

## Stakeholder talking points

- Strong held-out detection quality on CICIDS2017 flow features (XGBoost near-ceiling ROC-AUC with tight CIs).
- SHAP and what-if scoring surface which flow behaviors drive alerts (analyst trust).
- Threshold lab makes precision/recall tradeoffs explicit for SOC alert volume.
- Drift views confirm stratified splits are stable; Benign vs Attack median shifts highlight operational feature differences.
- GenAI/RAG layer turns scored alerts into MITRE-mapped incident narratives.

## How to open the dashboard

```bash
source .venv/bin/activate
export DASH_PREFIX=cicids
python -m dashboard.app
# → http://127.0.0.1:8050
```

## Artifacts

| Artifact | Path |
|---|---|
| Figures | `reports/figures/cicids_*.png` |
| Screenshots | `reports/screenshots/` |
| Metrics | `assets/metrics/cicids_*.json` |
| Models | `assets/models/cicids_*.joblib` (regenerate via pipeline) |
