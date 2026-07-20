"""RAG-style GenAI SOC analyst: retrieve playbooks + generate incident narratives."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import ASSETS, BINARY_COL, LABEL_COL, METRICS, MODELS, REPORTS, ensure_dirs
from src.data_load import load_splits
from src.features import load_bundle, transform

KNOWLEDGE = ASSETS / "knowledge" / "attack_playbooks.json"
INCIDENTS = REPORTS / "incidents"


def _load_playbooks() -> list[dict]:
    data = json.loads(KNOWLEDGE.read_text(encoding="utf-8"))
    return data["playbooks"]


def _playbook_corpus(playbooks: list[dict]) -> list[str]:
    docs = []
    for p in playbooks:
        docs.append(
            " ".join(
                [
                    p["id"],
                    p["summary"],
                    " ".join(p.get("aliases", [])),
                    " ".join(p.get("signals", [])),
                    " ".join(p.get("response", [])),
                    " ".join(p.get("mitre", [])),
                ]
            )
        )
    return docs


def build_retriever(playbooks: list[dict] | None = None):
    playbooks = playbooks or _load_playbooks()
    corpus = _playbook_corpus(playbooks)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(corpus)
    return playbooks, vectorizer, matrix


def retrieve(query: str, playbooks, vectorizer, matrix, top_k: int = 2) -> list[dict]:
    q = vectorizer.transform([query])
    sims = cosine_similarity(q, matrix).ravel()
    idx = np.argsort(sims)[::-1][:top_k]
    out = []
    for i in idx:
        item = dict(playbooks[i])
        item["retrieval_score"] = float(sims[i])
        out.append(item)
    return out


def generate_incident_report(
    *,
    true_label: str,
    pred_label: str | None,
    attack_proba: float,
    anomaly_score: float | None,
    top_features: list[dict],
    retrieved: list[dict],
) -> dict:
    """Template + retrieval grounded 'GenAI' analyst narrative (offline, reproducible)."""
    primary = retrieved[0] if retrieved else None
    severity = (
        "CRITICAL"
        if attack_proba >= 0.9
        else "HIGH"
        if attack_proba >= 0.7
        else "MEDIUM"
        if attack_proba >= 0.4
        else "LOW"
    )
    feature_txt = ", ".join(f"{f['feature']} ({f['value']:.3g})" for f in top_features[:5]) or "n/a"
    playbook_txt = primary["summary"] if primary else "No close playbook match."
    actions = primary.get("response", ["escalate to analyst"]) if primary else ["escalate to analyst"]
    mitre = primary.get("mitre", []) if primary else []

    narrative = (
        f"Automated SOC analyst review: flow scored with attack probability {attack_proba:.3f} "
        f"(severity={severity}). Ground-truth label context is '{true_label}'"
        + (f" and multiclass prediction '{pred_label}'." if pred_label else ".")
        + (
            f" Unsupervised anomaly score={anomaly_score:.3f}."
            if anomaly_score is not None
            else ""
        )
        + f" Dominant telemetry drivers: {feature_txt}. "
        + f"Retrieved control playbook '{primary['id'] if primary else 'none'}' "
        + f"(similarity={primary['retrieval_score']:.3f}): {playbook_txt} "
        + f"Recommended response actions: {'; '.join(actions)}. "
        + (f"Mapped MITRE techniques: {', '.join(mitre)}." if mitre else "")
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "severity": severity,
        "true_label": true_label,
        "pred_label": pred_label,
        "attack_proba": attack_proba,
        "anomaly_score": anomaly_score,
        "top_features": top_features,
        "retrieved_playbooks": [
            {"id": r["id"], "score": r["retrieval_score"], "mitre": r.get("mitre", [])} for r in retrieved
        ],
        "recommended_actions": actions,
        "mitre_techniques": mitre,
        "narrative": narrative,
        "method": "tfidf_rag_plus_structured_generation",
    }


def run_genai_demo(prefix: str = "cicids", n_incidents: int = 12) -> dict:
    ensure_dirs()
    INCIDENTS.mkdir(parents=True, exist_ok=True)
    playbooks, vectorizer, matrix = build_retriever()

    _, _, test = load_splits(prefix=prefix)
    bundle = load_bundle(prefix)
    binary_model = joblib.load(MODELS / f"{prefix}_{(json.loads((METRICS / f'{prefix}_model_results.json').read_text())['best_model'])}.joblib")

    multi_model = MODELS / f"{prefix}_multiclass_xgb.joblib"
    le_path = MODELS / f"{prefix}_label_encoder.joblib"
    multi = joblib.load(multi_model) if multi_model.exists() else None
    le = joblib.load(le_path) if le_path.exists() else None
    iso_path = MODELS / f"{prefix}_isolation_forest.joblib"
    iso = joblib.load(iso_path) if iso_path.exists() else None

    # prefer attack-looking rows for interesting reports
    attacks = test[test[BINARY_COL] == 1]
    pool = attacks if len(attacks) >= n_incidents else test
    sample = pool.sample(n=min(n_incidents, len(pool)), random_state=42)

    shap_path = METRICS / f"{prefix}_shap.json"
    shap_feats = []
    if shap_path.exists():
        shap_feats = [t["feature"] for t in json.loads(shap_path.read_text()).get("top_features", [])[:8]]

    reports = []
    for _, row in sample.iterrows():
        df = pd.DataFrame([row])
        X = transform(df, bundle)
        proba = float(binary_model.predict_proba(X)[0, 1])
        pred_label = None
        if multi is not None and le is not None:
            pred_label = str(le.inverse_transform(multi.predict(X))[0])
        anomaly = float(-iso.decision_function(X)[0]) if iso is not None else None

        top_features = []
        for f in shap_feats:
            if f in row.index:
                try:
                    top_features.append({"feature": f, "value": float(row[f])})
                except (TypeError, ValueError):
                    pass

        query = f"{row[LABEL_COL]} {pred_label or ''} attack probability {proba:.2f} " + " ".join(
            f"{t['feature']}" for t in top_features
        )
        retrieved = retrieve(query, playbooks, vectorizer, matrix, top_k=2)
        report = generate_incident_report(
            true_label=str(row[LABEL_COL]),
            pred_label=pred_label,
            attack_proba=proba,
            anomaly_score=anomaly,
            top_features=top_features,
            retrieved=retrieved,
        )
        reports.append(report)

    out_path = INCIDENTS / f"{prefix}_incident_reports.json"
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    summary = {
        "n_reports": len(reports),
        "path": f"reports/incidents/{prefix}_incident_reports.json",
        "method": "TF-IDF retrieval over cyber playbooks + structured narrative generation",
        "example_narrative": reports[0]["narrative"] if reports else None,
    }
    with open(METRICS / f"{prefix}_genai_soc.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[genai] wrote {len(reports)} incident reports -> {out_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="cicids")
    parser.add_argument("--n", type=int, default=12)
    args = parser.parse_args()
    run_genai_demo(prefix=args.prefix, n_incidents=args.n)


if __name__ == "__main__":
    main()
