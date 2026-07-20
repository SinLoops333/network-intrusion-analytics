"""Interactive SOC-style Plotly Dash threat analytics dashboard."""

from __future__ import annotations

import json
import os

import dash
import dash_bootstrap_components as dbc
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import ALL, Input, Output, State, dcc, html
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from src.config import BINARY_COL, LABEL_COL, METRICS, MODELS, REPORTS
from src.data_load import load_splits
from src.features import load_bundle, transform
from src.genai_soc import build_retriever, generate_incident_report, retrieve
from src.multiclass import threshold_sweep

PREFIX = os.environ.get("DASH_PREFIX", "cicids")


def _read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def _load_artifacts(prefix: str = PREFIX):
    train, _, test = load_splits(prefix=prefix)
    results = _read_json(METRICS / f"{prefix}_model_results.json")
    best = results["best_model"]
    model = joblib.load(MODELS / f"{prefix}_{best}.joblib")
    bundle = load_bundle(prefix)
    shap = _read_json(METRICS / f"{prefix}_shap.json") or {"top_features": []}
    clustering = _read_json(METRICS / f"{prefix}_clustering.json") or {}
    multiclass_meta = _read_json(METRICS / f"{prefix}_multiclass.json")
    multi_model = joblib.load(MODELS / f"{prefix}_multiclass_xgb.joblib") if (MODELS / f"{prefix}_multiclass_xgb.joblib").exists() else None
    label_encoder = joblib.load(MODELS / f"{prefix}_label_encoder.joblib") if (MODELS / f"{prefix}_label_encoder.joblib").exists() else None
    anomaly_meta = _read_json(METRICS / f"{prefix}_anomaly.json")
    neural_meta = _read_json(METRICS / f"{prefix}_neural_net.json")
    drift_meta = _read_json(METRICS / f"{prefix}_drift.json")
    genai_meta = _read_json(METRICS / f"{prefix}_genai_soc.json")
    iso = joblib.load(MODELS / f"{prefix}_isolation_forest.joblib") if (MODELS / f"{prefix}_isolation_forest.joblib").exists() else None
    mlp = joblib.load(MODELS / f"{prefix}_mlp_neural_net.joblib") if (MODELS / f"{prefix}_mlp_neural_net.joblib").exists() else None

    X_test = transform(test, bundle)
    proba = model.predict_proba(X_test)[:, 1]
    test = test.reset_index(drop=True).copy()
    test["attack_proba"] = proba
    if iso is not None:
        test["anomaly_score"] = -iso.decision_function(X_test)
    if mlp is not None:
        test["mlp_proba"] = mlp.predict_proba(X_test)[:, 1]

    return {
        "train": train,
        "test": test,
        "results": results,
        "best": best,
        "model": model,
        "bundle": bundle,
        "shap": shap,
        "clustering": clustering,
        "multiclass_meta": multiclass_meta,
        "multi_model": multi_model,
        "label_encoder": label_encoder,
        "anomaly_meta": anomaly_meta,
        "neural_meta": neural_meta,
        "drift_meta": drift_meta,
        "genai_meta": genai_meta,
        "iso": iso,
        "mlp": mlp,
    }


def create_app(prefix: str = PREFIX) -> dash.Dash:
    art = _load_artifacts(prefix)
    train, test = art["train"], art["test"]
    results, best = art["results"], art["best"]
    model, bundle = art["model"], art["bundle"]
    shap, clustering = art["shap"], art["clustering"]
    multi_meta = art["multiclass_meta"]
    multi_model, le = art["multi_model"], art["label_encoder"]
    anomaly_meta = art["anomaly_meta"]
    neural_meta = art["neural_meta"]
    drift_meta = art["drift_meta"]
    genai_meta = art["genai_meta"]
    iso, mlp = art["iso"], art["mlp"]

    # Precompute threshold curve
    sweep = threshold_sweep(test[BINARY_COL].to_numpy(), test["attack_proba"].to_numpy())
    fig_sweep = go.Figure()
    fig_sweep.add_trace(go.Scatter(x=sweep["threshold"], y=sweep["precision"], name="Precision"))
    fig_sweep.add_trace(go.Scatter(x=sweep["threshold"], y=sweep["recall"], name="Recall"))
    fig_sweep.add_trace(go.Scatter(x=sweep["threshold"], y=sweep["f1"], name="F1"))
    fig_sweep.update_layout(title="Precision / Recall / F1 vs Alert Threshold", xaxis_title="Threshold", yaxis_title="Score", margin=dict(t=40))

    label_counts = train[LABEL_COL].value_counts().reset_index()
    label_counts.columns = ["label", "count"]
    fig_labels = px.bar(label_counts.head(12), x="label", y="count", title="Attack-Type Mix (Train)")
    fig_labels.update_layout(xaxis_tickangle=-30, margin=dict(t=40, b=80))

    model_rows = [
        {
            "model": name,
            "roc_auc": payload["test"]["roc_auc"],
            "f1": payload["test"]["f1"],
            "precision": payload["test"]["precision"],
            "recall": payload["test"]["recall"],
        }
        for name, payload in results.items()
        if name != "best_model"
    ]
    if neural_meta:
        model_rows.append(
            {
                "model": "mlp_neural_net",
                "roc_auc": neural_meta["test"]["roc_auc"],
                "f1": neural_meta["test"]["f1"],
                "precision": neural_meta["test"]["precision"],
                "recall": neural_meta["test"]["recall"],
            }
        )
    if anomaly_meta:
        model_rows.append(
            {
                "model": "isolation_forest",
                "roc_auc": anomaly_meta["test_roc_auc"],
                "f1": None,
                "precision": None,
                "recall": None,
            }
        )
    model_df = pd.DataFrame(model_rows).sort_values("roc_auc", ascending=False)
    fig_models = px.bar(
        model_df,
        x="model",
        y=[c for c in ["roc_auc", "f1", "precision", "recall"] if c in model_df.columns],
        barmode="group",
        title="Model Leaderboard (Test) — Classical + Neural + Anomaly",
    )

    top_feats = pd.DataFrame(shap.get("top_features", [])[:12])
    fig_shap = (
        px.bar(top_feats.iloc[::-1], x="mean_abs_shap", y="feature", orientation="h", title=f"Global SHAP Drivers ({best})")
        if not top_feats.empty
        else go.Figure().update_layout(title="Run explain.py for SHAP")
    )

    if multi_meta:
        cm = np.array(multi_meta["confusion_matrix"])
        classes = multi_meta["classes"]
        support = [multi_meta["report"].get(c, {}).get("support", 0) for c in classes]
        keep_idx = np.argsort(support)[::-1][:10]
        cm_s = cm[np.ix_(keep_idx, keep_idx)]
        cls_s = [classes[i] for i in keep_idx]
        fig_cm = px.imshow(
            cm_s,
            x=cls_s,
            y=cls_s,
            text_auto=True,
            aspect="auto",
            title=f"Multiclass Confusion (top classes) · macro-F1={multi_meta['macro_f1']:.3f}",
        )
        fig_cm.update_layout(xaxis_tickangle=-35, margin=dict(t=40, b=100))
    else:
        fig_cm = go.Figure().update_layout(title="Train multiclass: python -m src.multiclass --prefix cicids")

    # Drift figures — train/test PSI is tiny on stratified splits; also show KS + benign-vs-attack shift
    if drift_meta:
        drift_df = pd.DataFrame(drift_meta["top_psi_features"]).copy()
        fig_drift_psi = px.bar(
            drift_df.sort_values("psi").tail(15),
            x="psi",
            y="feature",
            orientation="h",
            title="PSI (train vs test) — small values = stable split (expected)",
            labels={"psi": "Population Stability Index"},
        )
        fig_drift_psi.update_layout(xaxis_tickformat=".2e", margin=dict(t=40))
        fig_drift_ks = px.bar(
            drift_df.sort_values("ks_stat").tail(15),
            x="ks_stat",
            y="feature",
            orientation="h",
            title="Kolmogorov–Smirnov statistic (train vs test)",
            color="ks_pvalue",
            color_continuous_scale="Viridis_r",
        )
        fig_drift_ks.update_layout(margin=dict(t=40))
    else:
        fig_drift_psi = go.Figure().update_layout(title="Run: python -m src.drift --prefix cicids")
        fig_drift_ks = go.Figure()

    # Always-visible analytics: feature shift Benign vs Attack (more informative than train/test PSI)
    shift_feats = [f for f in ["Flow Duration", "Flow Packets/s", "Flow Bytes/s", "Average Packet Size", "Init_Win_bytes_forward", "Bwd Packet Length Std", "SYN Flag Count", "Idle Mean"] if f in train.columns][:6]
    shift_rows = []
    for f in shift_feats:
        b = train.loc[train[BINARY_COL] == 0, f]
        a = train.loc[train[BINARY_COL] == 1, f]
        shift_rows.append({"feature": f, "benign_median": float(b.median()), "attack_median": float(a.median())})
    shift_df = pd.DataFrame(shift_rows)
    fig_class_shift = go.Figure()
    if len(shift_df):
        fig_class_shift.add_bar(name="Benign median", x=shift_df["feature"], y=shift_df["benign_median"])
        fig_class_shift.add_bar(name="Attack median", x=shift_df["feature"], y=shift_df["attack_median"])
        fig_class_shift.update_layout(barmode="group", title="Feature Level Shift: Benign vs Attack (train medians)", xaxis_tickangle=-25, margin=dict(t=40), yaxis_type="log")

    # Precompute what-if feature controls (percentile-based so sliders always work)
    whatif_feats = [f for f in bundle.feature_names[:8] if f in train.columns]
    whatif_bounds = {}
    for f in whatif_feats:
        q05, q50, q95 = train[f].quantile([0.05, 0.5, 0.95]).tolist()
        if q95 <= q05:
            q95 = q05 + 1.0
        whatif_bounds[f] = (float(q05), float(q50), float(q95))

    def _score_whatif_values(feature_values: dict) -> tuple[str, go.Figure]:
        row = {f: float(train[f].median()) for f in bundle.feature_names}
        row.update(feature_values)
        df = pd.DataFrame([row])
        X = transform(df, bundle)
        proba = float(model.predict_proba(X)[0, 1])
        base = {f: float(train[f].median()) for f in bundle.feature_names}
        base_p = float(model.predict_proba(transform(pd.DataFrame([base]), bundle))[0, 1])
        deltas = []
        for feat in feature_values:
            tmp = base.copy()
            tmp[feat] = feature_values[feat]
            p = float(model.predict_proba(transform(pd.DataFrame([tmp]), bundle))[0, 1])
            deltas.append({"feature": feat, "delta_proba": p - base_p})
        fig = px.bar(pd.DataFrame(deltas), x="feature", y="delta_proba", title="Feature impact vs median baseline (Δ attack probability)")
        fig.update_layout(xaxis_tickangle=-25, margin=dict(t=40), template="plotly_dark")
        msg = f"Attack probability: {proba:.3f}  |  baseline(median flow): {base_p:.3f}  |  Δ={proba - base_p:+.3f}"
        return msg, fig

    default_whatif_vals = {f: whatif_bounds[f][1] for f in whatif_feats}
    default_whatif_msg, default_whatif_fig = _score_whatif_values(default_whatif_vals)
    # Anomaly vs supervised scatter
    if "anomaly_score" in test.columns:
        fig_ano = px.scatter(
            test.sample(n=min(3000, len(test)), random_state=42),
            x="attack_proba",
            y="anomaly_score",
            color=test.sample(n=min(3000, len(test)), random_state=42)[BINARY_COL].map({0: "Benign", 1: "Attack"}),
            title="Supervised Prob vs Unsupervised Anomaly Score",
            opacity=0.5,
        )
    else:
        fig_ano = go.Figure().update_layout(title="Run: python -m src.anomaly --prefix cicids")

    if "mlp_proba" in test.columns:
        fig_ens = px.scatter(
            test.sample(n=min(3000, len(test)), random_state=0),
            x="attack_proba",
            y="mlp_proba",
            color=test.sample(n=min(3000, len(test)), random_state=0)[BINARY_COL].map({0: "Benign", 1: "Attack"}),
            title=f"Ensemble view: {best} vs MLP Neural Net",
            opacity=0.5,
        )
    else:
        fig_ens = go.Figure().update_layout(title="Run: python -m src.neural_net --prefix cicids")

    attack_options = [{"label": "All", "value": "ALL"}] + [
        {"label": str(a), "value": str(a)} for a in sorted(test[LABEL_COL].astype(str).unique())
    ]

    kpi = results[best]["test"]
    app = dash.Dash(__name__, external_stylesheets=[dbc.themes.CYBORG], suppress_callback_exceptions=True)
    app.title = "SOC Threat Analytics"

    def kpi_card(title, value, color="primary"):
        return dbc.Card(dbc.CardBody([html.Div(title, className="text-muted small"), html.H4(value, className=f"text-{color} mb-0")]), className="mb-2")

    app.layout = dbc.Container(
        [
            html.H2("Network Intrusion SOC Analytics + AI/ML Lab", className="mt-3 mb-0"),
            html.P(
                f"Dataset: {prefix} · Best binary model: {best} · "
                f"ROC-AUC {kpi['roc_auc']:.4f} (95% CI {kpi['roc_auc_ci_low']:.4f}–{kpi['roc_auc_ci_high']:.4f})",
                className="text-muted",
            ),
            dbc.Row(
                [
                    dbc.Col(kpi_card("Test flows", f"{len(test):,}"), md=2),
                    dbc.Col(kpi_card("Attack rate", f"{test[BINARY_COL].mean()*100:.1f}%", "danger"), md=2),
                    dbc.Col(kpi_card("Best F1", f"{kpi['f1']:.3f}", "success"), md=2),
                    dbc.Col(kpi_card("MLP AUC", f"{neural_meta['test']['roc_auc']:.3f}" if neural_meta else "n/a", "info"), md=2),
                    dbc.Col(kpi_card("IForest AUC", f"{anomaly_meta['test_roc_auc']:.3f}" if anomaly_meta else "n/a", "warning"), md=2),
                    dbc.Col(kpi_card("Drift flags", f"{drift_meta['n_drift_flags']}" if drift_meta else "n/a"), md=2),
                ],
                className="mb-3",
            ),
            dcc.Tabs(
                id="tabs",
                value="tab-ops",
                children=[
                    dcc.Tab(label="1) Detection Ops", value="tab-ops"),
                    dcc.Tab(label="2) Threshold Lab", value="tab-threshold"),
                    dcc.Tab(label="3) Live Alert Feed", value="tab-alerts"),
                    dcc.Tab(label="4) Attack Typing", value="tab-multi"),
                    dcc.Tab(label="5) What-If Scorer", value="tab-whatif"),
                    dcc.Tab(label="6) Neural + Anomaly", value="tab-ai"),
                    dcc.Tab(label="7) Drift Analytics", value="tab-drift"),
                    dcc.Tab(label="8) GenAI SOC Analyst", value="tab-genai"),
                ],
            ),
            html.Div(id="tab-body", className="mt-3"),
            dcc.Store(id="store-sweep", data=sweep.to_dict("records")),
            dcc.Interval(id="alert-interval", interval=2000, n_intervals=0, disabled=True),
        ],
        fluid=True,
    )

    @app.callback(Output("tab-body", "children"), Input("tabs", "value"))
    def render_tab(tab):
        if tab == "tab-ops":
            return html.Div(
                [
                    dbc.Row([dbc.Col(dcc.Graph(figure=fig_models), md=7), dbc.Col(dcc.Graph(figure=fig_shap), md=5)]),
                    dbc.Row([dbc.Col(dcc.Graph(figure=fig_labels), md=12)]),
                    html.Pre(json.dumps({k: clustering.get(k) for k in ("n_attacks", "n_clusters", "silhouette", "cluster_sizes")}, indent=2)),
                ]
            )
        if tab == "tab-threshold":
            return html.Div(
                [
                    html.P("Move the slider to simulate SOC alert sensitivity. Lower threshold = more alerts, higher recall, usually lower precision."),
                    dcc.Slider(id="thr-slider", min=0.05, max=0.95, step=0.05, value=0.50, marks={i / 100: f"{i/100:.2f}" for i in range(5, 100, 15)}),
                    html.Div(id="thr-kpis", className="mt-2"),
                    dcc.Graph(figure=fig_sweep),
                    dcc.Graph(id="thr-cm"),
                    html.H5("Cost model (illustrative)"),
                    dbc.Row(
                        [
                            dbc.Col([html.Label("Cost of missed attack (FN)"), dcc.Input(id="cost-fn", type="number", value=1000, className="form-control")], md=4),
                            dbc.Col([html.Label("Cost of false alert (FP)"), dcc.Input(id="cost-fp", type="number", value=20, className="form-control")], md=4),
                            dbc.Col(html.Div(id="cost-out", className="mt-4"), md=4),
                        ]
                    ),
                ]
            )
        if tab == "tab-alerts":
            return html.Div(
                [
                    html.P("Simulated streaming SOC feed: samples random held-out flows every 2s and raises alerts above the threshold."),
                    dbc.Row(
                        [
                            dbc.Col(dcc.Dropdown(id="alert-label-filter", options=attack_options, value="ALL", clearable=False), md=4),
                            dbc.Col(dcc.Slider(id="alert-thr", min=0.1, max=0.9, step=0.05, value=0.5, marks={0.1: "0.1", 0.5: "0.5", 0.9: "0.9"}), md=5),
                            dbc.Col(dbc.Switch(id="alert-run", label="Stream ON", value=False), md=3),
                        ]
                    ),
                    dcc.Graph(id="alert-trend"),
                    html.Div(id="alert-table"),
                    dcc.Store(id="alert-history", data=[]),
                ]
            )
        if tab == "tab-multi":
            return html.Div(
                [
                    html.P("Beyond binary detection: classify the attack family (DoS, DDoS, PortScan, BruteForce, WebAttack, …)."),
                    dcc.Graph(figure=fig_cm),
                    dbc.Button("Score random batch with attack typing", id="multi-btn", color="info", className="mb-2"),
                    html.Div(id="multi-table"),
                ]
            )
        if tab == "tab-ai":
            return html.Div(
                [
                    html.P("Compare classical supervised detection with MLP neural net and IsolationForest anomaly detection."),
                    dbc.Row([dbc.Col(dcc.Graph(figure=fig_ens), md=6), dbc.Col(dcc.Graph(figure=fig_ano), md=6)]),
                    html.Pre(json.dumps({"neural_net": neural_meta, "anomaly": anomaly_meta}, indent=2)[:4000]),
                ]
            )
        if tab == "tab-drift":
            ar = (drift_meta or {}).get("attack_rate_shift", {})
            return html.Div(
                [
                    html.P("Train/test PSI is usually tiny on a random stratified split (good). The useful view is Benign vs Attack feature shift + KS stats."),
                    html.P(
                        f"Train attack rate={ar.get('train_attack_rate', float('nan')):.3f} · "
                        f"Test={ar.get('test_attack_rate', float('nan')):.3f} · "
                        f"|Δ|={ar.get('abs_delta', float('nan')):.4f} · drift flags={ (drift_meta or {}).get('n_drift_flags', 'n/a') }"
                    ),
                    dcc.Graph(figure=fig_class_shift),
                    dbc.Row(
                        [
                            dbc.Col(dcc.Graph(figure=fig_drift_ks), md=6),
                            dbc.Col(dcc.Graph(figure=fig_drift_psi), md=6),
                        ]
                    ),
                    html.Pre(json.dumps((drift_meta or {}).get("interpretation", {}), indent=2)),
                ]
            )
        if tab == "tab-genai":
            example = (genai_meta or {}).get("example_narrative") or "Run: python -m src.genai_soc --prefix cicids"
            return html.Div(
                [
                    html.P("RAG-style GenAI SOC analyst: retrieves MITRE-mapped playbooks via TF-IDF and generates structured incident narratives."),
                    dbc.Button("Generate incident report from random alert", id="genai-btn", color="danger", className="mb-2"),
                    html.Div(id="genai-out"),
                    html.Hr(),
                    html.H5("Example narrative"),
                    html.Pre(example, style={"whiteSpace": "pre-wrap"}),
                ]
            )
        # what-if (percentile sliders — avoids broken huge-range native sliders)
        controls = []
        for feat in whatif_feats:
            q05, q50, q95 = whatif_bounds[feat]
            controls.append(
                dbc.Col(
                    [
                        html.Label(f"{feat}  (p5={q05:.3g} → p95={q95:.3g})", className="small"),
                        dcc.Slider(
                            id={"type": "whatif", "feature": feat},
                            min=0,
                            max=100,
                            step=1,
                            value=50,
                            marks={0: "p5", 50: "p50", 100: "p95"},
                            tooltip={"placement": "bottom", "always_visible": False},
                        ),
                    ],
                    md=6,
                    className="mb-2",
                )
            )
        return html.Div(
            [
                html.P("Move percentile sliders (p5→p95), then click Score. Chart starts with the median baseline."),
                dbc.Row(controls),
                dbc.Button("Score what-if flow", id="whatif-btn", color="warning", className="my-2"),
                html.H4(id="whatif-out", children=default_whatif_msg),
                dcc.Graph(id="whatif-bar", figure=default_whatif_fig),
            ]
        )

    @app.callback(
        Output("thr-kpis", "children"),
        Output("thr-cm", "figure"),
        Output("cost-out", "children"),
        Input("thr-slider", "value"),
        Input("cost-fn", "value"),
        Input("cost-fp", "value"),
    )
    def update_threshold(thr, cost_fn, cost_fp):
        thr = float(thr or 0.5)
        cost_fn = float(cost_fn or 1000)
        cost_fp = float(cost_fp or 20)
        y = test[BINARY_COL].to_numpy()
        pred = (test["attack_proba"].to_numpy() >= thr).astype(int)
        prec = precision_score(y, pred, zero_division=0)
        rec = recall_score(y, pred, zero_division=0)
        f1 = f1_score(y, pred, zero_division=0)
        cm = confusion_matrix(y, pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        expected_cost = fn * cost_fn + fp * cost_fp
        kpis = dbc.Row(
            [
                dbc.Col(kpi_card("Precision", f"{prec:.3f}")),
                dbc.Col(kpi_card("Recall", f"{rec:.3f}", "warning")),
                dbc.Col(kpi_card("F1", f"{f1:.3f}", "success")),
                dbc.Col(kpi_card("Alerts", f"{int(pred.sum()):,}", "danger")),
            ]
        )
        fig = px.imshow(cm, text_auto=True, x=["Pred Benign", "Pred Attack"], y=["True Benign", "True Attack"], title=f"Confusion @ threshold={thr:.2f}", color_continuous_scale="Blues")
        cost = html.Div([html.Div(f"FN={fn:,} · FP={fp:,} · TP={tp:,} · TN={tn:,}"), html.H5(f"Expected ops cost: ${expected_cost:,.0f}", className="text-warning")])
        return kpis, fig, cost

    @app.callback(Output("alert-interval", "disabled"), Input("alert-run", "value"))
    def toggle_stream(on):
        return not bool(on)

    @app.callback(
        Output("alert-history", "data"),
        Output("alert-table", "children"),
        Output("alert-trend", "figure"),
        Input("alert-interval", "n_intervals"),
        State("alert-history", "data"),
        State("alert-thr", "value"),
        State("alert-label-filter", "value"),
        prevent_initial_call=False,
    )
    def stream_alerts(n, history, thr, label_filter):
        history = history or []
        thr = float(thr or 0.5)
        pool = test if label_filter in (None, "ALL") else test[test[LABEL_COL].astype(str) == label_filter]
        if len(pool) == 0:
            pool = test
        batch = pool.sample(n=min(25, len(pool)), random_state=None)
        for _, row in batch.iterrows():
            history.append(
                {
                    "t": len(history),
                    "label": str(row[LABEL_COL]),
                    "proba": float(row["attack_proba"]),
                    "alert": bool(row["attack_proba"] >= thr),
                }
            )
        history = history[-300:]
        hist_df = pd.DataFrame(history)
        fig = px.scatter(
            hist_df,
            x="t",
            y="proba",
            color=hist_df["alert"].map({True: "ALERT", False: "ok"}),
            hover_data=["label"],
            title="Streaming attack probability (simulated)",
            color_discrete_map={"ALERT": "#ff5252", "ok": "#66bb6a"},
        )
        fig.add_hline(y=thr, line_dash="dash", line_color="orange")
        alerts = hist_df[hist_df["alert"]].tail(12)[::-1]
        table = dbc.Table.from_dataframe(alerts.round(4), striped=True, bordered=True, hover=True, size="sm") if len(alerts) else html.Em("No alerts yet — lower threshold or turn Stream ON.")
        return history, table, fig

    @app.callback(Output("multi-table", "children"), Input("multi-btn", "n_clicks"), prevent_initial_call=True)
    def score_multiclass(_n):
        if multi_model is None or le is None:
            return html.Em("Multiclass model missing. Run: python -m src.multiclass --prefix cicids")
        batch = test.sample(n=min(20, len(test)), random_state=None)
        X = transform(batch, bundle)
        pred_id = multi_model.predict(X)
        pred_lbl = le.inverse_transform(pred_id)
        proba = multi_model.predict_proba(X).max(axis=1)
        out = batch[[LABEL_COL, BINARY_COL]].copy()
        out["pred_attack_type"] = pred_lbl
        out["confidence"] = proba
        out["binary_attack_proba"] = batch["attack_proba"].values
        return dbc.Table.from_dataframe(out.round(4), striped=True, bordered=True, hover=True, size="sm")

    @app.callback(
        Output("whatif-out", "children"),
        Output("whatif-bar", "figure"),
        Input("whatif-btn", "n_clicks"),
        State({"type": "whatif", "feature": ALL}, "id"),
        State({"type": "whatif", "feature": ALL}, "value"),
        prevent_initial_call=True,
    )
    def score_whatif(_n, ids, values):
        # Slider values are percentiles 0–100 mapped into [p5, p95]
        feature_values = {}
        for ident, pct in zip(ids or [], values or []):
            feat = ident["feature"]
            q05, _, q95 = whatif_bounds[feat]
            pct = 0 if pct is None else float(pct)
            feature_values[feat] = q05 + (q95 - q05) * (pct / 100.0)
        if not feature_values:
            feature_values = default_whatif_vals
        return _score_whatif_values(feature_values)

    @app.callback(Output("genai-out", "children"), Input("genai-btn", "n_clicks"), prevent_initial_call=True)
    def genai_incident(_n):
        playbooks, vectorizer, matrix = build_retriever()
        attacks = test[test[BINARY_COL] == 1]
        row = (attacks if len(attacks) else test).sample(n=1, random_state=None).iloc[0]
        X = transform(pd.DataFrame([row]), bundle)
        proba = float(model.predict_proba(X)[0, 1])
        pred_label = None
        if multi_model is not None and le is not None:
            pred_label = str(le.inverse_transform(multi_model.predict(X))[0])
        anomaly = float(row["anomaly_score"]) if "anomaly_score" in row.index else None
        top_features = []
        for f in [t["feature"] for t in shap.get("top_features", [])[:6]]:
            if f in row.index:
                try:
                    top_features.append({"feature": f, "value": float(row[f])})
                except (TypeError, ValueError):
                    pass
        query = f"{row[LABEL_COL]} {pred_label or ''} {proba:.2f} " + " ".join(t["feature"] for t in top_features)
        retrieved = retrieve(query, playbooks, vectorizer, matrix, top_k=2)
        report = generate_incident_report(
            true_label=str(row[LABEL_COL]),
            pred_label=pred_label,
            attack_proba=proba,
            anomaly_score=anomaly,
            top_features=top_features,
            retrieved=retrieved,
        )
        return html.Div(
            [
                dbc.Badge(report["severity"], color="danger", className="me-2"),
                html.Strong(f" proba={report['attack_proba']:.3f} · true={report['true_label']} · pred={report['pred_label']}"),
                html.Pre(report["narrative"], style={"whiteSpace": "pre-wrap"}, className="mt-2"),
                html.Pre(json.dumps({"retrieved": report["retrieved_playbooks"], "actions": report["recommended_actions"], "mitre": report["mitre_techniques"]}, indent=2)),
            ]
        )

    return app


def main() -> None:
    host = os.environ.get("DASH_HOST", "127.0.0.1")
    port = int(os.environ.get("DASH_PORT", "8050"))
    app = create_app(prefix=PREFIX)
    print(f"Open in browser: http://{host}:{port}/")
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
