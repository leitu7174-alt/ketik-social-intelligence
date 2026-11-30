"""Mesin Machine Learning, Klasterisasi, Jaringan Hashtag, dan Analitik Teks Terpadu (IG & TikTok).

Prinsip:
- Model prediksi dilatih TERPISAH untuk tiap platform (Instagram, TikTok) dan tiap target metrik
  (views / reach / impressions) agar definisi metrik tidak tercampur.
- Fitur hanya variabel pra-publikasi (zero target leakage).
- Jika data tidak mencukupi (< MIN_ROWS_MODEL / MIN_ROWS_CLUSTER / MIN_COMMENTS_TOPIC), fungsi
  mengembalikan status "insufficient" beserta jumlah data dan syarat minimum.
"""
from __future__ import annotations

import platform as _platform
import re
import sys
import warnings
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Optional

import joblib
import networkx as nx
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import NMF, PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import etl

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

BASE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = BASE_DIR / "artifacts" / "models_bundle.joblib"
BUNDLE_VERSION = 3
RANDOM_STATE = 42

MIN_ROWS_MODEL = 20
MIN_ROWS_CLUSTER = 10
MIN_COMMENTS_KEYWORDS = 5
MIN_COMMENTS_TOPIC = 15

CAT_FEATURES = ["format"]
NUM_FEATURES = [
    "duration_sec",
    "caption_length",
    "hashtag_count",
    "publish_hour",
    "publish_day",
    "is_weekend",
    "has_question",
    "has_number",
]
FEATURES = CAT_FEATURES + NUM_FEATURES
FORBIDDEN_FEATURES = {"views", "reach", "impressions", "likes", "shares", "comments_count", "engagement_rate"}
assert not (set(FEATURES) & FORBIDDEN_FEATURES)

CLUSTER_FEATURES = ["log_duration", "caption_length", "hashtag_count", "zscore", "engagement_rate"]
CLUSTER_WEIGHTS = {
    "log_duration": 0.5,
    "caption_length": 0.5,
    "hashtag_count": 0.5,
    "zscore": 1.0,
    "engagement_rate": 1.0,
}
DAY_NAMES = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
CATEGORY_ORDER = ["Low", "Medium", "High"]


def _rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "format": df["format_model"].astype(str).to_numpy(),
        "duration_sec": df["duration_feat"].astype(float).to_numpy(),
        "caption_length": df["caption_length"].astype(float).to_numpy(),
        "hashtag_count": df["hashtag_count"].astype(float).to_numpy(),
        "publish_hour": df["publish_hour"].astype(float).to_numpy(),
        "publish_day": df["publish_day"].astype(float).to_numpy(),
        "is_weekend": df["is_weekend"].astype(float).to_numpy(),
        "has_question": df["has_question"].astype(float).to_numpy(),
        "has_number": df["has_number"].astype(float).to_numpy(),
    })[FEATURES]


def build_pipeline(model) -> Pipeline:
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ("num", SimpleImputer(strategy="median", keep_empty_features=True), NUM_FEATURES),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def candidate_regressors() -> dict:
    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        )
    }
    if XGBRegressor is not None:
        models["XGBoost"] = XGBRegressor(
            n_estimators=250, learning_rate=0.05, max_depth=3, subsample=0.8,
            colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=1, verbosity=0
        )
    return models


def categorize_values(y, q33: float, q67: float) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    return np.where(y <= q33, "Low", np.where(y > q67, "High", "Medium"))


def _format_stats(rows: pd.DataFrame) -> list:
    out = []
    for f, g in rows.groupby("format_model"):
        vid = g.loc[g["duration_feat"] > 0, "duration_feat"]
        out.append({
            "format": f,
            "n": int(len(g)),
            "median_duration": float(vid.median()) if len(vid) else 0.0,
            "p10_duration": float(vid.quantile(0.10)) if len(vid) else 0.0,
            "p90_duration": float(vid.quantile(0.90)) if len(vid) else 0.0,
        })
    return out


def train_platform_metric(df_platform: pd.DataFrame, platform: str, metric: str) -> dict:
    """Melatih regresi (log1p) dan klasifikasi (Low/Medium/High) untuk satu platform dan satu metrik."""
    rows = df_platform[df_platform[metric].notna()].sort_values("published_at").reset_index(drop=True)
    n = int(len(rows))
    if n < MIN_ROWS_MODEL:
        return {
            "status": "insufficient",
            "platform": platform,
            "metric": metric,
            "n": n,
            "min_required": MIN_ROWS_MODEL,
        }
    X_all = model_frame(rows)
    y_all = np.log1p(rows[metric].astype(float).to_numpy())
    split = min(int(n * 0.8), n - 2)
    X_train, X_test = X_all.iloc[:split], X_all.iloc[split:]
    y_train, y_test = y_all[:split], y_all[split:]
    q33, q67 = (float(v) for v in np.quantile(y_train, [1 / 3, 2 / 3]))
    warns = []
    if len(y_test) < 10:
        warns.append(f"Data uji hanya {len(y_test)} baris; metrik evaluasi tidak stabil.")

    baseline_pred = np.full(len(y_test), y_train.mean())
    baseline = {
        "rmse": _rmse(y_test, baseline_pred),
        "mae": float(mean_absolute_error(y_test, baseline_pred)),
        "r2": float(r2_score(y_test, baseline_pred)) if len(y_test) > 1 else float("nan"),
    }

    candidates, fitted = {}, {}
    for name, model in candidate_regressors().items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        candidates[name] = {
            "rmse": _rmse(y_test, pred),
            "mae": float(mean_absolute_error(y_test, pred)),
            "r2": float(r2_score(y_test, pred)) if len(y_test) > 1 else float("nan"),
        }
        fitted[name] = (pipe, pred)
    best = min(candidates, key=lambda k: candidates[k]["rmse"])
    eval_pipe, pred = fitted[best]
    residuals = y_test - pred

    cls_true = categorize_values(y_test, q33, q67)
    cls_train = categorize_values(y_train, q33, q67)
    classification = None
    if len(set(cls_train)) >= 2:
        clf = build_pipeline(
            RandomForestClassifier(
                n_estimators=250, min_samples_leaf=2, class_weight="balanced",
                random_state=RANDOM_STATE, n_jobs=-1
            )
        ).fit(X_train, cls_train)
        cls_pred = clf.predict(X_test)
        majority = pd.Series(cls_train).value_counts().index[0]
        classification = {
            "y_class_actual": cls_true.tolist(),
            "y_class_pred": cls_pred.tolist(),
            "confusion_matrix": confusion_matrix(cls_true, cls_pred, labels=CATEGORY_ORDER).tolist(),
            "labels": CATEGORY_ORDER,
            "accuracy": float(accuracy_score(cls_true, cls_pred)),
            "macro_f1": float(f1_score(cls_true, cls_pred, average="macro", labels=CATEGORY_ORDER, zero_division=0)),
            "accuracy_baseline": float(np.mean(cls_true == majority)),
            "majority_class": str(majority),
        }
        final_clf = build_pipeline(
            RandomForestClassifier(
                n_estimators=250, min_samples_leaf=2, class_weight="balanced",
                random_state=RANDOM_STATE, n_jobs=-1
            )
        ).fit(X_all, categorize_values(y_all, q33, q67))
    else:
        final_clf = None
        warns.append("Klasifikasi dilewati: data latih hanya memiliki satu kategori.")

    imp = permutation_importance(
        eval_pipe, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE,
        scoring="neg_root_mean_squared_error"
    )
    importance = sorted(
        [
            {"feature": f, "importance": float(m), "std": float(s)}
            for f, m, s in zip(FEATURES, imp.importances_mean, imp.importances_std)
        ],
        key=lambda r: r["importance"],
        reverse=True,
    )

    final_pipe = clone(build_pipeline(candidate_regressors()[best])).fit(X_all, y_all)
    metrics = {
        "RMSE": candidates[best]["rmse"],
        "MAE": candidates[best]["mae"],
        "R2": candidates[best]["r2"],
        "R2_baseline": baseline["r2"],
        "RMSE_baseline": baseline["rmse"],
        "MAE_baseline": baseline["mae"],
        "Accuracy": classification["accuracy"] if classification else None,
        "Macro_F1": classification["macro_f1"] if classification else None,
        "Accuracy_baseline": classification["accuracy_baseline"] if classification else None,
    }
    return {
        "status": "ok",
        "platform": platform,
        "metric": metric,
        "n": n,
        "warnings": warns,
        "model_name": best,
        "features": FEATURES,
        "pipeline": eval_pipe,
        "final_pipeline": final_pipe,
        "final_classifier": final_clf,
        "metrics": metrics,
        "candidates": candidates,
        "baseline": baseline,
        "y_test_actual": y_test.tolist(),
        "y_test_pred": pred.tolist(),
        "residuals": residuals.tolist(),
        "y_test_actual_raw": np.expm1(y_test).tolist(),
        "y_test_pred_raw": np.expm1(pred).tolist(),
        "test_dates": [str(d) for d in rows["published_at"].iloc[split:]],
        "classification": classification,
        "importance": importance,
        "thresholds": {"q33": q33, "q67": q67},
        "reference_value": float(np.expm1(y_all.mean())),
        "split": {
            "n_train": int(split),
            "n_test": int(n - split),
            "train_end": str(rows["published_at"].iloc[split - 1]),
            "test_start": str(rows["published_at"].iloc[split]),
            "test_end": str(rows["published_at"].iloc[-1]),
        },
        "format_stats": _format_stats(rows),
        "limits": {
            "caption_max": int(max(100, rows["caption_length"].quantile(0.99))),
            "hashtag_max": int(max(10, rows["hashtag_count"].quantile(0.99))),
        },
    }


def predict_log(entry: dict, rows: list) -> np.ndarray:
    frame = pd.DataFrame(rows)
    for c in ["duration_sec"] + NUM_FEATURES[1:]:
        frame[c] = frame[c].astype(float)
    return np.asarray(entry["final_pipeline"].predict(frame[FEATURES]), dtype=float)


def predict_value(entry: dict, row: dict) -> dict:
    pred_log = float(predict_log(entry, [row])[0])
    value = float(np.expm1(pred_log))
    rmse = entry["metrics"]["RMSE"]
    q = entry["thresholds"]
    cat_reg = str(categorize_values([pred_log], q["q33"], q["q67"])[0])
    cat_clf, probs = None, None
    if entry.get("final_classifier") is not None:
        frame = pd.DataFrame([row])
        for c in NUM_FEATURES:
            frame[c] = frame[c].astype(float)
        clf = entry["final_classifier"]
        cat_clf = str(clf.predict(frame[FEATURES])[0])
        probs = {str(k): float(v) for k, v in zip(clf.classes_, clf.predict_proba(frame[FEATURES])[0])}
    ref = entry["reference_value"]
    return {
        "value": value,
        "pred_log": pred_log,
        "category_reg": cat_reg,
        "category_clf": cat_clf,
        "probs": probs,
        "reference": ref,
        "relative_pct": (value / ref - 1.0) * 100.0 if ref > 0 else 0.0,
        "low": float(np.expm1(pred_log - rmse)),
        "high": float(np.expm1(pred_log + rmse)),
    }


def typical_duration(entry: dict, fmt: str) -> int:
    if fmt not in etl.VIDEO_FORMATS:
        return 0
    for r in entry["format_stats"]:
        if r["format"] == fmt and r["median_duration"] > 0:
            return int(round(r["median_duration"]))
    return 30 if fmt == "Reels/Short" else 240


def formats_present(entry: dict) -> list:
    return [r["format"] for r in entry["format_stats"] if r["n"] >= 2] or [r["format"] for r in entry["format_stats"]]


def hour_curve(entry: dict, base: dict) -> pd.DataFrame:
    rows = [dict(base, publish_hour=h) for h in range(24)]
    return pd.DataFrame({"jam": range(24), "estimasi": np.expm1(predict_log(entry, rows))})


def recommend_changes(entry: dict, base: dict, min_gain_pct: float = 2.0, top_n: int = 5) -> dict:
    base_value = float(np.expm1(predict_log(entry, [base])[0]))
    limits, fmt = entry["limits"], base["format"]
    factors: dict = {}
    factors["Jam publikasi"] = [(f"{h:02d}:00", dict(base, publish_hour=h)) for h in range(24) if h != base["publish_hour"]]
    factors["Hari tayang"] = [
        (DAY_NAMES[d], dict(base, publish_day=d, is_weekend=int(d >= 5)))
        for d in range(7)
        if d != base["publish_day"]
    ]
    factors["Jumlah hashtag"] = [
        (str(h), dict(base, hashtag_count=h))
        for h in range(0, limits["hashtag_max"] + 1)
        if h != base["hashtag_count"]
    ]
    factors["Panjang caption"] = [
        (f"{L} karakter", dict(base, caption_length=L))
        for L in range(20, limits["caption_max"] + 1, 20)
        if abs(L - base["caption_length"]) >= 10
    ]
    factors["Tanda tanya pada caption"] = [
        ("Ya" if not base["has_question"] else "Tidak", dict(base, has_question=1 - base["has_question"]))
    ]
    factors["Angka pada caption"] = [
        ("Ya" if not base["has_number"] else "Tidak", dict(base, has_number=1 - base["has_number"]))
    ]
    factors["Format konten"] = [
        (f, dict(base, format=f, duration_sec=typical_duration(entry, f)))
        for f in formats_present(entry)
        if f != fmt
    ]
    if fmt in etl.VIDEO_FORMATS:
        rec = [r for r in entry["format_stats"] if r["format"] == fmt]
        if rec and rec[0]["p90_duration"] > rec[0]["p10_duration"]:
            grid = np.unique(np.round(np.linspace(rec[0]["p10_duration"], rec[0]["p90_duration"], 10)).astype(int))
            factors["Durasi video"] = [
                (f"{int(s)} detik", dict(base, duration_sec=int(s)))
                for s in grid
                if abs(int(s) - base["duration_sec"]) >= 3
            ]
    flat, owners = [], []
    for name, opts in factors.items():
        for label, row in opts:
            flat.append(row)
            owners.append((name, label))
    preds = predict_log(entry, flat) if flat else np.array([])
    best: dict = {}
    for (name, label), row, pl in zip(owners, flat, preds):
        if name not in best or pl > best[name][0]:
            best[name] = (float(pl), label, row)
    current = {
        "Jam publikasi": f"{int(round(base['publish_hour'])):02d}:00",
        "Hari tayang": DAY_NAMES[int(round(base["publish_day"]))],
        "Jumlah hashtag": str(int(round(base["hashtag_count"]))),
        "Panjang caption": f"{int(round(base['caption_length']))} karakter",
        "Tanda tanya pada caption": "Ya" if int(round(base["has_question"])) else "Tidak",
        "Angka pada caption": "Ya" if int(round(base["has_number"])) else "Tidak",
        "Format konten": fmt,
        "Durasi video": f"{int(round(base['duration_sec']))} detik",
    }
    items = []
    for name, (pl, label, row) in best.items():
        gain = (np.expm1(pl) / base_value - 1.0) * 100.0 if base_value > 0 else 0.0
        if gain >= min_gain_pct:
            items.append({
                "faktor": name,
                "saat_ini": current[name],
                "usulan": label,
                "estimasi": float(np.expm1(pl)),
                "gain_pct": float(gain),
                "_row": row,
            })
    items.sort(key=lambda r: r["gain_pct"], reverse=True)
    items = items[:top_n]
    combined = None
    if items:
        combo = dict(base)
        has_format = any(i["faktor"] == "Format konten" for i in items)
        for i in items:
            if i["faktor"] == "Durasi video" and has_format:
                continue
            for k in base:
                if i["_row"][k] != base[k]:
                    combo[k] = i["_row"][k]
        combined = float(np.expm1(predict_log(entry, [combo])[0]))
    for i in items:
        i.pop("_row", None)
    return {
        "base_value": base_value,
        "items": items,
        "combined": combined,
        "combined_gain_pct": (combined / base_value - 1.0) * 100.0 if combined and base_value > 0 else None,
    }


# ---------------------------------------------------------------------------
# Cross-Platform Standardized Clustering & PCA
# ---------------------------------------------------------------------------
def _cluster_mask(df: pd.DataFrame) -> pd.Series:
    return df["zscore"].notna() & df["engagement_rate"].notna()


def _cluster_input(df: pd.DataFrame, dur_fill: float) -> pd.DataFrame:
    X = pd.DataFrame({
        "log_duration": np.log1p(df["duration_feat"].astype(float).fillna(dur_fill).to_numpy()),
        "caption_length": df["caption_length"].astype(float).to_numpy(),
        "hashtag_count": df["hashtag_count"].astype(float).to_numpy(),
        "zscore": df["zscore"].astype(float).to_numpy(),
        "engagement_rate": df["engagement_rate"].astype(float).to_numpy(),
    })
    return X[CLUSTER_FEATURES]


def _scale_per_platform(df: pd.DataFrame, clu: dict) -> np.ndarray:
    X = _cluster_input(df, clu["dur_fill"]).clip(
        lower=pd.Series(clu["clip_low"]), upper=pd.Series(clu["clip_high"]), axis=1
    )
    out = np.zeros((len(df), len(CLUSTER_FEATURES)))
    plats = df["platform"].to_numpy()
    for p in np.unique(plats):
        mask = plats == p
        scaler = clu["scalers"].get(p, clu["scaler_global"])
        out[mask] = scaler.transform(X.loc[mask].to_numpy())
    return out * np.array([CLUSTER_WEIGHTS[c] for c in CLUSTER_FEATURES])


def name_segments(centers: np.ndarray, df: Optional[pd.DataFrame] = None, labels=None) -> dict:
    ir, ie = CLUSTER_FEATURES.index("zscore"), CLUSTER_FEATURES.index("engagement_rate")
    names = {}
    for k, c in enumerate(centers):
        zr, ze = c[ir], c[ie]
        if zr > 0.25 and ze > 0.25:
            name = "High Engagement"
        elif zr > 0.25:
            name = "High Reach Low Interaction" if ze < -0.25 else "High Reach Moderate Interaction"
        elif ze > 0.5:
            name = "Low Reach High Interaction"
        elif zr < -0.25 and ze < -0.25:
            name = "Low Performance"
        else:
            name = "Moderate Performance"
        names[k] = name
    groups: dict = {}
    for k, v in names.items():
        groups.setdefault(v, []).append(k)
    for base, ks in groups.items():
        if len(ks) < 2 or df is None or labels is None:
            continue
        for k in ks:
            dom = df.loc[np.asarray(labels) == k, "format_model"].value_counts()
            if len(dom):
                names[k] = f"{base} - {dom.index[0]}"
    seen: dict = {}
    for v in names.values():
        seen[v] = seen.get(v, 0) + 1
    used: dict = {}
    final: dict = {}
    for k in sorted(names):
        v = names[k]
        if seen[v] > 1:
            used[v] = used.get(v, 0) + 1
            v = f"{v} ({chr(64 + used[v])})"
        final[int(k)] = v
    return final


def train_clustering(df: pd.DataFrame) -> dict:
    mask = _cluster_mask(df)
    sub = df.loc[mask].reset_index(drop=True)
    n_complete = int(len(sub))
    if n_complete < MIN_ROWS_CLUSTER:
        return {"status": "insufficient", "n": n_complete, "n_total": int(len(df)), "min_required": MIN_ROWS_CLUSTER}
    pos = sub.loc[sub["duration_feat"] > 0, "duration_feat"]
    dur_fill = float(pos.median()) if len(pos) else 0.0
    raw = _cluster_input(sub, dur_fill)
    clip_low, clip_high = raw.quantile(0.01).to_dict(), raw.quantile(0.99).to_dict()
    clu: dict = {"dur_fill": dur_fill, "clip_low": clip_low, "clip_high": clip_high, "scalers": {}}
    Xc = raw.clip(lower=pd.Series(clip_low), upper=pd.Series(clip_high), axis=1)
    clu["scaler_global"] = StandardScaler().fit(Xc.to_numpy())
    for p, g in sub.groupby("platform"):
        if len(g) >= 5:
            clu["scalers"][p] = StandardScaler().fit(Xc.loc[g.index].to_numpy())
    X = _scale_per_platform(sub, clu)
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X)
    sil, models = {}, {}
    for k in range(3, 6):
        if k >= n_complete:
            break
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        if len(set(km.labels_)) > 1:
            sil[k] = float(silhouette_score(X, km.labels_))
            models[k] = km
    if not sil:
        return {
            "status": "insufficient",
            "n": n_complete,
            "n_total": int(len(df)),
            "min_required": MIN_ROWS_CLUSTER,
            "reason": "Klaster tidak dapat dibentuk dari data yang ada.",
        }
    best_k = max(sil, key=sil.get)
    km = models[best_k]
    clu.update({
        "status": "ok",
        "n": n_complete,
        "n_total": int(len(df)),
        "pca": pca,
        "kmeans": km,
        "k": int(best_k),
        "silhouette": sil[best_k],
        "silhouette_by_k": sil,
        "segment_names": name_segments(km.cluster_centers_, sub, km.labels_),
        "explained_variance": [float(v) for v in pca.explained_variance_ratio_],
        "features": CLUSTER_FEATURES,
        "weights": CLUSTER_WEIGHTS,
        "centers_scaled": km.cluster_centers_.tolist(),
    })
    return clu


def assign_clusters(df: pd.DataFrame, clu: dict) -> tuple[pd.DataFrame, int]:
    mask = _cluster_mask(df) if len(df) else pd.Series([], dtype=bool)
    sub = df.loc[mask].reset_index(drop=True)
    excluded = int(len(df) - len(sub))
    if sub.empty:
        return (
            sub.assign(
                cluster=pd.Series(dtype=int),
                segment=pd.Series(dtype=object),
                pc1=pd.Series(dtype=float),
                pc2=pd.Series(dtype=float),
            ),
            excluded,
        )
    X = _scale_per_platform(sub, clu)
    labels = clu["kmeans"].predict(X)
    pcs = clu["pca"].transform(X)
    sub["cluster"] = labels.astype(int)
    sub["segment"] = [clu["segment_names"][int(k)] for k in labels]
    sub["pc1"], sub["pc2"] = pcs[:, 0], pcs[:, 1]
    return sub, excluded


CLUSTER_DISPLAY = [
    ("duration_feat", "durasi video"),
    ("caption_length", "panjang caption"),
    ("hashtag_count", "jumlah hashtag"),
    ("zscore", "skor performa terstandarisasi"),
    ("engagement_rate", "engagement rate"),
]


def cluster_profile(assigned: pd.DataFrame) -> pd.DataFrame:
    g = assigned.groupby("segment")
    prof = g.agg(
        n_konten=("content_id", "size"),
        z_median=("zscore", "median"),
        er_median=("engagement_rate", "median"),
        er_mean=("engagement_rate", "mean"),
        durasi_median=("duration_feat", "median"),
        caption_median=("caption_length", "median"),
        hashtag_median=("hashtag_count", "median"),
    ).reset_index()
    prof["porsi_pct"] = prof["n_konten"] / prof["n_konten"].sum() * 100.0
    prof["format_dominan"] = prof["segment"].map(g["format_model"].agg(lambda s: s.value_counts().index[0]))
    prof["platform_dominan"] = prof["segment"].map(g["platform"].agg(lambda s: s.value_counts().index[0]))
    return prof.sort_values("z_median", ascending=False).reset_index(drop=True)


def explain_clusters(assigned: pd.DataFrame, min_effect: float = 0.3) -> list:
    out = []
    for seg, g in assigned.groupby("segment"):
        diffs = []
        for col, label in CLUSTER_DISPLAY:
            sd = float(assigned[col].std(ddof=0))
            overall, med = float(assigned[col].median()), float(g[col].median())
            effect = (med - overall) / sd if sd > 0 else 0.0
            diffs.append({
                "feature": col,
                "label": label,
                "segment_median": med,
                "overall_median": overall,
                "effect": float(effect),
            })
        top = [d for d in sorted(diffs, key=lambda d: abs(d["effect"]), reverse=True) if abs(d["effect"]) >= min_effect][:3]
        fmt = g["format_model"].value_counts(normalize=True)
        plat = g["platform"].value_counts(normalize=True)
        out.append({
            "segment": seg,
            "n": int(len(g)),
            "share": float(len(g) / len(assigned) * 100),
            "distinguishing": top,
            "dominant_format": str(fmt.index[0]),
            "dominant_format_pct": float(fmt.iloc[0] * 100),
            "dominant_platform": str(plat.index[0]),
            "dominant_platform_pct": float(plat.iloc[0] * 100),
        })
    return sorted(out, key=lambda r: r["n"], reverse=True)


# ---------------------------------------------------------------------------
# Hashtag Co-occurrence Network Topology
# ---------------------------------------------------------------------------
def build_hashtag_network(df: pd.DataFrame, max_nodes: int = 35, min_freq: int = 2) -> dict:
    tag_freq: Counter = Counter()
    tag_views: dict[str, list] = {}
    tag_er: dict[str, list] = {}
    tag_plats: dict[str, set] = {}
    edge_weights: Counter = Counter()

    for _, row in df.iterrows():
        raw = str(row.get("hashtags", "") or "")
        tags = sorted(set(t.strip().lower() for t in raw.split(",") if t.strip() and len(t.strip()) > 1))
        if not tags:
            continue
        v = row.get("primary_value")
        er = row.get("engagement_rate")
        plat = str(row.get("platform", ""))
        for t in tags:
            tag_freq[t] += 1
            tag_plats.setdefault(t, set()).add(plat)
            if pd.notna(v):
                tag_views.setdefault(t, []).append(float(v))
            if pd.notna(er):
                tag_er.setdefault(t, []).append(float(er))
        for u, w in combinations(tags, 2):
            edge_weights[(u, w)] += 1

    valid_tags = {t for t, c in tag_freq.items() if c >= min_freq}
    if len(valid_tags) < 3:
        return {"status": "insufficient", "n_tags": len(valid_tags)}

    top_tags = [t for t, _ in tag_freq.most_common(max_nodes) if t in valid_tags]
    top_set = set(top_tags)
    G = nx.Graph()
    for t in top_tags:
        G.add_node(
            t,
            freq=tag_freq[t],
            median_views=float(np.median(tag_views.get(t, [0.0]))),
            median_er=float(np.median(tag_er.get(t, [0.0]))),
            platforms="+".join(sorted(tag_plats.get(t, set()))),
        )
    for (u, w), wt in edge_weights.items():
        if u in top_set and w in top_set and wt >= 1:
            G.add_edge(u, w, weight=wt)

    if G.number_of_edges() == 0:
        return {"status": "insufficient", "n_tags": len(top_tags)}

    deg_cent = nx.degree_centrality(G)
    btw_cent = nx.betweenness_centrality(G, weight="weight")
    pos = nx.spring_layout(G, k=0.65, iterations=60, seed=RANDOM_STATE)

    node_rows = []
    for n in G.nodes():
        node_rows.append({
            "hashtag": f"#{n}",
            "frekuensi": G.nodes[n]["freq"],
            "median_views": G.nodes[n]["median_views"],
            "median_er": G.nodes[n]["median_er"],
            "platform": G.nodes[n]["platforms"],
            "degree_centrality": round(deg_cent.get(n, 0.0), 3),
            "betweenness": round(btw_cent.get(n, 0.0), 3),
        })
    df_nodes = pd.DataFrame(node_rows).sort_values(["frekuensi", "degree_centrality"], ascending=False).reset_index(drop=True)
    return {"status": "ok", "graph": G, "pos": pos, "nodes_df": df_nodes}


# ---------------------------------------------------------------------------
# Indonesian Lexicon Sentiment, TF-IDF Keywords, & NMF Topic Modeling
# ---------------------------------------------------------------------------
POSITIVE = {
    "bagus": 1, "mantap": 1.5, "keren": 1, "suka": 1, "recommended": 1.5, "enak": 1, "lezat": 1.5,
    "puas": 1, "memuaskan": 1.5, "cepat": 1, "rapi": 1, "ramah": 1, "murah": 0.5, "terjangkau": 1,
    "cantik": 1, "nyaman": 1, "premium": 1, "sukses": 1, "laris": 1, "bermanfaat": 1, "berkualitas": 1.5,
    "worth": 1, "terbaik": 1.5, "juara": 1.5, "halus": 0.5, "wangi": 1, "awet": 1, "bangga": 1,
    "senang": 1, "cocok": 1, "lengkap": 0.5, "aman": 0.5, "responsif": 1, "fast": 1, "sesuai": 0.5,
    "terimakasih": 0.5, "top": 1, "istimewa": 1.5, "original": 0.5, "membantu": 1, "semangat": 1,
    "hebat": 1.5, "inspiratif": 1.5, "informatif": 1.5, "jelas": 1, "cakep": 1, "gacor": 1.5,
}
NEGATIVE = {
    "kecewa": -1.5, "mengecewakan": -2, "mahal": -1, "lama": -1, "lambat": -1.5, "jelek": -1.5,
    "rusak": -1.5, "buruk": -1.5, "parah": -1.5, "zonk": -2, "penipu": -2, "tipu": -2, "bohong": -1.5,
    "lelet": -1.5, "cacat": -1.5, "basi": -1.5, "hambar": -1, "kotor": -1, "bau": -1, "telat": -1,
    "menyesal": -1.5, "rugi": -1.5, "ribet": -1, "susah": -1, "sulit": -1, "ancur": -1.5, "murahan": -1,
    "biasa": -0.5, "menurun": -1, "komplain": -1, "macet": -1, "banjir": -1, "sedih": -1, "kasihan": -1,
    "hoax": -2, "hoaks": -2, "palsu": -1.5,
}
LEXICON = {**POSITIVE, **NEGATIVE}
NEGATORS = {"tidak", "tak", "bukan", "belum", "gak", "kurang"}
INTENSIFIERS = {"banget", "sekali", "sangat", "amat"}
SLANG = {
    "bgt": "banget", "bngt": "banget", "gk": "gak", "ga": "gak", "nggak": "gak", "ngga": "gak",
    "enggak": "gak", "tdk": "tidak", "yg": "yang", "dgn": "dengan", "utk": "untuk", "krn": "karena",
    "makasih": "terimakasih", "trims": "terimakasih", "thx": "terimakasih", "recomended": "recommended",
    "rekomen": "recommended", "rekomended": "recommended", "rekomendasi": "recommended",
}
_KEEP_NYA = {"punya", "tanya", "ditanya", "bertanya", "menanya", "hanya"}
ID_STOPWORDS = sorted({
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada", "adalah", "saya", "aku", "kak",
    "kakak", "min", "admin", "juga", "sudah", "udah", "akan", "bisa", "ada", "apa", "atau", "karena", "jadi",
    "kalau", "kalo", "sih", "dong", "deh", "nih", "ya", "yah", "lah", "kok", "lagi", "mau", "saja", "aja",
    "sama", "para", "oleh", "tapi", "namun", "dalam", "agar", "supaya", "sebagai", "setiap", "tersebut",
    "hanya", "lebih", "masih", "dapat", "harus", "ingin", "mohon", "tolong", "banyak", "semua", "kami",
    "kita", "kamu", "anda", "dia", "mereka", "saat", "ketika", "hari", "pas", "lalu", "terus", "trus", "tahu",
    "mas", "mba", "mbak", "bang", "gan", "sis", "bro", "terimakasih", "terima", "kasih", "banget", "sangat",
    "sekali", "dibanding", "selain", "sejenis", "bagaimana", "berapa", "dimana", "mana", "ketik", "surabaya",
})


def normalize_text(text: str) -> str:
    tokens = []
    for tok in re.findall(r"[a-z]+", str(text).lower()):
        tok = SLANG.get(tok, tok)
        if tok.endswith("nya") and len(tok) > 5 and tok not in _KEEP_NYA:
            tok = tok[:-3]
        tokens.append(tok)
    return " ".join(tokens)


def sentiment_score(text: str) -> float:
    tokens = normalize_text(text).split()
    total = 0.0
    for i, tok in enumerate(tokens):
        base = LEXICON.get(tok)
        if base is None:
            continue
        score = float(base)
        if (i + 1 < len(tokens) and tokens[i + 1] in INTENSIFIERS) or (i > 0 and tokens[i - 1] in INTENSIFIERS):
            score *= 1.5
        if any(t in NEGATORS for t in tokens[max(0, i - 2):i]):
            score *= -1.0
        total += score
    return total


def score_comments(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if out.empty:
        out["sentiment_score"], out["sentiment"] = [], []
        return out
    out["sentiment_score"] = out["comment_text"].map(sentiment_score)
    out["sentiment"] = np.where(
        out["sentiment_score"] > 0.25,
        "Positif",
        np.where(out["sentiment_score"] < -0.25, "Negatif", "Netral"),
    )
    return out


def extract_keywords(texts, top_n: int = 15):
    docs = [normalize_text(t) for t in texts]
    docs = [d for d in docs if d.strip()]
    if len(docs) < MIN_COMMENTS_KEYWORDS:
        return []
    vec = TfidfVectorizer(
        stop_words=ID_STOPWORDS,
        ngram_range=(1, 2),
        min_df=2 if len(docs) >= 20 else 1,
        max_features=800,
        token_pattern=r"(?u)\b[a-z]{3,}\b",
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X = vec.fit_transform(docs)
    except ValueError:
        return []
    scores = np.asarray(X.mean(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    order = np.argsort(scores)[::-1]
    return [(str(terms[i]), float(scores[i])) for i in order if terms[i] not in NEGATORS][:top_n]


def valid_comment_mask(texts) -> np.ndarray:
    stop = set(ID_STOPWORDS)
    result = []
    for t in texts:
        toks = [w for w in re.findall(r"[a-z]{3,}", normalize_text(t)) if w not in stop]
        result.append(len(toks) >= 1)
    return np.array(result, dtype=bool)


def nmf_topics(texts, n_topics: int = 4, top_words: int = 8) -> dict:
    """Topic modeling NMF otomatis dinonaktifkan jika jumlah komentar valid < MIN_COMMENTS_TOPIC (15)."""
    docs = [normalize_text(t) for t in texts]
    keep = valid_comment_mask(docs)
    docs = [d for d, k in zip(docs, keep) if k]
    n_docs = len(docs)
    if n_docs < MIN_COMMENTS_TOPIC:
        return {"status": "insufficient", "n": n_docs, "min_required": MIN_COMMENTS_TOPIC}
    big = n_docs >= 30
    vec = TfidfVectorizer(
        stop_words=ID_STOPWORDS,
        ngram_range=(1, 2),
        min_df=2 if big else 1,
        max_df=0.9 if big else 1.0,
        token_pattern=r"(?u)\b[a-z]{3,}\b",
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X = vec.fit_transform(docs)
    except ValueError:
        return {
            "status": "insufficient",
            "n": n_docs,
            "min_required": MIN_COMMENTS_TOPIC,
            "reason": "Kosakata tidak cukup setelah penyaringan.",
        }
    k = int(min(n_topics, X.shape[0] - 1, X.shape[1]))
    if k < 2:
        return {
            "status": "insufficient",
            "n": n_docs,
            "min_required": MIN_COMMENTS_TOPIC,
            "reason": "Kosakata terlalu sedikit untuk membentuk minimal dua topik.",
        }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = NMF(n_components=k, init="nndsvda", random_state=RANDOM_STATE, max_iter=600)
        W = model.fit_transform(X)
    terms = vec.get_feature_names_out()
    dominant = np.where(W.sum(axis=1) > 0, W.argmax(axis=1), -1)
    topics = []
    for i, comp in enumerate(model.components_):
        idx = np.argsort(comp)[::-1][:top_words]
        n_i = int((dominant == i).sum())
        topics.append({
            "topic": i + 1,
            "terms": [str(terms[j]) for j in idx],
            "n_docs": n_i,
            "share": float(n_i / n_docs * 100),
        })
    return {
        "status": "ok",
        "n": n_docs,
        "k": k,
        "topics": topics,
        "reconstruction_error": float(model.reconstruction_err_),
    }


# ---------------------------------------------------------------------------
# Bundle Persistence & Orchestration
# ---------------------------------------------------------------------------
def env_versions() -> dict:
    return {
        "python": sys.version.split()[0],
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "xgboost_available": XGBRegressor is not None,
        "os": _platform.system(),
    }


def save_bundle(bundle: dict, path: Optional[Path] = None) -> Path:
    path = Path(path) if path else BUNDLE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def load_bundle(path: Optional[Path] = None) -> Optional[dict]:
    path = Path(path) if path else BUNDLE_PATH
    if not path.exists():
        return None
    bundle = joblib.load(path)
    if bundle.get("version") != BUNDLE_VERSION:
        return None
    return bundle


def delete_bundle(path: Optional[Path] = None) -> None:
    path = Path(path) if path else BUNDLE_PATH
    if path.exists():
        path.unlink()


def bundle_version(path: Optional[Path] = None) -> tuple:
    path = Path(path) if path else BUNDLE_PATH
    if not path.exists():
        return (0, 0)
    st = path.stat()
    return (st.st_mtime_ns, st.st_size)


def data_readiness(contents: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p in etl.PLATFORMS:
        g = contents[contents["platform"] == p] if len(contents) else contents
        row = {"platform": p, "konten": int(len(g))}
        for m in etl.METRIC_COLS:
            row[m] = int(g[m].notna().sum()) if len(g) else 0
        rows.append(row)
    return pd.DataFrame(rows)


def train_all(db_path: Optional[Path] = None, bundle_path: Optional[Path] = None, verbose: bool = False) -> dict:
    contents = etl.load_contents(db_path)
    comments = etl.load_comments(db_path)
    if contents.empty:
        raise ValueError("Database konten kosong. Unggah CSV atau tarik data API terlebih dahulu.")
    models: dict = {p: {} for p in etl.PLATFORMS}
    status: dict = {p: {} for p in etl.PLATFORMS}
    for p in etl.PLATFORMS:
        dfp = contents[contents["platform"] == p]
        for metric in etl.METRIC_COLS:
            n = int(dfp[metric].notna().sum())
            if n == 0:
                status[p][metric] = {"status": "no_data", "n": 0, "min_required": MIN_ROWS_MODEL}
                continue
            res = train_platform_metric(dfp, p, metric)
            status[p][metric] = {"status": res["status"], "n": res["n"], "min_required": MIN_ROWS_MODEL}
            if res["status"] == "ok":
                models[p][metric] = res
    bundle = {
        "version": BUNDLE_VERSION,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "env": env_versions(),
        "n_contents": int(len(contents)),
        "n_comments": int(len(comments)),
        "models": models,
        "status": status,
        "clustering": train_clustering(contents),
    }
    path = save_bundle(bundle, bundle_path)
    if verbose:
        for p in etl.PLATFORMS:
            for m, s in status[p].items():
                if s["status"] == "ok":
                    r = models[p][m]["metrics"]
                    print(
                        f"{p:10s} {m:12s} n={s['n']:4d} {models[p][m]['model_name']:12s} "
                        f"RMSE={r['RMSE']:.3f} R2={r['R2']:.3f} Acc={r['Accuracy'] if r['Accuracy'] is None else round(r['Accuracy'], 3)}"
                    )
                else:
                    print(f"{p:10s} {m:12s} n={s['n']:4d} {s['status']} (minimal {s['min_required']})")
        c = bundle["clustering"]
        print("Klaster:", c["status"], "| n =", c["n"], "| k =", c.get("k"), "| silhouette =", round(c.get("silhouette", 0), 3))
        print("Bundle disimpan:", path)
    return bundle


if __name__ == "__main__":
    try:
        train_all(verbose=True)
    except ValueError as exc:
        print("Pelatihan dilewati:", exc)
