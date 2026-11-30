"""Pipeline ETL Terpadu (Instagram & TikTok): Validasi CSV, SQLite Persistence, & API Connector.

Prinsip Arsitektur:
- Fokus pada Instagram dan TikTok tanpa data sintetis/dummy.
- Pemisahan ketat antara views, reach, dan impressions; nilai tidak tersedia disimpan sebagai NULL (NaN),
  tidak pernah diubah menjadi 0.
- Mendukung unggahan CSV Apify mentah maupun CSV templat standar dengan laporan validasi pra-simpan.
- Mendukung konektor API (Instagram Graph API, TikTok API, Apify Cloud API) dengan kunci dari
  st.secrets, variabel lingkungan, atau input sesi sementara (tidak pernah ditulis ke disk/database).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "social_intel.db"
TEMPLATE_CONTENTS_CSV = DATA_DIR / "template_contents.csv"
TEMPLATE_COMMENTS_CSV = DATA_DIR / "template_comments.csv"

DEFAULT_IG_CSV = DATA_DIR / "dataset_instagram-scraper_2026-11-29_09-47-18-730.csv"
DEFAULT_TT_CSV = DATA_DIR / "dataset_tiktok-scraper_2026-11-29_10-21-39-292.csv"

PLATFORMS = ["Instagram", "TikTok"]
FORMATS = ["Reels/Short", "Carousel", "Single Image", "Long Video", "Text/Link"]
VIDEO_FORMATS = ["Reels/Short", "Long Video"]
UNKNOWN_FORMAT = "Tidak diketahui"
METRIC_COLS = ["views", "reach", "impressions"]
INTERACTION_COLS = ["likes", "comments_count", "shares"]
COUNT_COLS = METRIC_COLS + INTERACTION_COLS

CONTENT_COLUMNS = [
    "content_id", "platform", "account", "published_at", "format", "caption", "hashtags",
    "duration_sec", "views", "reach", "impressions", "likes", "comments_count", "shares",
    "url", "metric_type", "source_type", "ingested_at",
]
COMMENT_COLUMNS = [
    "comment_id", "content_id", "platform", "author_name", "comment_text", "comment_date", "source_type",
]
TEMPLATE_CONTENT_COLUMNS = [
    "content_id", "platform", "published_at", "format", "caption", "hashtags",
    "duration_sec", "views", "reach", "impressions", "likes", "comments_count", "shares",
]
TEMPLATE_COMMENT_COLUMNS = [
    "comment_id", "content_id", "platform", "author_name", "comment_text", "comment_date",
]
FEATURE_COLUMNS = [
    "caption_length", "hashtag_count", "publish_hour", "publish_day", "is_weekend",
    "has_question", "has_number", "format_model", "duration_feat",
]

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS contents (
    content_id     TEXT NOT NULL,
    platform       TEXT NOT NULL,
    account        TEXT,
    published_at   TEXT,
    format         TEXT,
    caption        TEXT,
    hashtags       TEXT,
    duration_sec   REAL,
    views          INTEGER,
    reach          INTEGER,
    impressions    INTEGER,
    likes          INTEGER,
    comments_count INTEGER,
    shares         INTEGER,
    url            TEXT,
    metric_type    TEXT,
    source_type    TEXT,
    ingested_at    TEXT,
    PRIMARY KEY (platform, content_id)
);
CREATE TABLE IF NOT EXISTS comments (
    comment_id   TEXT PRIMARY KEY,
    content_id   TEXT,
    platform     TEXT,
    author_name  TEXT,
    comment_text TEXT,
    comment_date TEXT,
    source_type  TEXT
);
CREATE INDEX IF NOT EXISTS idx_comments_content ON comments (platform, content_id);
"""

CONTENT_ALIASES = {
    "content_id": ["content_id", "id", "post_id", "video_id", "media_id", "shortcode", "konten_id", "id_konten"],
    "platform": ["platform", "channel", "sumber", "social_media", "media_sosial"],
    "account": ["account", "username", "ownerusername", "authormeta/name", "akun"],
    "published_at": [
        "published_at", "publish_date", "published", "date", "datetime", "timestamp",
        "createtimeiso", "created_at", "created_time", "tanggal", "tanggal_publikasi",
        "waktu_publikasi", "posted_at", "publish_time",
    ],
    "format": [
        "format", "content_format", "content_type", "type", "media_type", "jenis",
        "jenis_konten", "format_konten",
    ],
    "caption": ["caption", "title", "text", "description", "judul", "teks", "deskripsi", "message"],
    "hashtags": ["hashtags", "hashtag", "tags", "tagar"],
    "duration_sec": [
        "duration_sec", "duration", "durasi", "durasi_detik", "video_duration",
        "videoduration", "videometa/duration", "length_sec",
    ],
    "views": [
        "views", "view_count", "tayangan", "plays", "video_views", "jumlah_views",
        "videoplaycount", "videoviewcount", "playcount",
    ],
    "reach": ["reach", "jangkauan", "accounts_reached"],
    "impressions": ["impressions", "impresi", "tayangan_total"],
    "likes": ["likes", "like_count", "likescount", "diggcount", "suka", "jumlah_likes"],
    "comments_count": ["comments_count", "comment_count", "commentscount", "commentcount", "komentar", "jumlah_komentar"],
    "shares": ["shares", "share_count", "sharecount", "bagikan", "jumlah_shares"],
    "url": ["url", "webvideourl", "link", "permalink"],
}

COMMENT_ALIASES = {
    "comment_id": ["comment_id", "id", "id_komentar"],
    "content_id": ["content_id", "post_id", "video_id", "media_id", "shortcode", "id_konten"],
    "platform": ["platform", "channel", "social_media"],
    "author_name": ["author_name", "author", "username", "ownerusername", "user", "penulis", "nama"],
    "comment_text": ["comment_text", "comment", "text", "komentar", "isi_komentar", "body", "message"],
    "comment_date": ["comment_date", "date", "timestamp", "created_at", "tanggal", "waktu"],
}

PLATFORM_MAP = {
    "instagram": "Instagram", "ig": "Instagram", "insta": "Instagram",
    "tiktok": "TikTok", "tt": "TikTok", "tik tok": "TikTok",
}

FORMAT_MAP = {
    "reels/short": "Reels/Short", "reel": "Reels/Short", "reels": "Reels/Short", "short": "Reels/Short",
    "shorts": "Reels/Short", "video": "Reels/Short", "clip": "Reels/Short",
    "carousel": "Carousel", "sidecar": "Carousel", "album": "Carousel", "slide": "Carousel", "slideshow": "Carousel",
    "single image": "Single Image", "image": "Single Image", "photo": "Single Image", "gambar": "Single Image",
    "foto": "Single Image", "graphimage": "Single Image",
    "long video": "Long Video", "long_video": "Long Video", "video panjang": "Long Video",
    "text/link": "Text/Link", "text": "Text/Link", "link": "Text/Link", "status": "Text/Link",
}


class SocialAPIError(RuntimeError):
    """Kesalahan terkontrol saat memanggil API media sosial atau scraper."""


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _db_path(db_path: Optional[Path] = None) -> Path:
    return Path(db_path) if db_path else DB_PATH


def _connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = _db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(path))


def init_db(db_path: Optional[Path] = None) -> Path:
    path = _db_path(db_path)
    with closing(_connect(path)) as conn:
        with conn:
            conn.executescript(SCHEMA_SQL)
    return path


def clear_database(db_path: Optional[Path] = None) -> None:
    path = _db_path(db_path)
    init_db(path)
    with closing(_connect(path)) as conn:
        with conn:
            conn.execute("DELETE FROM comments")
            conn.execute("DELETE FROM contents")


def write_templates() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not TEMPLATE_CONTENTS_CSV.exists():
        pd.DataFrame(columns=TEMPLATE_CONTENT_COLUMNS).to_csv(TEMPLATE_CONTENTS_CSV, index=False)
    if not TEMPLATE_COMMENTS_CSV.exists():
        pd.DataFrame(columns=TEMPLATE_COMMENT_COLUMNS).to_csv(TEMPLATE_COMMENTS_CSV, index=False)


def _hash_id(*parts: object) -> str:
    return hashlib.md5("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:12]


def _normalize_platform(val) -> Optional[str]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    s = str(val).strip().lower()
    return PLATFORM_MAP.get(s)


def _normalize_format(val, duration_sec: float = np.nan) -> str:
    if val is not None and not (isinstance(val, float) and math.isnan(val)):
        s = str(val).strip().lower()
        if s in FORMAT_MAP:
            fmt = FORMAT_MAP[s]
            if fmt == "Reels/Short" and pd.notna(duration_sec) and duration_sec > 180:
                return "Long Video"
            return fmt
    if pd.notna(duration_sec) and duration_sec > 0:
        return "Long Video" if duration_sec > 180 else "Reels/Short"
    return UNKNOWN_FORMAT


def _parse_datetime(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce", utc=True)
    return dt.dt.tz_localize(None)


def _to_number_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype(str).str.replace(r"[^\d.\-]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def _parse_duration(val) -> float:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return np.nan
    if ":" in s:
        parts = s.split(":")
        try:
            nums = [float(p) for p in parts]
            if len(nums) == 2:
                return nums[0] * 60 + nums[1]
            if len(nums) == 3:
                return nums[0] * 3600 + nums[1] * 60 + nums[2]
        except ValueError:
            return np.nan
    try:
        return float(re.sub(r"[^\d.]", "", s))
    except ValueError:
        return np.nan


def _clean_hashtags(raw_tags, caption: str) -> str:
    tags = []
    if raw_tags is not None and str(raw_tags).strip().lower() not in ("", "nan", "none", "null"):
        for part in re.split(r"[,;\s#]+", str(raw_tags)):
            clean = re.sub(r"[^\w]", "", part.strip().lower())
            if clean:
                tags.append(clean)
    for m in re.findall(r"#(\w+)", str(caption or "")):
        clean = re.sub(r"[^\w]", "", m.lower())
        if clean:
            tags.append(clean)
    return ",".join(dict.fromkeys(tags))


def _metric_type(v, r, i) -> str:
    present = []
    if pd.notna(v):
        present.append("views")
    if pd.notna(r):
        present.append("reach")
    if pd.notna(i):
        present.append("impressions")
    return "+".join(present) if present else "none"


def _map_columns(df: pd.DataFrame, aliases: dict) -> tuple[pd.DataFrame, dict]:
    norm_lookup = {str(c).strip().lower(): c for c in df.columns}
    mapped = pd.DataFrame(index=df.index)
    mapping = {}
    for target, cand_list in aliases.items():
        for cand in cand_list:
            if cand in norm_lookup:
                orig_col = norm_lookup[cand]
                mapped[target] = df[orig_col]
                mapping[target] = str(orig_col)
                break
    return mapped, mapping


# ---------------------------------------------------------------------------
# Apify Instagram & TikTok Raw Scraper Parsers
# ---------------------------------------------------------------------------
def is_apify_instagram_csv(df: pd.DataFrame) -> bool:
    cols = set(df.columns)
    return ("shortCode" in cols or "videoPlayCount" in cols or "ownerUsername" in cols) and "timestamp" in cols


def is_apify_tiktok_csv(df: pd.DataFrame) -> bool:
    cols = set(df.columns)
    return ("playCount" in cols or "diggCount" in cols or "webVideoUrl" in cols) and "createTimeISO" in cols


def parse_instagram_apify(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mem-parsing ekspor CSV Apify Instagram Scraper menjadi tabel contents dan comments."""
    if df_raw is None or df_raw.empty:
        return pd.DataFrame(columns=CONTENT_COLUMNS), pd.DataFrame(columns=COMMENT_COLUMNS)

    df = df_raw.copy()
    if "error" in df.columns:
        df = df[df["error"].isna()].copy()

    ts = pd.to_datetime(df.get("timestamp"), errors="coerce", utc=True).dt.tz_localize(None)
    hs_cols = [c for c in df.columns if c.startswith("hashtags/")]
    if hs_cols:
        hashtags = df[hs_cols].apply(
            lambda r: ",".join(
                dict.fromkeys(
                    re.sub(r"[^\w]", "", str(v).strip().lstrip("#").lower())
                    for v in r
                    if pd.notna(v) and str(v).strip() and str(v).strip().lower() != "nan"
                )
            ),
            axis=1,
        )
    else:
        hashtags = df.get("caption", pd.Series([""] * len(df))).fillna("").apply(
            lambda c: ",".join(dict.fromkeys(t.lower() for t in re.findall(r"#(\w+)", str(c))))
        )

    raw_type = df.get("type", pd.Series(["Video"] * len(df))).fillna("Video").astype(str)
    fmt = np.where(
        raw_type.str.lower().str.contains("video|reel"),
        "Reels/Short",
        np.where(raw_type.str.lower().str.contains("sidecar|carousel"), "Carousel", "Single Image"),
    )

    views_col = "videoPlayCount" if "videoPlayCount" in df.columns else "videoViewCount"
    views = pd.to_numeric(df.get(views_col), errors="coerce")
    likes = pd.to_numeric(df.get("likesCount"), errors="coerce")
    comments_cnt = pd.to_numeric(df.get("commentsCount"), errors="coerce")
    duration = pd.to_numeric(df.get("videoDuration"), errors="coerce")

    sc = df.get("shortCode", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()
    fallback_id = df.get("id", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()
    content_id = sc.where(sc != "", fallback_id)

    caption = df.get("caption", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()
    owner = df.get("ownerUsername", pd.Series(["ketikmedia"] * len(df))).fillna("ketikmedia").astype(str).str.strip()
    url = df.get("url", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()

    contents = pd.DataFrame({
        "content_id": content_id,
        "platform": "Instagram",
        "account": owner,
        "published_at": ts.dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "format": fmt,
        "caption": caption,
        "hashtags": hashtags,
        "duration_sec": duration,
        "views": views,
        "reach": np.nan,
        "impressions": np.nan,
        "likes": likes,
        "comments_count": comments_cnt,
        "shares": np.nan,
        "url": url,
        "metric_type": "views",
        "source_type": "csv",
        "ingested_at": _now(),
    })
    contents = contents[ts.notna() & contents["views"].notna()].copy()
    contents = contents.drop_duplicates(subset=["platform", "content_id"], keep="last").reset_index(drop=True)

    comment_rows = []
    for i in range(12):
        txt_col = f"latestComments/{i}/text"
        if txt_col not in df.columns:
            continue
        sub = df[df[txt_col].notna()].copy()
        c_ts = pd.to_datetime(sub.get(f"latestComments/{i}/timestamp"), errors="coerce", utc=True).dt.tz_localize(None)
        for idx, row in sub.iterrows():
            txt = str(row[txt_col]).strip()
            if not txt or txt.lower() == "nan":
                continue
            cid_raw = str(row.get(f"latestComments/{i}/id", "")).strip()
            post_sc = str(row.get("shortCode", row.get("id", ""))).strip()
            author = str(row.get(f"latestComments/{i}/ownerUsername", "")).strip()
            dt_val = c_ts.loc[idx]
            comment_rows.append({
                "comment_id": cid_raw if cid_raw and cid_raw.lower() != "nan" else f"IG-{_hash_id(post_sc, i, txt)}",
                "content_id": post_sc,
                "platform": "Instagram",
                "author_name": author if author and author.lower() != "nan" else "Anonymous",
                "comment_text": txt,
                "comment_date": dt_val.strftime("%Y-%m-%dT%H:%M:%S") if pd.notna(dt_val) else None,
                "source_type": "csv",
            })

    comments = pd.DataFrame(comment_rows, columns=COMMENT_COLUMNS) if comment_rows else pd.DataFrame(columns=COMMENT_COLUMNS)
    if not comments.empty:
        comments = comments.drop_duplicates(subset=["comment_id"]).reset_index(drop=True)
    return contents, comments


def parse_tiktok_apify(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Mem-parsing ekspor CSV Apify TikTok Scraper menjadi tabel contents."""
    if df_raw is None or df_raw.empty:
        return pd.DataFrame(columns=CONTENT_COLUMNS)

    df = df_raw.copy()
    if "error" in df.columns:
        df = df[df["error"].isna()].copy()
    if df.empty:
        return pd.DataFrame(columns=CONTENT_COLUMNS)

    ts = pd.to_datetime(df.get("createTimeISO"), errors="coerce", utc=True).dt.tz_localize(None)
    hs_cols = [c for c in df.columns if c.startswith("hashtags/") and c.endswith("/name")]
    if hs_cols:
        hashtags = df[hs_cols].apply(
            lambda r: ",".join(
                dict.fromkeys(
                    re.sub(r"[^\w]", "", str(v).strip().lstrip("#").lower())
                    for v in r
                    if pd.notna(v) and str(v).strip() and str(v).strip().lower() != "nan"
                )
            ),
            axis=1,
        )
    else:
        hashtags = df.get("text", pd.Series([""] * len(df))).fillna("").apply(
            lambda c: ",".join(dict.fromkeys(t.lower() for t in re.findall(r"#(\w+)", str(c))))
        )

    duration = pd.to_numeric(df.get("videoMeta/duration"), errors="coerce")
    is_slide = df.get("isSlideshow", pd.Series([False] * len(df))).fillna(False).astype(bool)
    fmt = np.where(is_slide, "Carousel", np.where(duration > 180, "Long Video", "Reels/Short"))

    views = pd.to_numeric(df.get("playCount"), errors="coerce")
    likes = pd.to_numeric(df.get("diggCount"), errors="coerce")
    comments_cnt = pd.to_numeric(df.get("commentCount"), errors="coerce")
    shares = pd.to_numeric(df.get("shareCount"), errors="coerce")

    content_id = df.get("id", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()
    caption = df.get("text", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()
    owner = df.get("authorMeta/name", pd.Series(["officialketik"] * len(df))).fillna("officialketik").astype(str).str.strip()
    url = df.get("webVideoUrl", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()

    contents = pd.DataFrame({
        "content_id": content_id,
        "platform": "TikTok",
        "account": owner,
        "published_at": ts.dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "format": fmt,
        "caption": caption,
        "hashtags": hashtags,
        "duration_sec": duration,
        "views": views,
        "reach": np.nan,
        "impressions": np.nan,
        "likes": likes,
        "comments_count": comments_cnt,
        "shares": shares,
        "url": url,
        "metric_type": "views",
        "source_type": "csv",
        "ingested_at": _now(),
    })
    contents = contents[ts.notna() & contents["views"].notna()].copy()
    contents = contents.drop_duplicates(subset=["platform", "content_id"], keep="last").reset_index(drop=True)
    return contents


# ---------------------------------------------------------------------------
# Generic CSV Preparation & Pre-Save Validation Diagnostics
# ---------------------------------------------------------------------------
def _empty_contents() -> pd.DataFrame:
    return pd.DataFrame(columns=CONTENT_COLUMNS)


def _prepare_contents(
    df: pd.DataFrame, source_type: str = "csv", default_platform: Optional[str] = None
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Mengembalikan (clean_contents, extracted_comments_if_apify, diagnostic_report)."""
    diag: dict = {
        "kind": "contents",
        "parser_mode": "template_or_generic",
        "rows_raw": 0 if df is None else int(len(df)),
        "columns_raw": [] if df is None else [str(c) for c in df.columns],
        "mapping": {},
        "unmapped_columns": [],
        "missing_required_columns": [],
        "rows_invalid_date": 0,
        "rows_invalid_platform": 0,
        "rows_without_metric": 0,
        "duplicates_in_file": 0,
        "rows_valid": 0,
        "extracted_comments": 0,
        "null_pct": {},
        "platform_distribution": {},
        "messages": [],
    }
    empty_m = pd.DataFrame(columns=COMMENT_COLUMNS)
    if df is None or len(df) == 0:
        diag["missing_required_columns"] = ["(file kosong)"]
        diag["messages"].append("File tidak memiliki baris data.")
        return _empty_contents(), empty_m, diag

    # Auto-detect raw Apify exports
    if is_apify_instagram_csv(df):
        diag["parser_mode"] = "apify_instagram"
        clean_c, clean_m = parse_instagram_apify(df)
        clean_c["source_type"] = source_type
        clean_m["source_type"] = source_type
        diag["rows_valid"] = int(len(clean_c))
        diag["extracted_comments"] = int(len(clean_m))
        diag["duplicates_in_file"] = max(0, int(len(df)) - int(len(clean_c)))
        if len(clean_c):
            diag["null_pct"] = {c: float(clean_c[c].isna().mean() * 100) for c in COUNT_COLS + ["duration_sec", "format"]}
            diag["platform_distribution"] = {"Instagram": int(len(clean_c))}
        diag["messages"].append(
            f"Terdeteksi format ekspor Apify Instagram Scraper ({len(clean_c)} konten & {len(clean_m)} komentar tersemat)."
        )
        return clean_c, clean_m, diag

    if is_apify_tiktok_csv(df):
        diag["parser_mode"] = "apify_tiktok"
        clean_c = parse_tiktok_apify(df)
        clean_c["source_type"] = source_type
        diag["rows_valid"] = int(len(clean_c))
        diag["duplicates_in_file"] = max(0, int(len(df)) - int(len(clean_c)))
        if len(clean_c):
            diag["null_pct"] = {c: float(clean_c[c].isna().mean() * 100) for c in COUNT_COLS + ["duration_sec", "format"]}
            diag["platform_distribution"] = {"TikTok": int(len(clean_c))}
        diag["messages"].append(f"Terdeteksi format ekspor Apify TikTok Scraper ({len(clean_c)} video/slideshow).")
        return clean_c, empty_m, diag

    # Generic / Template CSV mapping
    mapped, mapping = _map_columns(df, CONTENT_ALIASES)
    diag["mapping"] = mapping
    diag["unmapped_columns"] = [str(c) for c in df.columns if str(c) not in mapping.values()]
    missing = []
    if "published_at" not in mapped.columns:
        missing.append("published_at")
    if "platform" not in mapped.columns and not default_platform:
        missing.append("platform (Instagram atau TikTok)")
    if not any(c in mapped.columns for c in METRIC_COLS):
        missing.append("views, reach, atau impressions (minimal salah satu)")
    if missing:
        diag["missing_required_columns"] = missing
        diag["messages"].append("Kolom wajib tidak ditemukan: " + "; ".join(missing) + ".")
        return _empty_contents(), empty_m, diag

    n = len(mapped)
    out = pd.DataFrame(index=mapped.index)
    if "platform" in mapped.columns:
        out["platform"] = mapped["platform"].map(_normalize_platform)
    else:
        out["platform"] = _normalize_platform(default_platform)

    out["account"] = (
        mapped["account"].fillna("").astype(str).str.strip()
        if "account" in mapped.columns
        else np.where(out["platform"] == "TikTok", "officialketik", "ketikmedia")
    )
    out["published_dt"] = _parse_datetime(mapped["published_at"])
    for col in COUNT_COLS:
        if col in mapped.columns:
            vals = _to_number_series(mapped[col])
            out[col] = vals.where(vals >= 0)
        else:
            out[col] = np.nan
    out["duration_sec"] = (
        mapped["duration_sec"].map(_parse_duration).astype(float)
        if "duration_sec" in mapped.columns
        else np.nan
    )
    out["duration_sec"] = out["duration_sec"].where(out["duration_sec"] >= 0)
    out["caption"] = mapped["caption"].fillna("").astype(str).str.strip() if "caption" in mapped.columns else ""
    fmt_src = mapped["format"] if "format" in mapped.columns else pd.Series([None] * n)
    out["format"] = [_normalize_format(f, d) for f, d in zip(fmt_src, out["duration_sec"])]
    hs = mapped["hashtags"] if "hashtags" in mapped.columns else pd.Series([""] * n)
    out["hashtags"] = [_clean_hashtags(h, c) for h, c in zip(hs, out["caption"])]
    out["url"] = mapped["url"].fillna("").astype(str).str.strip() if "url" in mapped.columns else ""

    bad_platform = out["platform"].isna()
    bad_date = out["published_dt"].isna()
    no_metric = out[METRIC_COLS].isna().all(axis=1)
    diag["rows_invalid_platform"] = int(bad_platform.sum())
    diag["rows_invalid_date"] = int((bad_date & ~bad_platform).sum())
    diag["rows_without_metric"] = int((no_metric & ~bad_platform & ~bad_date).sum())
    out = out.loc[~(bad_platform | bad_date | no_metric)].copy()

    out["published_at"] = out["published_dt"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    out["metric_type"] = [_metric_type(a, b, c) for a, b, c in zip(out["views"], out["reach"], out["impressions"])]
    if "content_id" in mapped.columns:
        raw_id = mapped["content_id"].loc[out.index].astype(str).str.strip()
    else:
        raw_id = pd.Series([""] * len(out), index=out.index)
    generated = pd.Series(
        [_hash_id(p, t, c) for p, t, c in zip(out["platform"], out["published_at"], out["caption"])],
        index=out.index,
    )
    out["content_id"] = raw_id.where(~raw_id.str.lower().isin(["", "nan", "none", "null"]), generated)
    out["source_type"] = source_type
    out["ingested_at"] = _now()
    out = out[CONTENT_COLUMNS]
    before = len(out)
    out = out.drop_duplicates(subset=["platform", "content_id"], keep="last").reset_index(drop=True)
    diag["duplicates_in_file"] = before - len(out)
    diag["rows_valid"] = int(len(out))
    if len(out):
        diag["null_pct"] = {c: float(out[c].isna().mean() * 100) for c in COUNT_COLS + ["duration_sec", "format"]}
        diag["platform_distribution"] = {k: int(v) for k, v in out["platform"].value_counts().items()}
    for key, label in (
        ("rows_invalid_platform", "platform bukan Instagram/TikTok"),
        ("rows_invalid_date", "format tanggal tidak valid"),
        ("rows_without_metric", "tanpa views/reach/impressions"),
    ):
        if diag[key]:
            diag["messages"].append(f"{diag[key]} baris dilewati: {label}.")
    return out, empty_m, diag


def _prepare_comments(
    df: Optional[pd.DataFrame],
    lookup: Optional[dict] = None,
    source_type: str = "csv",
    default_platform: Optional[str] = None,
) -> tuple[pd.DataFrame, dict]:
    diag: dict = {
        "kind": "comments",
        "rows_raw": 0 if df is None else int(len(df)),
        "columns_raw": [] if df is None else [str(c) for c in df.columns],
        "mapping": {},
        "unmapped_columns": [],
        "missing_required_columns": [],
        "rows_empty_text": 0,
        "rows_invalid_date": 0,
        "duplicates_in_file": 0,
        "rows_valid": 0,
        "null_pct": {},
        "platform_distribution": {},
        "messages": [],
    }
    empty = pd.DataFrame(columns=COMMENT_COLUMNS)
    if df is None or len(df) == 0:
        diag["missing_required_columns"] = ["(file kosong)"]
        diag["messages"].append("File komentar tidak memiliki baris data.")
        return empty, diag
    mapped, mapping = _map_columns(df, COMMENT_ALIASES)
    diag["mapping"] = mapping
    diag["unmapped_columns"] = [str(c) for c in df.columns if str(c) not in mapping.values()]
    if "comment_text" not in mapped.columns:
        diag["missing_required_columns"] = ["comment_text (atau comment, komentar)"]
        diag["messages"].append("Kolom teks komentar tidak ditemukan.")
        return empty, diag

    lookup = lookup or {}
    out = pd.DataFrame(index=mapped.index)
    out["comment_text"] = mapped["comment_text"].fillna("").astype(str).str.strip()
    out["content_id"] = mapped["content_id"].fillna("").astype(str).str.strip() if "content_id" in mapped.columns else ""
    if "platform" in mapped.columns:
        out["platform"] = mapped["platform"].map(_normalize_platform)
    else:
        norm_def = _normalize_platform(default_platform)
        out["platform"] = [lookup.get(c) or norm_def for c in out["content_id"]]
    out["author_name"] = (
        mapped["author_name"].where(mapped["author_name"].notna(), None)
        if "author_name" in mapped.columns
        else None
    )
    if "comment_date" in mapped.columns:
        dt = _parse_datetime(mapped["comment_date"])
        diag["rows_invalid_date"] = int((dt.isna() & mapped["comment_date"].notna()).sum())
        out["comment_date"] = dt.dt.strftime("%Y-%m-%dT%H:%M:%S").where(dt.notna(), None)
    else:
        out["comment_date"] = None

    empty_text = out["comment_text"].str.len() == 0
    diag["rows_empty_text"] = int(empty_text.sum())
    out = out.loc[~empty_text].copy()
    plat_for_id = out["platform"].fillna("NA").astype(str)
    if "comment_id" in mapped.columns:
        raw_id = mapped["comment_id"].loc[out.index].astype(str).str.strip()
    else:
        raw_id = pd.Series([""] * len(out), index=out.index)
    generated = pd.Series(
        [
            f"{p[:2].upper()}-{_hash_id(p, c, a, t)}"
            for p, c, a, t in zip(plat_for_id, out["content_id"], out["author_name"], out["comment_text"])
        ],
        index=out.index,
    )
    out["comment_id"] = raw_id.where(~raw_id.str.lower().isin(["", "nan", "none", "null"]), generated)
    out["source_type"] = source_type
    out = out[COMMENT_COLUMNS]
    before = len(out)
    out = out.drop_duplicates(subset=["comment_id"], keep="last").reset_index(drop=True)
    diag["duplicates_in_file"] = before - len(out)
    diag["rows_valid"] = int(len(out))
    if len(out):
        diag["null_pct"] = {c: float(out[c].isna().mean() * 100) for c in ("platform", "author_name", "comment_date")}
        diag["platform_distribution"] = {
            str(k): int(v) for k, v in out["platform"].fillna("Tidak diketahui").value_counts().items()
        }
    if diag["rows_empty_text"]:
        diag["messages"].append(f"{diag['rows_empty_text']} komentar kosong dilewati.")
    return out, diag


def validate_dataframe(
    df: Optional[pd.DataFrame],
    kind: str = "contents",
    source_type: str = "csv",
    default_platform: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> dict:
    """Audit kualitas data pra-simpan tanpa mengubah database."""
    if kind == "contents":
        clean, _, diag = _prepare_contents(df, source_type, default_platform)
        key_cols = ["platform", "content_id"]
        table = "contents"
    elif kind == "comments":
        clean, diag = _prepare_comments(df, None, source_type, default_platform)
        key_cols = ["comment_id"]
        table = "comments"
    else:
        raise ValueError("kind harus 'contents' atau 'comments'")

    diag["duplicates_existing_in_db"] = 0
    path = _db_path(db_path)
    if len(clean) and path.exists():
        with closing(sqlite3.connect(str(path))) as conn:
            try:
                existing = set(conn.execute(f"SELECT {', '.join(key_cols)} FROM {table}").fetchall())
            except sqlite3.DatabaseError:
                existing = set()
        keys = [tuple(r) for r in clean[key_cols].itertuples(index=False, name=None)]
        diag["duplicates_existing_in_db"] = sum(1 for k in keys if k in existing)
    diag["ok"] = not diag["missing_required_columns"] and diag["rows_valid"] > 0
    return diag


def audit_database(db_path: Optional[Path] = None) -> dict:
    """Audit lengkap isi SQLite: jumlah baris, nilai NULL per kolom, ketersediaan metrik, dan rentang tanggal."""
    path = _db_path(db_path)
    result: dict = {
        "n_contents": 0,
        "n_comments": 0,
        "null_contents": pd.DataFrame(),
        "null_comments": pd.DataFrame(),
        "metric_availability": pd.DataFrame(),
        "platform_source": pd.DataFrame(),
        "invalid_dates": 0,
        "orphan_comments": 0,
        "date_range": None,
    }
    if not path.exists():
        return result
    with closing(sqlite3.connect(str(path))) as conn:
        try:
            c = pd.read_sql_query("SELECT * FROM contents", conn)
            m = pd.read_sql_query("SELECT * FROM comments", conn)
        except (pd.errors.DatabaseError, sqlite3.DatabaseError):
            return result
    result["n_contents"], result["n_comments"] = len(c), len(m)
    if len(c):
        cols = [x for x in CONTENT_COLUMNS if x not in ("content_id", "platform", "ingested_at")]
        nulls = c[cols].isna().sum()
        result["null_contents"] = pd.DataFrame({
            "kolom": cols,
            "nilai_kosong": nulls.to_numpy(),
            "persen": (nulls / len(c) * 100).to_numpy(),
        })
        ts = pd.to_datetime(c["published_at"], errors="coerce")
        result["invalid_dates"] = int(ts.isna().sum())
        if ts.notna().any():
            result["date_range"] = (ts.min(), ts.max())
        rows = []
        for p, g in c.groupby("platform"):
            row = {"platform": p, "jumlah_konten": len(g)}
            for col in METRIC_COLS:
                row[col] = int(g[col].notna().sum())
            rows.append(row)
        result["metric_availability"] = pd.DataFrame(rows)
        result["platform_source"] = c.groupby(["platform", "source_type"]).size().reset_index(name="jumlah")
    if len(m):
        cols = [x for x in COMMENT_COLUMNS if x not in ("comment_id", "comment_text")]
        nulls = m[cols].isna().sum()
        result["null_comments"] = pd.DataFrame({
            "kolom": cols,
            "nilai_kosong": nulls.to_numpy(),
            "persen": (nulls / len(m) * 100).to_numpy(),
        })
        known = set(zip(c["platform"], c["content_id"])) if len(c) else set()
        result["orphan_comments"] = int(sum(1 for k in zip(m["platform"], m["content_id"]) if k not in known))
    return result


# ---------------------------------------------------------------------------
# Feature Engineering & Standardized Metrics
# ---------------------------------------------------------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["published_at"], errors="coerce")
    caption = out["caption"].fillna("").astype(str)
    hashtags = out["hashtags"].fillna("").astype(str)
    out["caption_length"] = caption.str.len().astype(int)
    out["hashtag_count"] = hashtags.map(lambda s: len([t for t in s.split(",") if t.strip()])).astype(int)
    out["publish_hour"] = ts.dt.hour.fillna(0).astype(int)
    out["publish_day"] = ts.dt.dayofweek.fillna(0).astype(int)
    out["is_weekend"] = (out["publish_day"] >= 5).astype(int)
    out["has_question"] = caption.str.contains(r"\?", regex=True).astype(int)
    out["has_number"] = caption.str.contains(r"\d", regex=True).astype(int)
    out["format_model"] = out["format"].where(out["format"].notna(), UNKNOWN_FORMAT)
    dur = out["duration_sec"].astype(float)
    is_video = out["format_model"].isin(VIDEO_FORMATS)
    out["duration_feat"] = dur.where(is_video | dur.notna(), 0.0)
    out.loc[
        ~is_video & dur.isna() & out["format_model"].isin(["Carousel", "Single Image", "Text/Link"]),
        "duration_feat",
    ] = 0.0
    return out


def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    primary_name = pd.Series(None, index=out.index, dtype=object)
    primary_val = pd.Series(np.nan, index=out.index, dtype=float)
    for col in reversed(METRIC_COLS):
        has = out[col].notna()
        primary_name = primary_name.where(~has, col)
        primary_val = primary_val.where(~has, out[col].astype(float))
    out["primary_metric"] = primary_name
    out["primary_value"] = primary_val
    inter = out[INTERACTION_COLS].astype(float).sum(axis=1, min_count=1)
    denom = primary_val.where(primary_val > 0)
    out["interactions_total"] = inter
    out["engagement_rate"] = inter / denom * 100.0
    out["share_rate"] = np.where(
        out["shares"].notna() & (denom > 0),
        out["shares"].astype(float) / denom * 100.0,
        np.nan,
    )
    out["log_primary"] = np.log1p(primary_val)

    def _z(series: pd.Series, groups) -> pd.Series:
        g = series.groupby(groups)
        mean, std, cnt = g.transform("mean"), g.transform("std"), g.transform("count")
        z = (series - mean) / std.replace(0, np.nan)
        return z.where(cnt >= 2)

    valid = out["primary_metric"].notna()
    out["zscore"] = np.nan
    if valid.any():
        out.loc[valid, "zscore"] = _z(
            out.loc[valid, "log_primary"], [out.loc[valid, "platform"], out.loc[valid, "primary_metric"]]
        )
    er_valid = out["engagement_rate"].notna()
    out["er_zscore"] = np.nan
    if er_valid.any():
        out.loc[er_valid, "er_zscore"] = _z(out.loc[er_valid, "engagement_rate"], out.loc[er_valid, "platform"])
    return out


def _empty_frame() -> pd.DataFrame:
    extra = [
        "primary_metric", "primary_value", "interactions_total", "engagement_rate",
        "share_rate", "log_primary", "zscore", "er_zscore",
    ]
    return pd.DataFrame(columns=CONTENT_COLUMNS + FEATURE_COLUMNS + extra)


def load_contents(db_path: Optional[Path] = None) -> pd.DataFrame:
    path = _db_path(db_path)
    if not path.exists():
        return _empty_frame()
    with closing(sqlite3.connect(str(path))) as conn:
        try:
            df = pd.read_sql_query("SELECT " + ", ".join(CONTENT_COLUMNS) + " FROM contents", conn)
        except (pd.errors.DatabaseError, sqlite3.DatabaseError):
            return _empty_frame()
    if df.empty:
        return _empty_frame()
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
    df = df.dropna(subset=["published_at"]).copy()
    for col in COUNT_COLS + ["duration_sec"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df["caption"] = df["caption"].fillna("").astype(str)
    df["hashtags"] = df["hashtags"].fillna("").astype(str)
    df["account"] = df["account"].fillna("").astype(str)
    df["url"] = df["url"].fillna("").astype(str)
    df = compute_metrics(add_features(df))
    return df.sort_values("published_at").reset_index(drop=True)


def load_comments(db_path: Optional[Path] = None) -> pd.DataFrame:
    path = _db_path(db_path)
    empty = pd.DataFrame(columns=COMMENT_COLUMNS)
    if not path.exists():
        return empty
    with closing(sqlite3.connect(str(path))) as conn:
        try:
            df = pd.read_sql_query("SELECT " + ", ".join(COMMENT_COLUMNS) + " FROM comments", conn)
        except (pd.errors.DatabaseError, sqlite3.DatabaseError):
            return empty
    if df.empty:
        return empty
    df["comment_date"] = pd.to_datetime(df["comment_date"], errors="coerce")
    df["comment_text"] = df["comment_text"].fillna("").astype(str)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Upsert & Ingestion
# ---------------------------------------------------------------------------
def _py(value, as_int: bool = False):
    if value is None or value is pd.NaT:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return int(round(float(value))) if as_int else float(value)
    return value


def _records(df: pd.DataFrame, columns: list) -> list:
    int_cols = {i for i, c in enumerate(columns) if c in COUNT_COLS}
    return [
        tuple(_py(v, i in int_cols) for i, v in enumerate(rec))
        for rec in df[columns].itertuples(index=False, name=None)
    ]


def _upsert(conn: sqlite3.Connection, table: str, df: pd.DataFrame, columns: list, key_cols: list) -> tuple[int, int]:
    if df.empty:
        return 0, 0
    existing = set(conn.execute(f"SELECT {', '.join(key_cols)} FROM {table}").fetchall())
    keys = [tuple(r) for r in df[key_cols].itertuples(index=False, name=None)]
    n_updated = sum(1 for k in keys if k in existing)
    conn.executemany(
        f"INSERT OR REPLACE INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})",
        _records(df, columns),
    )
    return len(df) - n_updated, n_updated


def _ingest(
    df_contents: pd.DataFrame,
    df_comments: Optional[pd.DataFrame],
    source_type: str,
    db_path: Optional[Path] = None,
    default_platform: Optional[str] = None,
) -> dict:
    init_db(db_path)
    clean_c, embedded_m, diag_c = _prepare_contents(df_contents, source_type, default_platform)
    if diag_c["missing_required_columns"]:
        raise ValueError(" ".join(diag_c["messages"]))

    report: dict = {
        "contents": diag_c,
        "comments": None,
        "contents_new": 0,
        "contents_updated": 0,
        "comments_new": 0,
        "comments_updated": 0,
        "warnings": list(diag_c["messages"]),
    }
    with closing(_connect(db_path)) as conn:
        with conn:
            report["contents_new"], report["contents_updated"] = _upsert(
                conn, "contents", clean_c, CONTENT_COLUMNS, ["platform", "content_id"]
            )
            # Save embedded comments if parsed from Apify Instagram CSV
            if len(embedded_m) > 0:
                c_new, c_upd = _upsert(conn, "comments", embedded_m, COMMENT_COLUMNS, ["comment_id"])
                report["comments_new"] += c_new
                report["comments_updated"] += c_upd

            if df_comments is not None and len(df_comments) > 0:
                lookup = dict(conn.execute("SELECT content_id, platform FROM contents").fetchall())
                clean_m, diag_m = _prepare_comments(df_comments, lookup, source_type, default_platform)
                report["comments"] = diag_m
                report["warnings"] += diag_m["messages"]
                if diag_m["missing_required_columns"]:
                    report["warnings"].append("Komentar tidak disimpan: " + " ".join(diag_m["messages"]))
                else:
                    no_platform = clean_m["platform"].isna()
                    if no_platform.any():
                        report["warnings"].append(
                            f"{int(no_platform.sum())} komentar dilewati karena platform tidak dapat ditentukan."
                        )
                        clean_m = clean_m.loc[~no_platform]
                    c_new2, c_upd2 = _upsert(conn, "comments", clean_m, COMMENT_COLUMNS, ["comment_id"])
                    report["comments_new"] += c_new2
                    report["comments_updated"] += c_upd2
    return report


def ingest_uploaded_csv(
    df_contents: pd.DataFrame,
    df_comments: Optional[pd.DataFrame] = None,
    default_platform: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> dict:
    return _ingest(df_contents, df_comments, "csv", db_path, default_platform)


def ingest_comments_only(
    df_comments: pd.DataFrame,
    default_platform: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> dict:
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        with conn:
            lookup = dict(conn.execute("SELECT content_id, platform FROM contents").fetchall())
            clean, diag = _prepare_comments(df_comments, lookup, "csv", default_platform)
            if diag["missing_required_columns"]:
                raise ValueError(" ".join(diag["messages"]))
            no_platform = clean["platform"].isna()
            skipped = int(no_platform.sum())
            new, upd = _upsert(conn, "comments", clean.loc[~no_platform], COMMENT_COLUMNS, ["comment_id"])
    warns = list(diag["messages"])
    if skipped:
        warns.append(f"{skipped} komentar dilewati karena platform tidak dapat ditentukan.")
    return {
        "contents": None,
        "comments": diag,
        "contents_new": 0,
        "contents_updated": 0,
        "comments_new": new,
        "comments_updated": upd,
        "warnings": warns,
    }


def seed_default_datasets(db_path: Optional[Path] = None) -> dict:
    """Memuat dataset aktual Instagram & TikTok Ketik Media ke database SQLite."""
    init_db(db_path)
    total_c_new, total_c_upd, total_m_new, total_m_upd = 0, 0, 0, 0
    if DEFAULT_IG_CSV.exists():
        df_ig = pd.read_csv(DEFAULT_IG_CSV, low_memory=False)
        rep_ig = ingest_uploaded_csv(df_ig, db_path=db_path)
        total_c_new += rep_ig["contents_new"]
        total_c_upd += rep_ig["contents_updated"]
        total_m_new += rep_ig["comments_new"]
        total_m_upd += rep_ig["comments_updated"]
    if DEFAULT_TT_CSV.exists():
        df_tt = pd.read_csv(DEFAULT_TT_CSV, low_memory=False)
        rep_tt = ingest_uploaded_csv(df_tt, db_path=db_path)
        total_c_new += rep_tt["contents_new"]
        total_c_upd += rep_tt["contents_updated"]
        total_m_new += rep_tt["comments_new"]
        total_m_upd += rep_tt["comments_updated"]
    return {
        "contents_new": total_c_new,
        "contents_updated": total_c_upd,
        "comments_new": total_m_new,
        "comments_updated": total_m_upd,
    }


# ---------------------------------------------------------------------------
# Instagram Graph API / TikTok API / Apify Cloud API Connector
# ---------------------------------------------------------------------------
API_PROVIDERS = {
    "Instagram Graph API (Meta)": {
        "secret_key": "INSTAGRAM_ACCESS_TOKEN",
        "test_url": "https://graph.facebook.com/v21.0/me?fields=id,name",
        "doc_hint": "Token akses Meta Graph API dengan izin instagram_basic & instagram_manage_insights.",
    },
    "TikTok Research / Display API": {
        "secret_key": "TIKTOK_ACCESS_TOKEN",
        "test_url": "https://open.tiktokapis.com/v2/user/info/?fields=open_id,display_name",
        "doc_hint": "Bearer Access Token dari TikTok for Developers (Display API v2 / Research API).",
    },
    "Apify Cloud Scraper API (IG & TikTok)": {
        "secret_key": "APIFY_API_TOKEN",
        "test_url": "https://api.apify.com/v2/users/me",
        "doc_hint": "Personal API Token Apify untuk menarik dataset Instagram/TikTok Scraper langsung via REST API.",
    },
}


def test_social_api_connection(provider: str, api_token: str) -> dict:
    """Menguji koneksi API secara ringan dan aman tanpa menyimpan kredensial ke disk."""
    token = (api_token or "").strip()
    if not token:
        return {"ok": False, "provider": provider, "message": "API Key / Token belum diisi.", "status_code": None}

    meta = API_PROVIDERS.get(provider)
    if not meta:
        return {"ok": False, "provider": provider, "message": f"Provider API tidak dikenal: {provider}", "status_code": None}

    try:
        import urllib.request
        import urllib.error

        url = meta["test_url"]
        req = urllib.request.Request(url)
        if "Apify" in provider:
            sep = "&" if "?" in url else "?"
            req = urllib.request.Request(f"{url}{sep}token={token}")
        elif "Instagram" in provider:
            sep = "&" if "?" in url else "?"
            req = urllib.request.Request(f"{url}{sep}access_token={token}")
        else:
            req.add_header("Authorization", f"Bearer {token}")

        with urllib.request.urlopen(req, timeout=8) as resp:
            code = resp.getcode()
            body = resp.read().decode("utf-8", errors="ignore")
            data = json.loads(body) if body.strip().startswith("{") else {}
            user_label = (
                data.get("name")
                or data.get("data", {}).get("username")
                or data.get("data", {}).get("user", {}).get("display_name")
                or "Terverifikasi"
            )
            return {
                "ok": True,
                "provider": provider,
                "status_code": code,
                "message": f"Koneksi berhasil (HTTP {code}) — Akun/Endpoint: {user_label}.",
            }
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore")
        detail = ""
        try:
            parsed = json.loads(err_body)
            detail = parsed.get("error", {}).get("message") or parsed.get("message") or ""
        except Exception:
            detail = err_body[:160]
        return {
            "ok": False,
            "provider": provider,
            "status_code": exc.code,
            "message": f"API menolak permintaan (HTTP {exc.code}): {detail or exc.reason}. Periksa validitas token atau izin endpoint.",
        }
    except Exception as exc:
        return {
            "ok": False,
            "provider": provider,
            "status_code": None,
            "message": f"Gagal terhubung ke endpoint {provider}: {exc}",
        }


def fetch_social_api_data(
    provider: str,
    api_token: str,
    target_id_or_dataset: str,
    platform_hint: str = "Instagram",
    max_items: int = 50,
    db_path: Optional[Path] = None,
) -> dict:
    """Menarik data aktual dari Instagram Graph API, TikTok API, atau Apify Dataset API dan upsert ke SQLite."""
    token = (api_token or "").strip()
    target = (target_id_or_dataset or "").strip()
    if not token:
        raise SocialAPIError("API Key / Token belum diisi.")
    if not target:
        raise SocialAPIError("ID Akun / Dataset ID / Endpoint target belum diisi.")

    import urllib.request
    import urllib.error

    try:
        if "Apify" in provider:
            url = f"https://api.apify.com/v2/datasets/{target}/items?token={token}&format=json&limit={int(max_items)}"
            with urllib.request.urlopen(url, timeout=15) as resp:
                items = json.loads(resp.read().decode("utf-8"))
            if not isinstance(items, list) or len(items) == 0:
                raise SocialAPIError("Dataset Apify kosong atau tidak ditemukan.")
            df_raw = pd.json_normalize(items, sep="/")
            report = _ingest(df_raw, None, "api", db_path, default_platform=platform_hint)
            report["n_fetched"] = len(df_raw)
            return report

        if "Instagram" in provider:
            fields = "id,caption,media_type,media_url,permalink,timestamp,like_count,comments_count"
            url = f"https://graph.facebook.com/v21.0/{target}/media?fields={fields}&limit={int(max_items)}&access_token={token}"
            with urllib.request.urlopen(url, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            items = payload.get("data", [])
            if not items:
                raise SocialAPIError("Tidak ada media Instagram yang dikembalikan oleh Graph API.")
            records = []
            for it in items:
                mtype = str(it.get("media_type", "IMAGE")).upper()
                fmt = "Reels/Short" if "VIDEO" in mtype or "REEL" in mtype else ("Carousel" if "CAROUSEL" in mtype else "Single Image")
                cap = it.get("caption", "") or ""
                records.append({
                    "content_id": it.get("id"),
                    "platform": "Instagram",
                    "account": target,
                    "published_at": it.get("timestamp"),
                    "format": fmt,
                    "caption": cap,
                    "hashtags": _clean_hashtags("", cap),
                    "duration_sec": np.nan,
                    "views": np.nan,
                    "reach": np.nan,
                    "impressions": np.nan,
                    "likes": it.get("like_count"),
                    "comments_count": it.get("comments_count"),
                    "shares": np.nan,
                    "url": it.get("permalink", ""),
                })
            df_ig = pd.DataFrame(records)
            if df_ig[["views", "reach", "impressions"]].isna().all().all():
                raise SocialAPIError(
                    "Endpoint /media mengembalikan like & komentar, tetapi metrik views/reach/impressions memerlukan "
                    "izin instagram_manage_insights pada akun Bisnis/Kreator."
                )
            report = _ingest(df_ig, None, "api", db_path, default_platform="Instagram")
            report["n_fetched"] = len(df_ig)
            return report

        # TikTok Display API v2 video list
        url = "https://open.tiktokapis.com/v2/video/list/?fields=id,title,video_description,duration,create_time,share_url,like_count,comment_count,share_count,view_count"
        req = urllib.request.Request(url, data=json.dumps({"max_count": min(20, int(max_items))}).encode("utf-8"), method="POST")
        req.add_header("Authorization", f"Bearer {token}")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        videos = payload.get("data", {}).get("videos", [])
        if not videos:
            raise SocialAPIError("Tidak ada video TikTok yang dikembalikan oleh TikTok API.")
        records = []
        for v in videos:
            desc = v.get("video_description") or v.get("title") or ""
            dur = v.get("duration")
            ts_unix = v.get("create_time")
            ts_iso = datetime.fromtimestamp(int(ts_unix)).strftime("%Y-%m-%dT%H:%M:%S") if ts_unix else None
            records.append({
                "content_id": str(v.get("id")),
                "platform": "TikTok",
                "account": target,
                "published_at": ts_iso,
                "format": "Long Video" if (dur and float(dur) > 180) else "Reels/Short",
                "caption": desc,
                "hashtags": _clean_hashtags("", desc),
                "duration_sec": dur,
                "views": v.get("view_count"),
                "reach": np.nan,
                "impressions": np.nan,
                "likes": v.get("like_count"),
                "comments_count": v.get("comment_count"),
                "shares": v.get("share_count"),
                "url": v.get("share_url", ""),
            })
        df_tt = pd.DataFrame(records)
        report = _ingest(df_tt, None, "api", db_path, default_platform="TikTok")
        report["n_fetched"] = len(df_tt)
        return report

    except SocialAPIError:
        raise
    except urllib.error.HTTPError as exc:
        raise SocialAPIError(f"HTTP {exc.code}: {exc.reason}") from exc
    except Exception as exc:
        raise SocialAPIError(f"Gagal menarik data API ({type(exc).__name__}): {exc}") from exc


def main(argv: Optional[list] = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    init_db()
    write_templates()
    if "--clear" in argv:
        clear_database()
        print("Database dikosongkan (0 baris).")
    elif "--seed" in argv:
        rep = seed_default_datasets()
        print("Database diisi dari dataset bawaan:", rep)
    audit = audit_database()
    print("Database :", DB_PATH)
    print("Konten   :", audit["n_contents"], "| Komentar:", audit["n_comments"])


if __name__ == "__main__":
    main()
