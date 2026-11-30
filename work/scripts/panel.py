"""Page-month panel builder for the top-3 breakthrough project.

Downloads the gated FlyRank warehouse release once per runtime (Parquet, ~1.2 GB), then
builds everything locally with DuckDB:

    page_month  : one row per (client, content, month) with search metrics for that month
    dataset     : one row per (content, month M) for pages ranking outside the top 3 in M,
                  with features from months <= M and the label from month M+1

Never commit the outputs of this module: they are data (parquet is gitignored).
"""
from __future__ import annotations

import os
from pathlib import Path

import duckdb
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
import numpy as np
import pandas as pd

REPO_ID = "FlyRank/internship-warehouse"
DATA_DIR = Path(os.environ.get("FR_DATA_DIR", "/content/fr_warehouse" if Path("/content").exists() else Path.home() / "fr_warehouse"))
CACHE_DIR = Path(os.environ.get("FR_CACHE_DIR", DATA_DIR / "cache"))

# ---- project definitions (one place, reused by every notebook) -------------------------
CAND_MIN_POS = 3.0        # candidate: monthly avg position strictly worse than 3 ...
CAND_MAX_POS = 20.0       # ... and no worse than 20 (page 1-2)
MIN_IMPS = 100            # impressions floor in month M (noise guard)
MIN_IMPS_NEXT = 50        # impressions floor in month M+1 for a positive label (noise guard)
TOP_K = (10, 50)


def get_token() -> str:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:
        from google.colab import userdata  # type: ignore
        for name in ("HF_TOKEN", "HF_Token", "hf_token"):
            try:
                return userdata.get(name)
            except Exception:
                continue
    except Exception:
        pass
    import getpass
    return getpass.getpass("Hugging Face READ token: ")


def download(token: str | None = None) -> Path:
    """Download dims + all daily-fact month partitions (cached on disk per runtime)."""
    import time
    from huggingface_hub import snapshot_download
    for attempt in range(6):          # on Colab the secret-access prompt can race the first call: retry
        try:
            snapshot_download(
                repo_id=REPO_ID, repo_type="dataset", local_dir=DATA_DIR, token=token or get_token(),
                allow_patterns=["dim_clients.parquet", "dim_content.parquet",
                                "fact_content_daily_performance/month=*/*.parquet"],
            )
            return DATA_DIR
        except Exception as e:  # 401 / gated until access is granted
            if attempt == 5 or not any(s in str(e) for s in ("401", "gated", "Gated", "restricted")):
                raise
            time.sleep(10)
    return DATA_DIR


def connect(token: str | None = None) -> duckdb.DuckDBPyConnection:
    if not os.environ.get("FR_SKIP_DOWNLOAD"):      # set only for offline tests with local files
        download(token)
    con = duckdb.connect()
    con.execute(f"CREATE OR REPLACE VIEW dim_clients AS SELECT * FROM read_parquet('{DATA_DIR}/dim_clients.parquet')")
    con.execute(f"CREATE OR REPLACE VIEW dim_content AS SELECT * FROM read_parquet('{DATA_DIR}/dim_content.parquet')")
    con.execute(f"CREATE OR REPLACE VIEW fact_daily AS SELECT * FROM read_parquet('{DATA_DIR}/fact_content_daily_performance/month=*/*.parquet', hive_partitioning=true)")
    return con


def build_page_month(con: duckdb.DuckDBPyConnection) -> None:
    """Monthly search metrics per page. Position is impression-weighted
    (sum of daily avg_position * impressions / impressions); days without impressions, and days whose
    avg_position is below 1 (0 = no position data; rank 1 is the best possible), are ignored for position.
    Months before the client's gsc_data_start, and the client's first (partial) GSC month, are dropped."""
    con.execute("""
    CREATE OR REPLACE TABLE page_month AS
    WITH d AS (
        SELECT f.client_hash_id, f.content_hash_id,
               DATE_TRUNC('month', f.report_date)::DATE AS month,
               f.report_date, f.gsc_impressions AS imps, f.gsc_clicks AS clicks,
               CASE WHEN f.gsc_avg_position >= 1 THEN f.gsc_avg_position END AS pos,  -- 0 / <1 = no valid position
               CASE WHEN f.ga4_data_available IS TRUE THEN f.ga4_sessions END AS sessions,
               CASE WHEN f.ga4_data_available IS TRUE THEN f.ga4_engaged_sessions END AS engaged
        FROM fact_daily f
        WHERE f.gsc_data_available IS TRUE
    )
    SELECT d.client_hash_id, d.content_hash_id, d.month,
           SUM(imps)                                                   AS imps,
           SUM(clicks)                                                 AS clicks,
           SUM(CASE WHEN imps > 0 AND pos IS NOT NULL THEN pos * imps END)
               / NULLIF(SUM(CASE WHEN imps > 0 AND pos IS NOT NULL THEN imps END), 0) AS pos,
           MIN(CASE WHEN imps > 0 THEN pos END)                        AS best_day_pos,
           STDDEV_SAMP(CASE WHEN imps > 0 THEN pos END)                AS pos_std,
           COUNT(CASE WHEN imps > 0 AND pos IS NOT NULL THEN 1 END)    AS days_with_imps,
           COUNT(CASE WHEN imps > 0 AND pos <= 3 THEN 1 END)           AS days_top3,
           SUM(sessions)                                               AS sessions,
           SUM(engaged)                                                AS engaged_sessions
    FROM d
    JOIN dim_clients c USING (client_hash_id)
    WHERE c.gsc_data_start IS NOT NULL
      AND d.month > DATE_TRUNC('month', c.gsc_data_start)   -- drop pre-start and partial first month
    GROUP BY 1, 2, 3
    """)


def build_dataset(con: duckdb.DuckDBPyConnection, use_cache: bool = True) -> pd.DataFrame:
    """Candidate page-months with features (months <= M) and label (month M+1)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / "dataset.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    build_page_month(con)
    df = con.sql(f"""
    WITH pm AS (SELECT * FROM page_month),
    j AS (
        SELECT m.*,
               p1.pos AS pos_m1, p1.imps AS imps_m1, p1.clicks AS clicks_m1,
               p2.pos AS pos_m2, p2.imps AS imps_m2,
               n.pos AS pos_next, n.imps AS imps_next
        FROM pm m
        LEFT JOIN pm p1 ON p1.content_hash_id = m.content_hash_id AND p1.month = m.month - INTERVAL 1 MONTH
        LEFT JOIN pm p2 ON p2.content_hash_id = m.content_hash_id AND p2.month = m.month - INTERVAL 2 MONTH
        LEFT JOIN pm n  ON n.content_hash_id  = m.content_hash_id AND n.month  = m.month + INTERVAL 1 MONTH
        WHERE m.pos > {CAND_MIN_POS} AND m.pos <= {CAND_MAX_POS} AND m.imps >= {MIN_IMPS}
    )
    SELECT j.*,
           c.content_type, c.main_intent, c.search_volume, c.competition, c.cpc,
           c.word_count, c.keyword_token_count, c.content_created_date
    FROM j LEFT JOIN dim_content c USING (content_hash_id)
    """).df()

    df["month"] = pd.to_datetime(df["month"])
    month_end = df["month"] + pd.offsets.MonthEnd(0)
    days_in_month = df["month"].dt.days_in_month

    # ---- label (month M+1 only) ----
    last_month = df["month"].max()             # newest month: no M+1 yet -> scoring rows, label unknown
    df["is_scoring_month"] = (df["month"] == last_month).astype(int)
    df["label_top3_next"] = ((df["pos_next"] <= 3) & (df["imps_next"] >= MIN_IMPS_NEXT)).astype(float)
    df.loc[df["is_scoring_month"] == 1, "label_top3_next"] = np.nan

    # ---- features (month M and earlier only) ----
    df["ctr"] = df["clicks"] / df["imps"]
    df["log_imps"] = np.log1p(df["imps"])
    df["imps_growth"] = np.log1p(df["imps"]) - np.log1p(df["imps_m1"])           # NaN if no prior month
    df["pos_delta_1"] = df["pos_m1"] - df["pos"]                                  # >0 = improved vs last month
    df["pos_delta_2"] = df["pos_m2"] - df["pos"]
    df["share_days_top3"] = df["days_top3"] / df["days_with_imps"].clip(lower=1)
    df["coverage"] = df["days_with_imps"] / days_in_month
    df["gap_to_top3"] = df["pos"] - 3
    df["has_prior_month"] = df["pos_m1"].notna().astype(int)
    df["content_age_days"] = (month_end - pd.to_datetime(df["content_created_date"])).dt.days
    df["engaged_rate"] = df["engaged_sessions"] / df["sessions"].where(df["sessions"] > 0)
    df["log_search_volume"] = np.log1p(df["search_volume"])
    ctx = con.sql("""
        SELECT client_hash_id, month,
               AVG((pos <= 3)::INT) AS client_top3_share,
               MEDIAN(pos)          AS client_median_pos,
               COUNT(*)             AS client_pages
        FROM page_month WHERE imps >= 50 GROUP BY 1, 2
    """).df()
    ctx["month"] = pd.to_datetime(ctx["month"])
    df = df.merge(ctx, on=["client_hash_id", "month"], how="left")
    df["pos_vs_client_median"] = df["pos"] - df["client_median_pos"]
    # DuckDB returns rows in no fixed order; sort so splits, client draws and score ties reproduce exactly
    df = df.sort_values(["month", "client_hash_id", "content_hash_id"], kind="stable").reset_index(drop=True)
    df.to_parquet(cache, index=False)
    return df


NUMERIC_FEATURES = [
    "pos", "best_day_pos", "pos_std", "gap_to_top3", "share_days_top3", "coverage",
    "pos_delta_1", "pos_delta_2", "has_prior_month",
    "log_imps", "imps_growth", "ctr",
    "content_age_days", "engaged_rate", "log_search_volume", "competition", "cpc",
    "word_count", "keyword_token_count",
    "client_top3_share", "client_median_pos", "pos_vs_client_median",
]
CATEGORICAL_FEATURES = ["content_type", "main_intent"]
# never features: label inputs and anything from month M+1, plus IDs
NEVER_FEATURES = ["pos_next", "imps_next", "label_top3_next", "client_hash_id", "content_hash_id", "is_scoring_month"]


def labeled(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["label_top3_next"].notna()].reset_index(drop=True)


def precision_at_k(scores, labels, k: int) -> float:
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    return float(np.asarray(labels)[order[:k]].mean())


def monthly_precision_at_k(df: pd.DataFrame, score_col: str, k: int, label_col: str = "label_top3_next") -> float:
    """Average over months of precision@k computed inside each month (the queue is monthly)."""
    df = df[df[label_col].notna()]
    vals = [precision_at_k(g[score_col], g[label_col], k) for _, g in df.groupby("month") if len(g) >= k]
    return float(np.mean(vals)) if vals else float("nan")


def rule_score(df: pd.DataFrame) -> pd.Series:
    """Transparent baseline: closest to the top 3, nudged up for recent momentum.
    score = -gap_to_top3 + 1.0*[improved >= 1 position vs last month] + 1.0*[touched top 3 on any day in M]"""
    improved = (df["pos_delta_1"].fillna(0) >= 1).astype(float)
    touched = (df["days_top3"] > 0).astype(float)
    return -df["gap_to_top3"] + 1.0 * improved + 1.0 * touched


def reason_codes(row) -> str:
    codes = []
    if row["gap_to_top3"] <= 2:
        codes.append("close_to_top3")
    if row.get("days_top3", 0) > 0:
        codes.append("touched_top3_this_month")
    if pd.notna(row.get("pos_delta_1")) and row["pos_delta_1"] >= 1:
        codes.append("position_improving")
    if pd.notna(row.get("imps_growth")) and row["imps_growth"] >= np.log(1.25):
        codes.append("impressions_rising")
    return "|".join(codes) or "model_pattern"


def setup_repo_root() -> None:
    """Move to the repo root so relative paths (work/outputs, data/raw) resolve."""
    while not Path("work").is_dir() and Path.cwd() != Path("/"):
        os.chdir("..")


def make_xy(df: pd.DataFrame):
    """Feature matrix with one-hot categoricals; NaNs left for HistGradientBoosting,
    imputed (median + missing flags) for linear models by the caller's pipeline."""
    X = df[NUMERIC_FEATURES].copy()
    for c in CATEGORICAL_FEATURES:
        X = X.join(pd.get_dummies(df[c].fillna("missing"), prefix=c, dtype=float))
    return X, df["label_top3_next"].values


def rolling_backtest(df: pd.DataFrame, test_months, models: dict, group_holdout: bool = False, seed: int = 42):
    """For each test month M: train on rows with month <= M-1 (their labels, from month <= M, are known
    by the end of M), score month M. If group_holdout, ~30% of clients (chosen per fold) are removed
    from training and only they are scored. Returns per-month metrics and the scored test rows."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(seed)
    rows, scored = [], []
    df = df[df["label_top3_next"].notna()].reset_index(drop=True)
    X_all, y_all = make_xy(df)
    y_all = y_all.astype(int)
    for m in pd.to_datetime(test_months):
        tr = df["month"] < m
        te = df["month"] == m
        if group_holdout:
            clients = np.sort(df.loc[te, "client_hash_id"].unique())
            held = set(rng.choice(clients, size=max(1, int(0.3 * len(clients))), replace=False))
            is_held = df["client_hash_id"].isin(held)
            tr, te = tr & ~is_held, te & is_held
        if te.sum() == 0 or tr.sum() == 0:
            continue
        part = df.loc[te, ["month", "client_hash_id", "content_hash_id", "label_top3_next"]].copy()
        part["score_rule"] = rule_score(df.loc[te]).values
        for name, make in models.items():
            mdl = make().fit(X_all[tr], y_all[tr])
            part[f"score_{name}"] = mdl.predict_proba(X_all[te])[:, 1]
        for col in [c for c in part.columns if c.startswith("score_")]:
            y = part["label_top3_next"].values
            rows.append({"month": m.strftime("%Y-%m"), "method": col[6:], "n": len(part), "base_rate": y.mean(),
                         "p@10": precision_at_k(part[col], y, 10), "p@50": precision_at_k(part[col], y, 50),
                         "ap": average_precision_score(y, part[col]) if y.sum() else np.nan,
                         "auc": roc_auc_score(y, part[col]) if 0 < y.sum() < len(y) else np.nan})
        scored.append(part)
    return pd.DataFrame(rows), pd.concat(scored)


def default_models(seed: int = 42):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        "logreg": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                        LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")),
        "gbt": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                      min_samples_leaf=200, l2_regularization=1.0, random_state=seed),
    }


def ensure_page_month(con: duckdb.DuckDBPyConnection) -> None:
    """Create the page_month table in this connection if it is not there yet."""
    exists = con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'page_month'").fetchall()[0][0]
    if not exists:
        build_page_month(con)
