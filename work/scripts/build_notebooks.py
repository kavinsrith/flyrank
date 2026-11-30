"""Fills the work/notebooks skeletons with code (and markdown from work/scripts/nb_text/*.md if present).

Usage: python work/scripts/build_notebooks.py [notebook_stem ...]
Markdown for a section lives in nb_text/<stem>.md, split by lines '## @<section number>'.
Code for each section lives in CODE below. Existing outputs are dropped (re-run the notebook).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "work" / "notebooks"
TEXT_DIR = Path(__file__).resolve().parent / "nb_text"
REPO = "kavinsrith/flyrank-ml-track"

SETUP = '''# Setup: works on Colab (clones the repo) or locally. Needs a Hugging Face READ token in
# Colab Secrets (HF_TOKEN) or the HF_TOKEN env var. The token is never written into the notebook.
import os, sys, subprocess
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "duckdb", "huggingface_hub"], check=True)
    if not os.path.isdir("/content/flyrank-ml-track"):
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/kavinsrith/flyrank-ml-track",
                        "/content/flyrank-ml-track"], check=True)
    os.chdir("/content/flyrank-ml-track")
else:
    while not os.path.isdir("work") and os.getcwd() != "/":
        os.chdir("..")
sys.path.insert(0, "work/scripts")

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import panel
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 40); pd.set_option("display.precision", 4)

con = panel.connect()             # downloads the release once per runtime (~1.2 GB), then DuckDB runs locally
df = panel.build_dataset(con)     # candidate page-months: features from months <= M, label from month M+1
lab = panel.labeled(df)           # rows whose month M+1 is observed
print(f"{len(df):,} candidate page-months ({len(lab):,} labeled, {int(df.is_scoring_month.sum()):,} in the scoring month)")
print(f"months {df.month.min():%Y-%m} to {df.month.max():%Y-%m} | {df.client_hash_id.nunique()} clients | "
      f"{df.content_hash_id.nunique():,} pages | breakthrough base rate {lab.label_top3_next.mean():.2%}")
'''


STARTER_SETUP = """# Setup: this optional notebook runs on the starter CSV that ships in the repo (seconds, no token needed).
import os, sys, subprocess
if "google.colab" in sys.modules:
    if not os.path.isdir("/content/flyrank-ml-track"):
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/kavinsrith/flyrank-ml-track",
                        "/content/flyrank-ml-track"], check=True)
    os.chdir("/content/flyrank-ml-track")
else:
    while not os.path.isdir("data/raw") and os.getcwd() != "/":
        os.chdir("..")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 160)
df = pd.read_csv("data/raw/content_refresh_anonymized.csv")
df["declining"] = df["trend_direction"].eq("down").astype(int)
print(f"{len(df):,} pages, {df.client_id.nunique()} clients, declining rate {df.declining.mean():.1%}")
"""

DEV_MONTHS = '["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01"]'

CODE = {
# ------------------------------------------------------------------------------------------
"w02_ml_task_framing": {
1: SETUP + '''
# The output is a ranking: score every candidate page each month, review from the top down.
print("Candidates per month (pos 3-20, >=100 impressions) and how many broke into the top 3 next month:")
per_month = lab.groupby(lab.month.dt.strftime("%Y-%m")).agg(candidates=("label_top3_next", "size"),
                                                          breakthroughs=("label_top3_next", "sum"),
                                                          base_rate=("label_top3_next", "mean"))
per_month["breakthroughs"] = per_month["breakthroughs"].astype(int)
per_month.tail(10)
''',
2: '''# The label is OBSERVED in month M+1, not produced by anyone's rule:
#   label = 1  if  impression-weighted avg position in M+1 <= 3  AND  impressions in M+1 >= 50
print("Label definition constants:", {"CAND_MIN_POS": panel.CAND_MIN_POS, "CAND_MAX_POS": panel.CAND_MAX_POS,
      "MIN_IMPS": panel.MIN_IMPS, "MIN_IMPS_NEXT": panel.MIN_IMPS_NEXT})
check = lab[["month", "pos", "imps", "pos_next", "imps_next", "label_top3_next"]].sample(8, random_state=1)
recomputed = ((check.pos_next <= 3) & (check.imps_next >= panel.MIN_IMPS_NEXT)).astype(float)
assert (recomputed == check.label_top3_next).all()
print("Label recomputed from month M+1 columns matches for the sample. Pages with no data next month count as 0:",
      f"{lab.pos_next.isna().mean():.1%} of labeled rows")
check.assign(month=check.month.dt.strftime("%Y-%m")).round(2)
''',
3: '''# Metric: precision@10 inside each month (a reviewer looks at ~10 pages a month), with precision@50
# and average precision as backups. "Good" = clearly above the month's base rate AND above the rule baseline.
lab = lab.assign(rule=panel.rule_score(lab))
rows = []
for m, g in lab.groupby(lab.month.dt.strftime("%Y-%m")):
    if m < "2025-07":
        continue
    rows.append({"month": m, "base_rate": g.label_top3_next.mean(),
                 "rule_p@10": panel.precision_at_k(g.rule, g.label_top3_next, 10),
                 "rule_p@50": panel.precision_at_k(g.rule, g.label_top3_next, 50)})
metric_table = pd.DataFrame(rows).set_index("month")
print("A random top-10 would score about the base rate. The simple rule already does better in most months:")
metric_table.round(3)
''',
4: '''# One row = one page in one month (page-month). Grain check: no duplicate (content, month) pairs.
dups = df.duplicated(["content_hash_id", "month"]).sum()
print(f"duplicate (content, month) rows: {dups}")
assert dups == 0
show_cols = ["month", "content_type", "main_intent", "pos", "best_day_pos", "share_days_top3", "pos_delta_1",
             "imps", "imps_growth", "ctr", "content_age_days", "label_top3_next"]
print("IDs are pseudonymized hashes and are used only for grouping, so they are not shown here.")
lab[show_cols].sample(6, random_state=7).assign(month=lambda d: d.month.dt.strftime("%Y-%m")).round(3)
''',
5: '''# Why a single if-statement is not enough: the signals interact.
lab2 = lab.assign(band=pd.cut(lab.pos, [3, 4, 5, 7, 10, 20], labels=["3-4", "4-5", "5-7", "7-10", "10-20"]),
                  improving=np.where(lab.pos_delta_1.fillna(0) >= 1, "improved >=1 pos", "not improving"),
                  touched=np.where(lab.days_top3 > 0, "touched top 3 in M", "never in top 3 in M"))
t1 = lab2.pivot_table(index="band", columns="improving", values="label_top3_next", aggfunc="mean", observed=True)
t2 = lab2.pivot_table(index="band", columns="touched", values="label_top3_next", aggfunc="mean", observed=True)
print("Breakthrough rate by position band x momentum:"); print(t1.round(3).to_string())
print("\\nBreakthrough rate by position band x whether the page already hit the top 3 on some days:"); print(t2.round(3).to_string())
ct = lab.groupby("client_hash_id").label_top3_next.agg(["size", "mean"])
print(f"\\nBreakthrough rate across clients (>=500 candidate rows): min {ct[ct['size']>=500]['mean'].min():.3f}, "
      f"median {ct[ct['size']>=500]['mean'].median():.3f}, max {ct[ct['size']>=500]['mean'].max():.3f}")
''',
},
# ------------------------------------------------------------------------------------------
"w03_data_contract": {
1: SETUP + '''
# Grain + window, verified
panel.ensure_page_month(con)
print(con.sql("""SELECT COUNT(*) AS fact_rows, MIN(report_date) AS first_day, MAX(report_date) AS last_day,
                        COUNT(DISTINCT client_hash_id) AS clients, COUNT(DISTINCT content_hash_id) AS pages
                 FROM fact_daily""").df().to_string(index=False))
print(con.sql("""SELECT COUNT(*) AS page_months, MIN(month) AS first_month, MAX(month) AS last_month,
                        COUNT(DISTINCT client_hash_id) AS clients FROM page_month""").df().to_string(index=False))
''',
2: '''# Every column this project touches, sorted into feature / label / context / excluded
contract = pd.DataFrame(
    [(f, "feature", "month M or earlier") for f in panel.NUMERIC_FEATURES + panel.CATEGORICAL_FEATURES]
    + [("label_top3_next", "label", "month M+1: avg position <= 3 with >= 50 impressions"),
       ("pos_next / imps_next", "label input", "month M+1 only, never a feature"),
       ("client_hash_id", "context", "grouping, client-holdout splits; never a feature"),
       ("content_hash_id", "context", "joins, dedup; never a feature"),
       ("month", "context", "time splits; never a feature"),
       ("content_updated_date / last_optimized_date", "excluded", "snapshot value from export day, can be after M (future leak)"),
       ("backlinks / category_count", "excluded", "snapshot value from export day, changes over time"),
       ("sessions_ai, ai_*", "excluded", "too sparse to help this question"),
       ("fact_content_query_90d", "excluded", "fixed window = last 90 days of the panel, overlaps the label months"),
       ("provider_used / model_used", "excluded", "production metadata, not a page signal")],
    columns=["field", "bucket", "why / window"])
print(contract.bucket.value_counts().to_string())
contract
''',
3: '''# Every claim above, checked with a query
q = lambda sql: con.sql(sql).df()
print("1) Grain of the daily fact: duplicate (date, client, content) rows ->",
      q("""SELECT COUNT(*) AS n FROM (SELECT report_date, client_hash_id, content_hash_id FROM fact_daily
             GROUP BY 1,2,3 HAVING COUNT(*) > 1)""").n[0])
print("2) Grain of page_month: duplicate (content, month) rows ->",
      q("SELECT COUNT(*) AS n FROM (SELECT content_hash_id, month FROM page_month GROUP BY 1,2 HAVING COUNT(*) > 1)").n[0])
print("3) gsc_data_available is three-valued (TRUE / FALSE / NULL):")
print(q("SELECT gsc_data_available, COUNT(*) AS rows FROM fact_daily GROUP BY 1 ORDER BY 2 DESC").to_string(index=False))
print("3b) Days WITH impressions but an impossible position (0 = no data, or between 0 and 1). Excluded from position averages:")
print(q("""SELECT SUM((gsc_avg_position = 0)::INT) AS pos_zero, SUM((gsc_avg_position > 0 AND gsc_avg_position < 1)::INT) AS pos_between_0_and_1,
                  COUNT(*) AS days_with_impressions
           FROM fact_daily WHERE gsc_impressions > 0""").to_string(index=False))
print("4) Position check: gsc_sum_position vs avg_position x impressions (correlation, March 2026):")
print(q("""SELECT ROUND(CORR(gsc_sum_position, gsc_avg_position * gsc_impressions), 4) AS corr
           FROM fact_daily WHERE month = '2026-03' AND gsc_impressions > 0""").to_string(index=False))
hist = q("""SELECT client_hash_id, COUNT(DISTINCT month) AS months FROM page_month GROUP BY 1""")
print("5) Unbalanced panel, usable GSC months per client:", hist.months.describe()[["min", "50%", "max"]].to_dict())
print("6) Window alignment: every feature comes from month M or earlier, every label from exactly M+1.")
nxt = q("""SELECT COUNT(*) AS bad FROM page_month a JOIN page_month b
           ON a.content_hash_id = b.content_hash_id AND b.month = a.month + INTERVAL 1 MONTH
           WHERE b.month <= a.month""")
print("   label-month <= feature-month rows:", nxt.bad[0])
print("7) Missing values in features (share of rows):")
print(df[panel.NUMERIC_FEATURES].isna().mean().sort_values(ascending=False).head(8).round(3).to_string())
''',
4: '''# Data limits, measured
shift = con.sql("""SELECT strftime(month, '%Y-%m') AS month, COUNT(*) AS pages_50plus_imps,
                          ROUND(AVG((pos <= 3)::INT), 3) AS share_in_top3, ROUND(MEDIAN(pos), 1) AS median_pos
                   FROM page_month WHERE imps >= 50 GROUP BY 1 ORDER BY 1""").df()
print("Panel-wide position shift (pages with >= 50 impressions):")
print(shift.tail(9).to_string(index=False))
top5 = lab.groupby("client_hash_id").label_top3_next.sum().sort_values(ascending=False)
print(f"\\nConcentration: top 5 clients hold {top5.head(5).sum() / top5.sum():.0%} of all breakthroughs "
      f"({lab.client_hash_id.nunique()} clients have candidates)")
print(f"GA4 engagement missing for {df.engaged_rate.isna().mean():.0%} of candidate rows (no GA4 or before GA4 start)")
''',
},
# ------------------------------------------------------------------------------------------
"w04_baseline_score": {
1: SETUP + '''
import inspect
print(inspect.getsource(panel.rule_score))
print(inspect.getsource(panel.reason_codes))
''',
2: '''# Score every labeled month with the rule (to measure it) and the newest month (to act on it)
DEV = pd.to_datetime(''' + DEV_MONTHS + ''')
df["baseline_score"] = panel.rule_score(df)
df["reason_codes"] = df.apply(panel.reason_codes, axis=1)

dev_rows = []
for m in DEV:
    g = df[df.month == m]
    y = g.label_top3_next.values
    dev_rows.append({"month": m.strftime("%Y-%m"), "candidates": len(g), "base_rate": y.mean(),
                     "rule_p@10": panel.precision_at_k(g.baseline_score, y, 10),
                     "rule_p@50": panel.precision_at_k(g.baseline_score, y, 50)})
baseline_dev = pd.DataFrame(dev_rows).set_index("month")
print("Baseline on the development months (the same months the model is compared on in ML-08):")
print(baseline_dev.round(3).to_string())
print("\\nmean:", baseline_dev[["base_rate", "rule_p@10", "rule_p@50"]].mean().round(3).to_dict())

scoring_month = df.month.max()
queue = (df[df.month == scoring_month]
         .sort_values("baseline_score", ascending=False)
         [["content_hash_id", "pos", "best_day_pos", "pos_delta_1", "imps", "imps_growth", "baseline_score", "reason_codes"]]
         .reset_index(drop=True))
queue.index += 1
os.makedirs("work/outputs", exist_ok=True)
queue.to_csv("work/outputs/baseline_action_score.csv", index_label="rank")   # gitignored (it is data)
print(f"\\nWrote work/outputs/baseline_action_score.csv: {len(queue):,} pages ranked for {scoring_month:%Y-%m} (outcome unknown yet)")
''',
3: '''# Top-20 review on the newest month whose outcome is known, so every pick can be checked
review_month = lab.month.max()
g = df[df.month == review_month].sort_values("baseline_score", ascending=False).head(20).copy()

def action(r):
    if r.days_top3 > 0 and r.gap_to_top3 <= 2:
        return "protect + polish (title/intro, internal links)"
    if r.gap_to_top3 <= 2:
        return "push: refresh content, add internal links"
    return "monitor"

def risk(r):
    if r.imps < 300: return "low volume: position is noisy"
    if r.pos_std > 3: return "volatile position day to day"
    if pd.notna(r.pos_delta_1) and r.pos_delta_1 < 0: return "was falling vs last month"
    return "a site-wide ranking shift (like May 2026) would sink it"

g["action"] = g.apply(action, axis=1)
g["confidence"] = np.where(g.reason_codes.str.count(r"\\|") >= 1, "medium", "low")
g["what_would_make_it_wrong"] = g.apply(risk, axis=1)
g["outcome"] = np.where(g.label_top3_next == 1, "HIT: top 3 next month", "miss")
top20 = g[["pos", "best_day_pos", "imps", "reason_codes", "action", "confidence", "what_would_make_it_wrong", "outcome"]].reset_index(drop=True)
top20.index += 1
print(f"Review month {review_month:%Y-%m}: {int(g.label_top3_next.sum())}/20 hits "
      f"(month base rate {df[df.month == review_month].label_top3_next.mean():.2%})")
top20.round(2)
''',
4: '''# Weak picks: what do the misses in the top 20 look like vs the hits?
cols = ["pos", "best_day_pos", "share_days_top3", "pos_delta_1", "imps", "imps_growth", "pos_std", "client_top3_share"]
print(g.groupby("outcome")[cols].median().round(2).T.to_string())
print("\\nMisses per client in the top 20 (pseudonymized, counted only):", g[g.label_top3_next == 0].client_hash_id.value_counts().values.tolist())

# Leakage check: the rule only reads month-M columns
used = ["gap_to_top3", "pos_delta_1", "days_top3", "imps_growth"]
assert not set(used) & set(panel.NEVER_FEATURES)
print("\\nRule inputs:", used, "-> none of them come from month M+1, and no product flags exist in this data.")
''',
},
# ------------------------------------------------------------------------------------------
"w05_model": {
1: SETUP + '''
models = panel.default_models()
for name, make in models.items():
    print(name, "->", make())
print("\\nfeatures:", len(panel.NUMERIC_FEATURES), "numeric +", panel.CATEGORICAL_FEATURES, "one-hot")
''',
2: '''# Rolling-origin split: for test month M, train only on months < M (their labels are known by the end of M)
DEV = pd.to_datetime(''' + DEV_MONTHS + ''')
folds = pd.DataFrame([{"test_month": m.strftime("%Y-%m"),
                       "train_months": f"{lab.month.min():%Y-%m} .. {(m - pd.offsets.MonthBegin(1)):%Y-%m}",
                       "train_rows": int((lab.month < m).sum()), "test_rows": int((lab.month == m).sum())} for m in DEV])
print("Sealed month 2026-05 (outcome = June 2026) is NOT used here; it is opened once in ML-09.")
folds
''',
3: '''import time
t = time.time()
res_time, scored = panel.rolling_backtest(lab, DEV, models)
res_group, _ = panel.rolling_backtest(lab, DEV, models, group_holdout=True)
print(f"backtests took {time.time() - t:.0f}s")
order = ["rule", "logreg", "gbt"]
print("\\nPer-month precision (time split):")
print(res_time.pivot_table(index="month", columns="method", values=["p@10", "p@50"])[[("p@10", m) for m in order] + [("p@50", m) for m in order]].round(2).to_string())
summary = pd.concat({"time split": res_time.groupby("method")[["base_rate", "p@10", "p@50", "ap", "auc"]].mean(),
                     "time + client holdout": res_group.groupby("method")[["base_rate", "p@10", "p@50", "ap", "auc"]].mean()}).round(3)
print("\\nMean over the 4 development months:")
summary
''',
4: '''from sklearn.inspection import permutation_importance
# What does the model lean on? Permutation importance on one development month (trained on earlier months).
m = pd.Timestamp("2026-03-01")
X, y = panel.make_xy(lab); y = y.astype(int)
tr, te = (lab.month < m).values, (lab.month == m).values
best_name = summary.loc["time split"]["ap"].drop("rule").idxmax()
mdl = models[best_name]().fit(X[tr], y[tr])
sub = np.random.default_rng(0).choice(np.where(te)[0], size=min(15000, te.sum()), replace=False)
pi = permutation_importance(mdl, X.iloc[sub], y[sub], scoring="average_precision", n_repeats=3, random_state=0)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
print(f"Permutation importance ({best_name}, test month {m:%Y-%m}, drop in average precision):")
print(imp.head(12).round(4).to_string())

# Error analysis on the development months: top-50 picks per month, hits vs misses
scored = scored.merge(lab[["content_hash_id", "month", "pos", "best_day_pos", "share_days_top3", "pos_delta_1",
                           "imps", "client_top3_share"]], on=["content_hash_id", "month"])
col = f"score_{best_name}"
top = scored.sort_values(col, ascending=False).groupby("month").head(50)
print("\\nTop-50 picks per month, median profile of hits vs misses:")
print(top.groupby("label_top3_next")[["pos", "best_day_pos", "share_days_top3", "pos_delta_1", "imps", "client_top3_share"]]
      .median().rename(index={0.0: "miss", 1.0: "hit"}).round(2).T.to_string())
print("\\nHit rate of the top 50 by month:", top.groupby(top.month.dt.strftime("%Y-%m")).label_top3_next.mean().round(2).to_dict())
fig, ax = plt.subplots(figsize=(7, 3.5))
imp.head(10)[::-1].plot.barh(ax=ax, color="#4C72B0"); ax.set_xlabel("drop in average precision when shuffled")
ax.set_title(f"What the {best_name} model leans on (test month {m:%Y-%m})"); plt.tight_layout(); plt.show()
''',
},
# ------------------------------------------------------------------------------------------
"w06_validation_audit": {
1: SETUP + '''
print("The two paper findings are discussed in the markdown above; this cell only loads the data for sections 2-3.")
''',
2: '''import json
from sklearn.metrics import average_precision_score, roc_auc_score
models = panel.default_models()
X, y = panel.make_xy(lab); y = y.astype(int)

# BEFORE: the naive split many notebooks use: random 80/20 over rows (months and clients mixed)
rng = np.random.default_rng(42)
is_test = rng.random(len(lab)) < 0.2
naive = {}
for name, make in models.items():
    p = make().fit(X[~is_test], y[~is_test]).predict_proba(X[is_test])[:, 1]
    t = lab[is_test].assign(s=p)
    naive[name] = {"p@50 (per month avg)": panel.monthly_precision_at_k(t, "s", 50),
                   "ap": average_precision_score(y[is_test], p), "auc": roc_auc_score(y[is_test], p)}
naive = pd.DataFrame(naive).T

# AFTER: honest splits on the 4 development months
DEV = pd.to_datetime(''' + DEV_MONTHS + ''')
r_time, _ = panel.rolling_backtest(lab, DEV, models)
r_grp, _ = panel.rolling_backtest(lab, DEV, models, group_holdout=True)
honest = pd.concat({"time split": r_time.groupby("method")[["p@50", "ap", "auc"]].mean(),
                    "time + client holdout": r_grp.groupby("method")[["p@50", "ap", "auc"]].mean()})
print("BEFORE (random row split):"); print(naive.round(3).to_string())
print("\\nAFTER (rolling time split, and time + client holdout):"); print(honest.round(3).to_string())

# SEALED month: features from May 2026, outcome June 2026. Opened once, here, with settings frozen in ML-08.
SEALED = ["2026-05-01"]
r_sealed, _ = panel.rolling_backtest(lab, SEALED, models)
r_sealed_grp, _ = panel.rolling_backtest(lab, SEALED, models, group_holdout=True)
print("\\nSEALED month 2026-05 -> outcome 2026-06:")
print(pd.concat({"time split": r_sealed.set_index("method"), "time + client holdout": r_sealed_grp.set_index("method")})
      [["n", "base_rate", "p@10", "p@50", "ap", "auc"]].round(3).to_string())
metrics = {"naive_random_split": naive.round(4).to_dict(orient="index"),
           "dev_time_split_mean": r_time.groupby("method")[["p@10", "p@50", "ap", "auc"]].mean().round(4).to_dict(orient="index"),
           "dev_time_client_mean": r_grp.groupby("method")[["p@10", "p@50", "ap", "auc"]].mean().round(4).to_dict(orient="index"),
           "sealed_2026_05": r_sealed.set_index("method")[["n", "base_rate", "p@10", "p@50", "ap", "auc"]].round(4).to_dict(orient="index"),
           "sealed_2026_05_client_holdout": r_sealed_grp.set_index("method")[["n", "base_rate", "p@10", "p@50", "ap", "auc"]].round(4).to_dict(orient="index")}
os.makedirs("work/outputs", exist_ok=True)
json.dump(metrics, open("work/outputs/validation_metrics.json", "w"), indent=1)
print("\\nMETRICS_JSON_START"); print(json.dumps(metrics)); print("METRICS_JSON_END")
''',
3: '''# Leakage audit on the final feature set
feats = list(X.columns)
print("1) Feature list contains none of the never-features:", not (set(feats) & set(panel.NEVER_FEATURES)))
print("   label-derived / future columns blocked:", panel.NEVER_FEATURES)
m = pd.Timestamp("2026-03-01"); tr, te = (lab.month < m).values, (lab.month == m).values
base_ap = average_precision_score(y[te], models["logreg"]().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1])

# 2) shuffled-label test: with no real signal, AP should collapse to about the base rate
y_shuf = rng.permutation(y[tr])
shuf_ap = average_precision_score(y[te], models["logreg"]().fit(X[tr], y_shuf).predict_proba(X[te])[:, 1])
# 3) planted leak: add next month's position. The audit must flag the jump.
X_leak = X.assign(pos_next=lab.pos_next.fillna(99).values)
leak_ap = average_precision_score(y[te], models["gbt"]().fit(X_leak[tr], y[tr]).predict_proba(X_leak[te])[:, 1])
# 4) snapshot fields from dim_content (export-day values). Does the model need them?
snap = ["log_search_volume", "competition", "cpc", "word_count", "keyword_token_count"] + [c for c in feats if c.startswith(("content_type_", "main_intent_"))]
nosnap_ap = average_precision_score(y[te], models["logreg"]().fit(X.drop(columns=snap)[tr], y[tr]).predict_proba(X.drop(columns=snap)[te])[:, 1])
audit = pd.DataFrame({"average precision (test 2026-03)": [base_ap, shuf_ap, leak_ap, nosnap_ap]},
                     index=["final features (logreg)", "2) shuffled labels", "3) planted leak: + pos_next", "4) without dim_content snapshot fields"])
print(f"base rate for this month: {y[te].mean():.4f}")
audit.round(4)
''',
4: '''print("The claim rewrite is in the markdown above. Numbers it cites come from sections 2 and 3 of this notebook.")
''',
},
# ------------------------------------------------------------------------------------------
"w07_action_playbook": {
1: SETUP + '''
# Final model: the ML-08 winner (highest mean average precision on the development months = gradient-boosted
# trees), refit on every labeled month, scores the newest month (outcome not known yet)
FINAL = "gbt"
models = panel.default_models()
X, y = panel.make_xy(lab); y = y.astype(int)
final = models[FINAL]().fit(X, y)
cur = df[df.is_scoring_month == 1].copy()
Xc, _ = panel.make_xy(cur)
Xc = Xc.reindex(columns=X.columns, fill_value=0.0)
cur["p_top3_next"] = final.predict_proba(Xc)[:, 1]
cur["reason_codes"] = cur.apply(panel.reason_codes, axis=1)

def action(r):
    if r.days_top3 > 0 and r.gap_to_top3 <= 2:
        return "protect + polish: tighten title/intro, add internal links, no big rewrites"
    if r.gap_to_top3 <= 2:
        return "push: refresh facts/examples, add internal links from strong pages"
    if r.imps_growth >= np.log(1.25):
        return "expand: demand is rising, cover the missing subtopics"
    return "monitor"

cur["action"] = cur.apply(action, axis=1)
# Confidence from the model probability, downgraded one level for low volume or a volatile position
level = np.select([cur.p_top3_next >= 0.5, cur.p_top3_next >= 0.3], [2, 1], 0)
level = level - ((cur.imps < 300) | (cur.pos_std > 3)).astype(int)
cur["confidence"] = pd.Series(np.clip(level, 0, 2), index=cur.index).map({2: "high", 1: "medium", 0: "low"})
queue_raw = cur.sort_values("p_top3_next", ascending=False)
# Per-client cap: no single site can take over the review list (max 10 pages per client)
CAP = 10
queue = (queue_raw.assign(client_rank=queue_raw.groupby("client_hash_id").cumcount() + 1)
         .query("client_rank <= @CAP").drop(columns="client_rank").reset_index(drop=True))
queue.index += 1
print(f"Uncapped top 50 comes from {queue_raw.head(50).client_hash_id.nunique()} clients; "
      f"with a cap of {CAP} per client it covers {queue.head(50).client_hash_id.nunique()} clients.")
print(f"Scoring month {cur.month.max():%Y-%m} -> predicting {cur.month.max() + pd.offsets.MonthBegin(1):%Y-%m}; {len(cur):,} candidates")
queue.head(25)[["content_hash_id", "pos", "best_day_pos", "pos_delta_1", "imps", "p_top3_next", "reason_codes", "action", "confidence"]].round(3)
''',
2: '''print("Action mix in the top 50:"); print(queue.head(50).action.value_counts().to_string())
print("\\nAction mix in the top 200:"); print(queue.head(200).action.value_counts().to_string())
print("\\nConfidence mix in the top 50:"); print(queue.head(50).confidence.value_counts().to_string())
print(f"\\nTop 50 spread over {queue.head(50).client_hash_id.nunique()} clients (pseudonymized).")
''',
3: '''# Rows a human must look at before acting: low volume or volatile positions in the top 50
flag = queue.head(50)
needs_check = flag[(flag.imps < 300) | (flag.pos_std > 3)]
print(f"{len(needs_check)} of the top 50 need an extra human check (low volume or volatile position).")
''',
4: '''# Monitoring: the backtest gives the expected range; alert when a month falls outside it
DEV = pd.to_datetime(["2025-10-01", "2025-11-01", "2025-12-01", "2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01"])
hist_res, _ = panel.rolling_backtest(lab, DEV, {FINAL: models[FINAL]})
panel.ensure_page_month(con)
mon = hist_res.pivot_table(index="month", columns="method", values="p@50")
mon["base_rate"] = hist_res.groupby("month").base_rate.first()
share = con.sql("""SELECT strftime(month, '%Y-%m') AS month, AVG((pos <= 3)::INT) AS panel_top3_share
                   FROM page_month WHERE imps >= 50 GROUP BY 1""").df().set_index("month")
mon = mon.join(share)
print(mon.round(3).to_string())
fig, ax = plt.subplots(figsize=(7.5, 3.5))
mon[[FINAL, "rule"]].plot(ax=ax, marker="o"); mon["base_rate"].plot(ax=ax, ls="--", color="grey", label="base rate")
ax.set_ylabel("precision@50 (within month)"); ax.set_title("Monthly precision@50: model vs rule vs base rate"); ax.legend()
plt.tight_layout(); plt.show()
''',
5: '''import json
os.makedirs("work/outputs", exist_ok=True); os.makedirs("work/figures", exist_ok=True)
export = queue.head(200)[["content_hash_id", "pos", "best_day_pos", "imps", "p_top3_next", "reason_codes", "action", "confidence"]]
export.to_csv("work/outputs/action_queue.csv", index_label="rank")          # gitignored: it is data
fig.savefig("work/figures/monthly_precision.png", dpi=150)
summary = {"scoring_month": f"{cur.month.max():%Y-%m}", "candidates": int(len(cur)),
           "top50_actions": queue.head(50).action.value_counts().to_dict(),
           "top50_confidence": queue.head(50).confidence.value_counts().to_dict(),
           "monitoring_p50": mon.round(4).reset_index().to_dict(orient="records")}
json.dump(summary, open("work/outputs/playbook_summary.json", "w"), indent=1)
print("Wrote work/outputs/action_queue.csv (top 200), work/outputs/playbook_summary.json, work/figures/monthly_precision.png")
print("PLAYBOOK_JSON_START"); print(json.dumps(summary)); print("PLAYBOOK_JSON_END")
''',
},
# ------------------------------------------------------------------------------------------
"capstone": {
1: SETUP + '''
print("Question: of pages ranking just outside the top 3 (avg position 3-20) this month, which will average a top-3 position next month?")
''',
2: '''print(con.sql("SELECT COUNT(*) AS daily_rows, MIN(report_date) AS first_day, MAX(report_date) AS last_day FROM fact_daily").df().to_string(index=False))
panel.ensure_page_month(con)
shift = con.sql("""SELECT strftime(month, '%Y-%m') AS month, AVG((pos <= 3)::INT) AS share_in_top3, MEDIAN(pos) AS median_pos
                   FROM page_month WHERE imps >= 50 GROUP BY 1 ORDER BY 1""").df().set_index("month")
fig1, ax = plt.subplots(figsize=(7.5, 3.2))
shift.loc["2025-08":, "share_in_top3"].plot(ax=ax, marker="o", color="#C44E52")
ax.set_ylabel("share of pages in top 3"); ax.set_title("Panel-wide: share of pages (>=50 impressions) averaging a top-3 position")
plt.tight_layout(); plt.show()
print(lab.groupby(lab.month.dt.strftime("%Y-%m")).label_top3_next.agg(["size", "mean"]).tail(8).round(4).to_string())
''',
3: '''print("Numeric features:", panel.NUMERIC_FEATURES)
print("Categorical:", panel.CATEGORICAL_FEATURES)
print("Never used as features:", panel.NEVER_FEATURES)
import inspect; print(inspect.getsource(panel.rule_score))
''',
4: '''import json
models = panel.default_models()
DEV = pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01"])
r_dev, _ = panel.rolling_backtest(lab, DEV, models)
r_sealed, sealed_scored = panel.rolling_backtest(lab, ["2026-05-01"], models)
r_sealed_grp, _ = panel.rolling_backtest(lab, ["2026-05-01"], models, group_holdout=True)
table = pd.concat({"dev months (Jan-Apr 2026), time split": r_dev.groupby("method")[["base_rate", "p@10", "p@50", "ap", "auc"]].mean(),
                   "sealed month (May 2026), time split": r_sealed.set_index("method")[["base_rate", "p@10", "p@50", "ap", "auc"]],
                   "sealed month, time + client holdout": r_sealed_grp.set_index("method")[["base_rate", "p@10", "p@50", "ap", "auc"]]}).round(3)
print(table.to_string())
fig2, ax = plt.subplots(figsize=(7.5, 3.2))
piv = r_dev.pivot_table(index="month", columns="method", values="p@50")[["rule", "logreg", "gbt"]]
piv.plot(kind="bar", ax=ax, rot=0, color=["#999999", "#4C72B0", "#55A868"]); ax.set_ylabel("precision@50")
ax.set_title("Precision@50 by development month"); plt.tight_layout(); plt.show()
print("CAPSTONE_JSON_START"); print(json.dumps({"table": table.reset_index().to_dict(orient="records"),
      "dev_by_month": r_dev.round(4).to_dict(orient="records")})); print("CAPSTONE_JSON_END")
''',
5: '''# Limits, quantified: how much does performance swing month to month?
spread = r_dev.groupby("method")["p@50"].agg(["min", "max"])
print("precision@50 range across development months:"); print(spread.round(2).to_string())
''',
6: '''X, y = panel.make_xy(lab); y = y.astype(int)
final = models["gbt"]().fit(X, y)        # ML-08 winner by development-month average precision
cur = df[df.is_scoring_month == 1].copy()
Xc, _ = panel.make_xy(cur); Xc = Xc.reindex(columns=X.columns, fill_value=0.0)
cur["p_top3_next"] = final.predict_proba(Xc)[:, 1]
cur["reason_codes"] = cur.apply(panel.reason_codes, axis=1)
top = cur.sort_values("p_top3_next", ascending=False).head(15)
top[["pos", "best_day_pos", "pos_delta_1", "imps", "p_top3_next", "reason_codes"]].reset_index(drop=True).round(3)
''',
7: '''import base64, io
os.makedirs("work/figures", exist_ok=True)
fig1.savefig("work/figures/panel_top3_share.png", dpi=150)
fig2.savefig("work/figures/p50_by_month.png", dpi=150)
codes = cur.sort_values("p_top3_next", ascending=False).head(50).reason_codes.str.split("|").explode().value_counts()
fig3, ax = plt.subplots(figsize=(6, 2.8)); codes[::-1].plot.barh(ax=ax, color="#4C72B0")
ax.set_title("Reason codes in the top 50 of the live queue"); plt.tight_layout(); plt.show()
fig3.savefig("work/figures/reason_codes_top50.png", dpi=150)
print("Saved figures to work/figures/ for the deployed paper.")
''',
},
}

CODE["w04_signal_audit"] = {
1: STARTER_SETUP + """
cols = ["impressions_90d", "ctr", "avg_position", "word_count", "days_since_last_update", "content_age_days"]
print(df[cols].describe(percentiles=[.5, .9, .99]).T[["mean", "50%", "90%", "99%", "max"]].round(2).to_string())
fig, axes = plt.subplots(1, 3, figsize=(11, 3))
for ax, c in zip(axes, ["impressions_90d", "ctr", "word_count"]):
    np.log1p(df[c].fillna(0)).plot.hist(bins=50, ax=ax, title=f"log1p({c})")
plt.tight_layout(); plt.show()
""",
2: """def verdict(effect, ok, small=0.05):
    return "CONFIRMED" if ok and abs(effect) >= small else ("MIXED" if abs(effect) < small else "OPPOSITE")
pos = df[(df.avg_position > 0) & (df.impressions_90d >= 100)]
rho = pos.avg_position.corr(pos.ctr, method="spearman")
print(f"#1 'Better position -> higher CTR': Spearman(position, CTR) = {rho:.3f} -> {verdict(rho, rho < 0)}")
wc = df.groupby("trend_direction").word_count.median()
eff = (wc["up"] - wc["down"]) / wc["down"]
print(f"#2 'Longer content grows': median words up {wc['up']:.0f} vs down {wc['down']:.0f} ({eff:+.1%}) -> {verdict(eff, eff > 0)}")
fresh = df.assign(stale=df.days_since_last_update >= 180).groupby("stale").declining.mean()
eff3 = fresh[True] - fresh[False]
print(f"#3 'Stale pages decline more': decline rate stale {fresh[True]:.1%} vs fresh {fresh[False]:.1%} ({eff3:+.1%} pts) -> {verdict(eff3, eff3 > 0)}")
""",
3: """# FlyRank's 'stale_visible_page' reason code assumes stale pages that still get traffic are decline risks
flag = (df.days_since_last_update >= 180) & (df.impressions_90d >= 500)
vis = df[df.impressions_90d >= 500]
r = vis.assign(flag=flag[vis.index]).groupby("flag").declining.agg(["size", "mean"]).round(3)
print("Decline rate among visible pages (>=500 impressions), flagged vs not:"); print(r.to_string())
print("Per-client check (share of clients where flagged pages decline more):",
      round((vis.assign(flag=flag[vis.index]).groupby(["client_id", "flag"]).declining.mean().unstack().dropna()
             .pipe(lambda t: (t[True] > t[False]).mean())), 2))
""",
4: """print("See the markdown above. Numbers come from sections 2-3.")
""",
}
CODE["w03_feature_leakage_check"] = {
1: STARTER_SETUP + """
feat = pd.DataFrame(index=df.index)
for c in ["impressions_90d", "clicks_90d", "sessions_90d"]:
    feat[f"log_{c}"] = np.log1p(df[c])
feat["ctr"] = df.ctr
feat["avg_position"] = df.avg_position.where(df.avg_position > 0)      # 0 = no data, not rank 0
feat["has_position"] = (df.avg_position > 0).astype(int)
feat["word_count"] = df.word_count
feat["has_word_count"] = df.word_count.notna().astype(int)             # missingness follows content_type
feat["content_age_days"] = df.content_age_days
feat["days_since_last_update"] = df.days_since_last_update
feat["engagement_rate"] = df.engagement_rate
feat = feat.join(pd.get_dummies(df.content_type, prefix="type", dtype=float)).join(pd.get_dummies(df.main_intent, prefix="intent", dtype=float))
print(feat.shape); feat.describe().T[["count", "mean", "50%"]].round(2).head(12)
""",
2: """notes = pd.DataFrame({"missing_share": feat.isna().mean().round(3)}).head(11)
notes["available_before_prediction?"] = ["yes (90d window)"] * 3 + ["yes", "yes", "yes", "yes (metadata)", "yes", "yes", "yes", "yes"]
notes
""",
3: """from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit
y = df.declining.values
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42).split(feat, y, df.client_id))
def ap(X):
    m = HistGradientBoostingClassifier(random_state=42).fit(X.iloc[tr], y[tr])
    return average_precision_score(y[te], m.predict_proba(X.iloc[te])[:, 1])
X_leak1 = feat.assign(trend_pct=df.trend_pct)                                         # label is computed from it
X_leak2 = feat.assign(imp_change=np.log1p(df.impressions_last_30d) - np.log1p(df.impressions_prev_30d))  # same window as the label
res = pd.Series({"clean feature vector": ap(feat), "+ trend_pct (label source)": ap(X_leak1),
                 "+ last30 vs prev30 impressions (label window)": ap(X_leak2)}).round(3)
print(f"client-holdout average precision, base rate {y[te].mean():.3f}:"); print(res.to_string())
""",
4: """excluded = pd.DataFrame([
    ("trend_direction / trend_pct", "the label is computed from them"),
    ("impressions_last_30d / impressions_prev_30d (and clicks, sessions)", "they define the trend window, so the label is inside them"),
    ("content_id / client_id", "pseudonymized IDs: grouping only"),
    ("age_tier, freshness_tier, *_tier", "duplicates of numeric columns already in the vector"),
    ("provider_used / model_used", "production metadata, not a page signal")], columns=["field", "why excluded"])
excluded
""",
}


def load_text(stem):
    p = TEXT_DIR / f"{stem}.md"
    if not p.exists():
        return {}
    parts = re.split(r"^## @(\w+)\s*$", p.read_text(), flags=re.M)
    return {k: v.strip() for k, v in zip(parts[1::2], parts[2::2])}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


def build(stem):
    path = NB_DIR / f"{stem}.ipynb"
    nb = json.load(open(path))
    text = load_text(stem)
    cells, sec = [], 0
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "markdown" and src.startswith("# "):
            src = re.sub(r"github/kavinsrith/[\w-]+/blob", f"github/{REPO}/blob", src)
            if "intro" in text:
                src = src.split("> Working with an AI")[0].rstrip() + "\n\n" + text["intro"]
            cells.append(md(src)); continue
        if c["cell_type"] == "markdown" and src.startswith("## Self-check"):
            if "selfcheck" in text:
                src = text["selfcheck"]
            if "closing" in text:
                cells.append(md(text["closing"]))
            cells.append(md(src)); continue
        if c["cell_type"] == "markdown" and re.match(r"## \d", src):
            sec = int(re.match(r"## (\d)", src).group(1))
            head = src.strip().split("\n\n")[0] + "\n\n" + "\n\n".join(src.strip().split("\n\n")[1:2])
            body = text.get(str(sec), "")
            cells.append(md(head + ("\n\n" + body if body else ""))); continue
        if c["cell_type"] == "code":
            cells.append(code(CODE[stem].get(sec, "# (no code needed for this section)\n").strip() + "\n")); continue
        cells.append(c)
    nb["cells"] = cells
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"c{i:02d}"
    nb.setdefault("metadata", {}).setdefault("colab", {})["provenance"] = []
    json.dump(nb, open(path, "w"), indent=1, ensure_ascii=False)
    print("built", path.relative_to(ROOT))


def apply_text(stem):
    """Insert markdown from nb_text/<stem>.md into an EXECUTED notebook without touching code or outputs."""
    path = NB_DIR / f"{stem}.ipynb"
    nb = json.load(open(path))
    text = load_text(stem)
    out = []
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "markdown" and src.startswith("# ") and "intro" in text:
            c["source"] = src.split("\n\n")[0] + "\n\n" + src.split("\n\n")[1] + "\n\n" + text["intro"]
        elif c["cell_type"] == "markdown" and re.match(r"## \d", src):
            sec = re.match(r"## (\d)", src).group(1)
            parts = src.strip().split("\n\n")
            c["source"] = parts[0] + "\n\n" + parts[1] + ("\n\n" + text[sec] if sec in text else "")
        elif c["cell_type"] == "markdown" and src.startswith("## ML-12") :
            continue                                    # re-added below from text["closing"]
        elif c["cell_type"] == "markdown" and src.startswith("## Self-check"):
            if "closing" in text:
                out.append(md(text["closing"]))
            if "selfcheck" in text:
                c["source"] = text["selfcheck"]
        out.append(c)
    nb["cells"] = out
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"c{i:02d}"
    json.dump(nb, open(path, "w"), indent=1, ensure_ascii=False)
    print("text applied", path.relative_to(ROOT))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--text":
        for stem in args[1:]:
            apply_text(stem)
    else:
        for stem in (args or list(CODE)):
            build(stem)
