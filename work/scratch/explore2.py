import os; os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import subprocess, sys, os, time
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "duckdb", "huggingface_hub"], check=True)
if not os.path.isdir("/content/repo"):
    subprocess.run(["git", "clone", "-q", "-b", "scratch", "https://github.com/kavinsrith/flyrank-ml-track", "/content/repo"], check=True)
else:
    subprocess.run(["git", "-C", "/content/repo", "pull", "-q"], check=True)
sys.path.insert(0, "/content/repo/work/scripts")
import importlib, panel; importlib.reload(panel)
import pandas as pd, numpy as np
t = time.time(); con = panel.connect(); print("OUT download+connect s", round(time.time() - t))
print("OUT fact rows", con.sql("select count(*), min(report_date), max(report_date) from fact_daily").fetchall())
print("OUT sumpos check", con.sql("""select corr(gsc_sum_position, gsc_avg_position*gsc_impressions), avg(gsc_sum_position/nullif(gsc_impressions,0)), avg(gsc_avg_position) from fact_daily where month='2026-03' and gsc_impressions>0""").fetchall())
t = time.time(); df = panel.build_dataset(con, use_cache=False); print("OUT build s", round(time.time() - t))
print("OUT page_month", con.sql("select count(*), count(distinct client_hash_id), min(month), max(month) from page_month").fetchall())
print("OUT dataset rows", len(df), "clients", df.client_hash_id.nunique(), "pages", df.content_hash_id.nunique(), "pos rate", round(df.label_top3_next.mean(), 4))
g = df.groupby(df.month.dt.strftime("%Y-%m")).agg(n=("label_top3_next", "size"), pos=("label_top3_next", "sum"), clients=("client_hash_id", "nunique"))
print("OUT by month\n" + g.to_string())
df["band"] = pd.cut(df.pos, [3, 4, 5, 7, 10, 15, 20])
print("OUT by band\n" + df.groupby("band", observed=True).label_top3_next.agg(["size", "mean"]).round(4).to_string())
for fl in (0, 20, 50, 100):
    print("OUT floor", fl, round(((df.pos_next <= 3) & (df.imps_next >= fl)).mean(), 4))
print("OUT next missing share", round(df.pos_next.isna().mean(), 3), "has prior", round(df.has_prior_month.mean(), 3))
df["rule"] = panel.rule_score(df)
for k in (10, 50):
    print("OUT rule P@", k, round(panel.monthly_precision_at_k(df, "rule", k), 3), "random", round(df.groupby("month").label_top3_next.mean().mean(), 3))
print("OUT per-client positives top share", round(df.groupby("client_hash_id").label_top3_next.sum().sort_values(ascending=False).head(5).sum() / df.label_top3_next.sum(), 3))
print("OUT nulls\n" + df[panel.NUMERIC_FEATURES].isna().mean().round(3).to_string())
print("OUT DONE")
