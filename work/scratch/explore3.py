import os; os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import sys; sys.path.insert(0, "/content/repo/work/scripts")
import subprocess; subprocess.run(["git", "-C", "/content/repo", "pull", "-q"], check=True)
import importlib, panel; importlib.reload(panel)
import pandas as pd, numpy as np
pd.set_option("display.width", 200)
con = panel.connect(); df = panel.build_dataset(con)
top = df.groupby("client_hash_id").label_top3_next.sum().sort_values(ascending=False).head(6).index
codes = {c: f"C{i+1}" for i, c in enumerate(top)}
df["cl"] = df.client_hash_id.map(codes).fillna("other")
t = df.pivot_table(index=df.month.dt.strftime("%y-%m"), columns="cl", values="label_top3_next", aggfunc="sum").fillna(0).astype(int)
print("OUT positives by month x top clients\n" + t.tail(10).to_string())
n = df.pivot_table(index=df.month.dt.strftime("%y-%m"), columns="cl", values="label_top3_next", aggfunc="size").fillna(0).astype(int)
print("OUT candidates by month x top clients\n" + n.tail(10).to_string())
con.execute("CREATE OR REPLACE TABLE pm_all AS SELECT * FROM page_month")
q = con.sql("""select strftime(month,'%y-%m') m, count(*) n, avg((pos<=3)::int) top3_share, median(pos) med_pos, sum(imps) imps
               from page_month where imps>=50 group by 1 order by 1""").df()
print("OUT all pages by month (imps>=50)\n" + q.tail(8).to_string())
d = con.sql("""select report_date, count(*) rows, sum(gsc_impressions) imps, avg(case when gsc_impressions>0 then gsc_avg_position end) pos
               from fact_daily where report_date between '2026-04-20' and '2026-05-15' group by 1 order by 1""").df()
print("OUT daily around May\n" + d.to_string())
print("OUT DONE")
