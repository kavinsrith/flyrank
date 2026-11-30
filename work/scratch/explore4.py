import os; os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import sys, subprocess, time; sys.path.insert(0, "/content/repo/work/scripts")
subprocess.run(["git", "-C", "/content/repo", "pull", "-q"], check=True)
import importlib, panel; importlib.reload(panel)
import pandas as pd, numpy as np
pd.set_option("display.width", 200)
con = panel.connect(); t = time.time(); df = panel.build_dataset(con, use_cache=False); print("OUT build", round(time.time()-t))
months = ["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01"]
t = time.time(); res, sc = panel.rolling_backtest(df, months, panel.default_models()); print("OUT bt", round(time.time()-t))
print("OUT time split\n" + res.pivot_table(index="month", columns="method", values=["p@10", "p@50"]).round(3).to_string())
print("OUT mean\n" + res.groupby("method")[["p@10", "p@50", "ap", "auc"]].mean().round(3).to_string())
res2, _ = panel.rolling_backtest(df, months, panel.default_models(), group_holdout=True)
print("OUT time+client mean\n" + res2.groupby("method")[["p@10", "p@50", "ap", "auc"]].mean().round(3).to_string())
print("OUT DONE")
