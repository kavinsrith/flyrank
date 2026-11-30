import os; os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import sys, subprocess, time; sys.path.insert(0, "/content/repo/work/scripts")
subprocess.run(["git", "-C", "/content/repo", "pull", "-q"], check=True)
import importlib, panel; importlib.reload(panel)
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
pd.set_option("display.width", 200)
con = panel.connect(); df = panel.build_dataset(con, use_cache=False); lab = panel.labeled(df)
TUNE = ["2025-10-01", "2025-11-01", "2025-12-01"]
lr = lambda C, cw: (lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(max_iter=3000, C=C, class_weight=cw)))
gb = lambda **kw: (lambda: HistGradientBoostingClassifier(random_state=42, **kw))
models = {
  "lr_C0.5_bal": lr(0.5, "balanced"), "lr_C0.05_bal": lr(0.05, "balanced"), "lr_C0.5_none": lr(0.5, None),
  "gb_default": gb(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0),
  "gb_shallow": gb(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=1000, l2_regularization=5.0),
  "gb_shallow_bal": gb(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=1000, l2_regularization=5.0, class_weight="balanced"),
}
t = time.time(); res, _ = panel.rolling_backtest(lab, TUNE, models); print("OUT t", round(time.time() - t))
print("OUT tune folds mean\n" + res.groupby("method")[["p@10", "p@50", "ap", "auc"]].mean().round(3).to_string())
# ablation: without client context features
keep = panel.NUMERIC_FEATURES[:]
panel.NUMERIC_FEATURES = [f for f in keep if not f.startswith("client_") and f != "pos_vs_client_median"]
res2, _ = panel.rolling_backtest(lab, TUNE, {"lr_noctx": lr(0.5, "balanced"), "gb_shallow_noctx": models["gb_shallow"]})
print("OUT no client ctx\n" + res2.groupby("method")[["p@10", "p@50", "ap", "auc"]].mean().round(3).to_string())
panel.NUMERIC_FEATURES = keep
print("OUT DONE")
