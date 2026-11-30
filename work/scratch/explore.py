import subprocess, sys, os
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "duckdb", "huggingface_hub"], check=True)
from google.colab import userdata
TOK = None
for _n in ("HF_TOKEN", "HF_Token", "hf_token"):
    try:
        TOK = userdata.get(_n); break
    except Exception:
        pass
from huggingface_hub import HfApi
api = HfApi(token=TOK)
info = api.dataset_info("FlyRank/internship-warehouse", files_metadata=True)
tot = 0
for s in info.siblings:
    tot += s.size or 0
    if "month=" not in s.rfilename or s.rfilename.endswith("0.parquet"):
        print(f"FILE {s.rfilename} {(s.size or 0)/1e6:.1f}MB")
print("NFILES", len(info.siblings), "TOTAL_MB", round(tot/1e6))
import duckdb
con = duckdb.connect()
con.execute(f"CREATE OR REPLACE SECRET hf (TYPE huggingface, TOKEN '{TOK}')")
REL = "hf://datasets/FlyRank/internship-warehouse"
for t, p in [("dim_clients", f"{REL}/dim_clients.parquet"), ("dim_content", f"{REL}/dim_content.parquet"),
             ("fact_sample", f"{REL}/fact_content_daily_performance_sample.parquet"),
             ("fact_query", f"{REL}/fact_content_query_90d.parquet")]:
    try:
        d = con.sql(f"DESCRIBE SELECT * FROM read_parquet('{p}')").fetchall()
        print("SCHEMA", t, "|", ", ".join(f"{r[0]}:{r[1]}" for r in d))
    except Exception as e:
        print("ERR", t, str(e)[:200])
print("DONE")
