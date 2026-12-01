# Top-3 Breakthrough Queue

**Which pages break into Google's top 3 next month?** This project ranks every page sitting at positions 3-20 by how likely it is to average a top-3 position next month, then turns the top of that list into a short, reason-coded review queue for content editors.

**Paper:** [kavinsrith.github.io/flyrank-ml-track](https://kavinsrith.github.io/flyrank-ml-track/) · **Data:** FlyRank ML Internship warehouse (79M daily rows, pseudonymized) · **Stack:** Python, DuckDB, scikit-learn, Colab

## What it does, and for whom

A content team might have ~70,000 pages ranking just outside the top 3 and time to review about 50 a month. Pages in the top 3 get most of the clicks, so the useful question is *which near-misses are closest to tipping over*. This project answers that every month with:

- a **ranked queue** of candidate pages, capped at 10 per client so one big site can't take over the list
- a **reason code** on every row (`close_to_top3`, `touched_top3_this_month`, `position_improving`, `impressions_rising`)
- a **confidence label** and a suggested action, usually *protect + polish* (tighten title and intro, add internal links, no big rewrites)

It's built for SEO and content leads, with a human checking every row before anything changes on a site. It doesn't forecast traffic, and it doesn't claim that editing a page causes it to move.

## Architecture

```mermaid
flowchart LR
    A[HF warehouse<br/>78.8M daily rows] -->|snapshot_download once| B[(DuckDB<br/>Parquet views)]
    B --> C[page-month panel<br/>positions 3-20, 100+ impressions]
    C --> D[features from month M<br/>24 columns, leakage-checked]
    C --> E[label from month M+1<br/>avg position ≤ 3, 50+ impressions]
    D --> F{rolling monthly<br/>backtest}
    E --> F
    F --> G[v1: rule baseline]
    F --> H[v2: gradient-boosted trees]
    H --> I[review queue<br/>scores + reason codes<br/>+ confidence + 10/client cap]
    G -. fallback if v2 trails .-> I
```

All the shared logic lives in one module, [`work/scripts/panel.py`](work/scripts/panel.py): downloading the data, building the panel, features, the rule, backtesting and metrics. Each notebook imports it, so every week's numbers come from the same code.

## Setup (about 10 minutes)

**1. Get data access.** Make a free [Hugging Face](https://huggingface.co) account, open [`FlyRank/internship-warehouse`](https://huggingface.co/datasets/FlyRank/internship-warehouse), click *Agree and access* (approval is instant), then create a **Read** token under *Settings → Access Tokens*.

**2a. Colab (easiest, no install).** Open any notebook in the table below in Colab (*File → Open notebook → GitHub* and paste this repo's URL). Add your token under the key icon (*Secrets*) as `HF_TOKEN`, switch on notebook access, then *Runtime → Run all*. The first cell clones the repo and downloads the release (~1.2 GB) once per session.

**2b. Local.** Python 3.10+:

```bash
git clone https://github.com/kavinsrith/flyrank-ml-track
cd flyrank-ml-track
pip install -r requirements.txt
export HF_TOKEN=hf_your_read_token        # never commit this
jupyter lab work/notebooks/               # or run the usage example below
```

Data is cached in `~/fr_warehouse` (set `FR_DATA_DIR` to change it). Nothing from the dataset is ever written into the repo, and CI fails any commit that tries.

## Usage

**Rerun the whole study:** run the notebooks in order. Each one is executed and committed with its outputs, so you can also just read them on GitHub.

| Notebook | What you get |
|---|---|
| [`w01_research_question`](work/notebooks/w01_research_question.ipynb) | The question and the lane |
| [`w02_ml_task_framing`](work/notebooks/w02_ml_task_framing.ipynb) | Task type, label, metric |
| [`w03_data_contract`](work/notebooks/w03_data_contract.ipynb) | Grain, time windows, data-quality checks |
| [`w04_baseline_score`](work/notebooks/w04_baseline_score.ipynb) | The v1 rule and its top-20 |
| [`w05_model`](work/notebooks/w05_model.ipynb) | v2 models vs the rule, feature importance, errors |
| [`w06_validation_audit`](work/notebooks/w06_validation_audit.ipynb) | Split comparison, sealed month, leakage audit |
| [`w07_action_playbook`](work/notebooks/w07_action_playbook.ipynb) | The July 2026 queue, human review, monitoring |
| [`capstone`](work/notebooks/capstone.ipynb) | Paper figures and results end to end |

**Use the module directly**, for example to backtest and build a queue:

```python
import sys; sys.path.insert(0, "work/scripts")
import panel as P

con = P.connect()                      # downloads the release once, opens DuckDB views
df = P.build_dataset(con)              # page-month panel: features + label_top3_next

# 1) Backtest: v1 rule vs v2 models, month by month
metrics, scored = P.rolling_backtest(df, ["2026-03", "2026-04"], P.default_models())
print(metrics.groupby("method")[["p@10", "p@50", "ap"]].mean().round(3))

# 2) Score the newest month and build a capped review queue
train, live = P.labeled(df), df[df.is_scoring_month == 1].copy()
X_tr, y_tr = P.make_xy(train)
X_live, _ = P.make_xy(live)
X_live = X_live.reindex(columns=X_tr.columns, fill_value=0)
model = P.default_models()["gbt"]().fit(X_tr, y_tr.astype(int))
live["score"] = model.predict_proba(X_live)[:, 1]
live["why"] = live.apply(P.reason_codes, axis=1)
queue = live.sort_values("score", ascending=False).groupby("client_hash_id").head(10).head(50)
print(queue[["client_hash_id", "content_hash_id", "pos", "score", "why"]])
```

**Rebuild the paper:** `python work/scripts/make_paper_figures.py && python work/scripts/build_paper.py` writes `docs/index.html`, which GitHub Pages serves.

## Results: v2 eval

**v1** is the rule `-(position - 3) + 1[improved 1+ spots] + 1[hit the top 3 on any day]`. **v2** is gradient-boosted trees on 24 features, chosen by a selection rule fixed before testing. Every model trains only on months before the one it's scored on.

| Evaluation | Base rate | Method | P@10 | P@50 | Avg. precision |
|---|---|---|---|---|---|
| Dev months (Jan-Apr 2026), rolling split | 2.2% | v1 rule | 0.175 | 0.160 | 0.101 |
| | | **v2 trees** | **0.275** | **0.250** | **0.137** |
| Sealed month (May → Jun 2026), opened once | 1.6% | **v1 rule** | **0.40** | **0.40** | 0.107 |
| | | v2 trees | 0.10 | 0.18 | 0.122 |
| Unseen clients (dev months) | | **v1 rule** | | | **0.112** |
| | | v2 trees | | | 0.094 |

What this means:

- On the dev months, v2 finds more breakthroughs at the top of the list (P@10 0.275 vs 0.175) and ranks the whole list better.
- On the sealed month, v2 still ranked the full list better, but the rule had more hits in its top 50. Logistic regression (also tested) landed in between, with the best sealed-month average precision (0.139).
- A random 80/20 split would have reported average precision 0.365 for the same model, **2.7x** the honest number, which is why every evaluation here is split by time.
- The leakage audit passed: shuffled labels drop to the base rate, and a deliberately planted leak jumps to 0.991, so the audit is able to catch one.
- In the monthly backtest, v2 beat the rule on P@50 in 6 of 8 months.

Full numbers are in [`work/outputs/validation_metrics.json`](work/outputs/validation_metrics.json) and [`work/outputs/playbook_summary.json`](work/outputs/playbook_summary.json).

## Limitations

1. **The rule can win at the top of the list.** It beat v2 in the top 50 on the sealed month. The queue falls back to the rule if v2 trails it for two months in a row.
2. **It doesn't transfer to new clients.** On sites the model never saw, the rule is about as good, so use the rule for a brand-new client.
3. **A regime shift dominates.** In spring 2026 the share of pages in the top 3 fell from ~9% to 0.6% across every client at once, likely a Google update or a Search Console reporting change. No ranking can find breakthroughs that aren't happening.
4. **Decision support, not causation.** There's no edit log and no experiment, so the queue says where to look, not that working on a page makes it rise.
5. **Hard cutoff at position 3.** A low-volume page drifting from 3.05 to 2.95 counts as a breakthrough. 28 of the current top 50 are flagged for low volume or a volatile position.
6. **One panel of sites.** These are associations in one pseudonymized dataset, not claims about how Google ranks pages.

## Data and safety

Only pseudonymized IDs and aggregates appear anywhere in this repo: no client names, domains, URLs or queries. The data stays on Hugging Face under its [data-use terms](DATA_USE.md), and `.gitignore` plus CI block datasets from being committed.

## Credits

Built on the [FlyRank ML Internship dataset](https://flyrank.ai) and starter repo (original README kept in [`STARTER.md`](STARTER.md)). By [Kavin Sritharan](https://www.linkedin.com/in/kavin-sritharan). Code under MIT ([`LICENSE`](LICENSE)).
