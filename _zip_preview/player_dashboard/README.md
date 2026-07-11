# ⚽ Player Performance & Playing-Style Clustering Dashboard

Built on the **real Kaggle "Football Data from Transfermarkt" dataset**
(https://www.kaggle.com/datasets/davidcariboo/player-scores). Engineers
per-90 metrics from real match appearances, clusters players into
data-driven "playing styles" with K-Means, and presents everything in a
polished, interactive Streamlit dashboard.

## Project structure

```
player_dashboard/
├── .streamlit/
│   └── config.toml          # dark theme config
├── data/
│   ├── players.csv          # real Transfermarkt player bios (~50k players)
│   ├── appearances.csv      # real per-match stats (~1.9M rows)
│   └── competitions.csv     # league/competition metadata
├── data_loader.py           # loads + validates the CSVs with pandas
├── feature_engineering.py   # builds per-90 metrics per player
├── clustering.py            # StandardScaler + KMeans + PCA + auto-labeling
├── app.py                   # Streamlit dashboard (main entry point)
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. Use the sidebar to filter by league,
position, age, and minimum minutes played, and to choose the number of
clusters (k).

## ⚠️ A note on what's really in this data

Transfermarkt's public dataset tracks **goals, assists, minutes played,
and cards** per match — it does **not** include shots, tackles,
interceptions, key passes, or pass completion (that requires proprietary
event-tracking data, e.g. Opta/StatsBomb). So the clustering here is
genuinely built from what's available:

- `goals_per90`
- `assists_per90`
- `goal_contributions_per90` (goals + assists)
- `cards_per90` (yellow + red×2 — a discipline signal)
- `avg_minutes_per_match` (durability / starter vs. impact-sub role)

Per-90 rates are computed from appearances since **2023-07-01** by default
(recent form, not full career blend) — this cutoff lives in
`feature_engineering.py` (`active_since` parameter) if you want to widen
or narrow the window.

If you later get access to a richer stats provider, the same pipeline
structure (load → aggregate → per-90 → scale → cluster) still applies —
just extend `FEATURE_COLUMNS_FOR_CLUSTERING` in `feature_engineering.py`.

## Pipeline explained

1. **Load** — `data_loader.py` reads `players.csv`, `appearances.csv`, and
   `competitions.csv` with `pandas.read_csv` (using `usecols` to keep the
   ~1.9M-row appearances file manageable), parses dates, and coerces/clips
   numeric columns.
2. **Engineer features** — `feature_engineering.py` filters to recent
   appearances, aggregates totals per player, computes per-90 rates, and
   joins in league names and market value.
3. **Cluster** — `clustering.py` standardizes features with
   `StandardScaler`, runs `KMeans`, reduces to 2D with `PCA`, and
   auto-generates a human-readable style label per cluster (e.g. "High
   goals & goal contributions") from which stats are most above average.
4. **Visualize** — `app.py` wires it into a dark-themed Streamlit
   dashboard: KPI cards, a PCA cluster scatter, cluster-size and
   goals-vs-assists charts, a filterable player table with a correlation
   heatmap, a radar-chart player-vs-cluster comparison, and elbow/silhouette
   diagnostics for choosing k.

## Dashboard look & feel

- Custom dark theme (`.streamlit/config.toml`) with a teal/amber accent
  palette
- Gradient "hero" header banner
- Styled KPI metric cards (players in view, avg goals/90, avg assists/90,
  avg market value)
- Consistent transparent-background Plotly styling across every chart
  (scatter, bar, radar, line) so it reads as one cohesive dashboard
  instead of default-theme charts bolted together
- Tabbed layout with icons: 📊 Cluster Overview · 🔎 Player Explorer ·
  🆚 Player Comparison · 📈 Diagnostics

## Regenerating / replacing the dataset

The dataset in `data/` is the real one you provided. If Kaggle releases an
updated version, just re-download and overwrite `players.csv` /
`appearances.csv` / `competitions.csv` — `data_loader.py` uses `usecols`
so it'll keep working as long as those column names are unchanged. If a
column is renamed, `data_loader.py` will raise a clear error naming the
missing column.
