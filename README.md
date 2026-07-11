# FIFA Player Performance and Playing-Style Dashboard

This project is an interactive Streamlit dashboard that analyzes football players using the Transfermarkt Kaggle dataset. It loads real player and match appearance data, engineers per-90 performance metrics, groups players with K-Means clustering, and presents the results through filters, charts, diagnostics, and player comparison views.

## Project overview

The repository is built around a simple analytics pipeline:

1. Load player, appearance, and competition data from CSV files.
2. Clean and validate the dataset.
3. Create player-level performance features such as goals per 90 and assists per 90.
4. Standardize the features and cluster players by playing style.
5. Visualize the output in an interactive dashboard.

## Workflow

### 1. Data loading

`data_loader.py` reads the three required CSV files from the `data/` folder:

- `players.csv`
- `appearances.csv`
- `competitions.csv`

During loading, the script:

- checks that each required file exists
- selects only the needed columns
- parses dates
- converts numeric columns safely
- fills missing values where needed

### 2. Feature engineering

`feature_engineering.py` transforms raw match appearances into player-level metrics. It:

- filters appearances to recent seasons using `active_since="2023-07-01"`
- aggregates minutes, goals, assists, and cards per player
- removes very low-minute samples using a 900-minute threshold
- computes per-90 metrics
- merges player profile and league details back into the final feature table

The main clustering features are:

- `goals_per90`
- `assists_per90`
- `goal_contributions_per90`
- `cards_per90`
- `avg_minutes_per_match`

### 3. Clustering

`clustering.py` takes the engineered features and:

- standardizes them using `StandardScaler`
- applies `KMeans` to create playing-style clusters
- reduces the data to 2D with `PCA` for visualization
- assigns a human-readable label to each cluster based on standout metrics

### 4. Dashboard rendering

`app.py` is the Streamlit entry point. It:

- loads the engineered feature dataset with caching
- applies sidebar filters for league, position, age, minutes, and cluster count
- reruns clustering on the filtered dataset
- renders charts, tables, cluster summaries, player comparison, and diagnostics

## How It Works

The application follows a straightforward pipeline from raw CSV files to interactive analysis.

```mermaid
flowchart TD
    A[Run app.py with Streamlit] --> B[Initialize UI and sidebar]
    B --> C[load_features]
    C --> D[build_player_features]
    D --> E[load_data]
    E --> F[Load players.csv appearances.csv competitions.csv]
    F --> G[Clean validate and parse data]
    G --> H[Aggregate player stats]
    H --> I[Compute per-90 metrics]
    I --> J[Merge player and league metadata]
    J --> K[Return feature table to app.py]
    K --> L[Apply sidebar filters]
    L --> M[Scale clustering features]
    M --> N[Run K-Means]
    N --> O[Generate cluster labels]
    O --> P[Apply PCA for 2D visualization]
    P --> Q[Render charts tables and diagnostics]
    Q --> R[User changes filters]
    R --> L
```

### How the flow works

1. `app.py` starts the Streamlit dashboard and builds the page layout.
2. `load_features()` calls `build_player_features()` and caches the processed dataset.
3. `data_loader.py` loads `players.csv`, `appearances.csv`, and `competitions.csv`.
4. `feature_engineering.py` cleans the raw data, filters recent appearances, aggregates player totals, and computes per-90 metrics.
5. The processed player table is sent back to `app.py`.
6. The dashboard filters the dataset based on league, age, position, minutes, and cluster count.
7. `clustering.py` scales the selected features, runs K-Means, labels clusters, and applies PCA.
8. Streamlit renders the overview charts, player explorer, comparison view, and diagnostics.
9. Every user filter change repeats the analysis on the filtered player subset.

## Architecture

The project is split into focused modules so each stage of the pipeline has a clear responsibility.

```mermaid
flowchart LR
    A[app.py<br/>Streamlit UI] --> B[feature_engineering.py<br/>Build player features]
    B --> C[data_loader.py<br/>Load and validate CSV files]
    B --> D[clustering.py<br/>Scale features and cluster players]
    C --> E[(players.csv)]
    C --> F[(appearances.csv)]
    C --> G[(competitions.csv)]
    D --> H[Cluster labels]
    D --> I[PCA coordinates]
    B --> J[Per-90 feature table]
    J --> A
    H --> A
    I --> A
```

### Architecture explanation

- `app.py` is the entry point and controls the user interface, filtering, and visualization.
- `data_loader.py` is responsible for reading source files and basic validation.
- `feature_engineering.py` transforms raw match data into player-level metrics used by the dashboard.
- `clustering.py` standardizes those metrics, runs K-Means, and prepares PCA coordinates for visualization.
- The `data/` folder acts as the raw data layer for the whole project.
- Streamlit sits on top of the pipeline and recomputes the clustered view whenever the user changes filters.

## Repository structure

```text
.
|-- app.py
|-- clustering.py
|-- data_loader.py
|-- feature_engineering.py
|-- requirements.txt
|-- README.md
|-- data/
|   |-- players.csv
|   |-- appearances.csv
|   `-- competitions.csv
`-- player_dashboard.zip
```

## Dashboard sections

The Streamlit dashboard contains four main views:

- `Cluster Overview` for PCA cluster plots, cluster sizes, and profile summaries
- `Player Explorer` for the player table and feature correlation heatmap
- `Player Comparison` for radar-based player versus cluster-average analysis
- `Diagnostics` for elbow-method and silhouette-score evaluation

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the project

```bash
streamlit run app.py
```

After launch, open the local Streamlit URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Data requirements

Place the following files inside the `data/` folder before running the project:

- `players.csv`
- `appearances.csv`
- `competitions.csv`

Source dataset:
[Football Data from Transfermarkt - Kaggle](https://www.kaggle.com/datasets/davidcariboo/player-scores)

## Notes

- The project uses real metrics available in the Transfermarkt dataset, not event-level advanced stats.
- The clustering is based on recent form rather than full-career history.
- The output clusters are descriptive patterns, not fixed tactical truths.

## Future improvements

- add richer event-based features if a more detailed data provider is available
- support alternative clustering models such as hierarchical clustering or DBSCAN
- add model export or downloadable filtered player reports
- deploy the dashboard to Streamlit Community Cloud or another hosting platform
