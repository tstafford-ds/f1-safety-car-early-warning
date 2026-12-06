# F1 Safety Car Prediction

DATA 785 Deep Learning, final project.

Predicts Formula 1 neutralisations (Safety Car, Virtual Safety Car, red flag) with two methods:

* **Next laps** (lap model, 03): after every lap, the probability a neutralisation event starts in the next h laps.  
  * P(an SC / VSC / red flag starts within the next h laps)  
  * **Race remaining:** the probability a neutralisation event will happen during the remaining laps of the race, P(at least one more before the finish)  
  * Hazard GRU and Attention GRU, compared with a track base rate and LightGBM  
* **Incident alert** (incident model, 04): seconds after a car stops on track or a yellow flag comes out, the probability that it will become a neutralisation event.  
  * P(nothing / VSC / SC or red flag)  
  * Gradient boosting, compared with simple rules

Both models run together in a **live dashboard** (05) that can also replay any finished race.

**Note:** OpenF1 has live timing but requires a paid sponsor account. This version is designed to replay races, which only works outside the time of an F1 event.

## Data Sources

* **Mendeley:** *Multi-Season Formula 1 Lap Dataset with Race-Control-Based Safety Car Labels (2022-2025)*, T. R. Siam, Version 1, 16 February 2026, DOI [10.17632/djr8rnjtjp.1](https://data.mendeley.com/datasets/djr8rnjtjp/1), the main labelled data. Download it and put the file(s) in `data/raw/mendeley/`  
* **Jolpica F1:** lap times for 2000–2021, downloaded automatically by 00\. Free for non-commercial use  
* **OpenF1:** 2026 races, sprints, race control, car speed and position data, downloaded automatically by 00b, 00c, 02, 04 and 05\. Historical data is free; **live** data during a session needs an OpenF1 sponsor account  
* **FastF1:** red flags and an SC/VSC cross-check for the 2022 races in 01, downloaded automatically.  
  * **Note:** FastF1 race data for 2023–2025 now needs an F1 account login, so those red flags come from the Mendeley labels and the missing-lap pattern instead&nbsp;  
  * **Note:** FastF1 has a limited rate of downloads per hour. If 01 hits it, the notebook waits an hour and carries on by itself (finished races are cached in \`data/fastf1\_cache\`)&nbsp;

## Setup

*Untested outside of Google Colab.* I don't see a reason it would not work outside of Colab, but it is currently untested.

1. Copy the project to Google Drive as `MyDrive/F1_SC_Project` (every notebook mounts Drive and works in that folder; outside Colab it uses the current folder)  
2. Put the Mendeley file(s) in `data/raw/mendeley/`  
3. Open the notebooks in Google Colab. Packages missing from Colab are installed in the first cell (`!pip install -q fastf1`); to run locally, use `pip install -r requirements.txt`. Tested on Python 3.13 in Google Colab, with the package versions in `requirements.txt`  
4. Optional, for live data in 05: add `OPENF1_USERNAME` and `OPENF1_PASSWORD` to **Colab Secrets** (key icon on the left). Never put them in a notebook. Needs to be a paid sponsor account

## Quick Start (single entry point)

`run_all.py` runs every notebook below in order, saves each one with its outputs, and stops at the first error. It works on any OS, and all paths are relative to the project folder.

```
python run_all.py              # everything, 00 -> 06
python run_all.py --start 03   # resume from 03
```

In Colab (GPU runtime, recommended for 03):

```
from google.colab import drive; drive.mount("/content/drive")
%cd /content/drive/MyDrive/F1_SC_Project
!python run_all.py
```

**Key results:** every figure and table in the report is made by `06_results` (`reports/figures/`, `reports/tables/`).

## Run Order

`run_all.py` runs these in order; they can also be run one by one, top to bottom. Each one reads what the one before saved.

| Notebook | What it does | Main output |
| :---- | :---- | :---- |
| `00_history` | 2000–2021 races from Jolpica, with SC / red flag inferred from lap times | `data/raw/history/history_driver_laps.parquet` |
| `00b_season_2026` | finished 2026 races from OpenF1, real race-control labels | `data/raw/history/season_2026_driver_laps.parquet` |
| `00c_sprints` | sprint races from OpenF1 | `data/raw/history/sprints_driver_laps.parquet` |
| `01_data_cleaning` | cleans Mendeley 2022–25 \+ the races above, adds FastF1 labels, builds the race-lap table | `data/processed/` |
| `02_feature_engineering` | track history, lap-1 risk, driver risk, wet/dry, gaps, yellow flags, stopped cars, leakage check | `data/processed/race_laps_features.parquet`, feature config |
| `03_model` | lap model: GRU / Attention GRU, race remaining, seed spread, race bootstrap; feedback experiments | `models/`, `data/processed/predictions.parquet`, `v10_*.csv`, `model_comparison.csv`, `feature_importance_vs_dummy.csv`, `v9_comparison.csv` |
| `04_incident_escalation` | incident model: stops \+ yellow flags → P(nothing / VSC / SC or red) | `models/incident/`, `data/processed/incidents.parquet` |
| `05_live_dashboard` | live or replay dashboard with both models | `data/live/*_predictions.csv` |
| `06_results` | every figure and table for the report, including the feedback experiments from 03; library versions and a figure index | `reports/figures/`, `reports/tables/`, `reports_all.zip` |

**Before a full re-run**, delete the OpenF1 caches `data/raw/openf1_2026/` and `data/raw/openf1_sprints/` so the races are rebuilt with the current race-control parsing.

`00b` can be re-run after each race weekend; only new races are downloaded.

**Full rebuild:** everything in `data/processed`, `models` and `reports` is made by the nine notebooks, so the project can be wiped (keeping only the Mendeley files) and re-run from 00\. The feedback experiments (synthetic data, random dummy, sprints in/out, weak-feature cut) are rebuilt by the last section of 03 (`model_comparison.csv`, `feature_importance_vs_dummy.csv`, `v9_comparison.csv`); the file names are kept from the versions that first made them.

## Live Dashboard (05)

Set these in Section 1:

* `MODE = "replay"`: replays a finished race (`REPLAY_SEASON` at `EVENT`) lap by lap, as if it were live  
* `MODE = "live"`: updates every `REFRESH_SECONDS` during the race. If OpenF1 blocks real-time data (no sponsor account), the dashboard falls back to the race clock \+ track history and keeps trying live  
* After the race, `score_race()` (Section 10\) downloads the race again from OpenF1 and checks how early each SC / VSC / red flag was warned

## Folder Structure

```
F1_SC_Project/
├── 00_history.ipynb … 06_results.ipynb
├── run_all.py               runs every notebook in order
├── requirements.txt         package versions
├── README.md
├── CHANGELOG.md             what changed between versions
├── data/
│   ├── raw/
│   │   ├── mendeley/        Mendeley files (you add these)
│   │   ├── jolpica/         Jolpica dump (00)
│   │   ├── history/         driver laps from 00, 00b, 00c
│   │   ├── openf1_2026/     OpenF1 cache (00b)
│   │   └── openf1_sprints/  OpenF1 cache (00c)
│   ├── processed/           clean tables, features, predictions, comparisons
│   └── live/                dashboard prediction logs (05)
├── models/                  lap models (03)
│   └── incident/            incident model (04)
├── reports/
│   ├── figures/             PNG figures (06)
│   └── tables/              CSV tables (06)
└── reports_all.zip          zip of reports/ (06)
```

## Evaluation

* **Splits by season:** 2000–2021 history (pre-train) and 2022–2024 train, 2025 validation (every choice is made here), 2026 test (never used for any choice)  
* **Metric:** PR-AUC (events are rare), with a **race bootstrap** (whole races resampled) for error bars, and seed spread for training noise  
* All results, figures and tables are made by `06_results`

## Changelog

Notebook names no longer carry a version number (`_v#`); data and model file names were kept, so some still carry the version that made them (e.g. `v10_*.csv`, `v9_comparison.csv`). See `CHANGELOG.md` for what changed between versions.

## Licences

All have free options available that will run without any intervention other than downloading the Mendeley dataset.

* Jolpica F1 database: non-commercial use, cite in the report  
* OpenF1 and FastF1: see their sites for terms  
* Mendeley dataset: see its licence on the dataset page