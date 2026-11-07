# F1 Safety Car Early-Warning Model

> **Status: work in progress.** The full pipeline runs end to end and has been tested on the held-out 2026 season. Next steps are listed under [Roadmap](#roadmap).

After every lap of a Formula 1 race, this model estimates the probability that a **safety car, virtual safety car or red flag** will start within each of the next **1 to 10 laps**.

A few laps of warning matter. A neutralization makes pit stops much cheaper, so knowing the risk is rising helps a strategy team decide whether to stop now or stay out.

![Predicted risk during the 2026 Australian Grand Prix](figures/race_example_australia_2026.png)

*2026 Australian GP, from the unseen test season: the model's chance of an event within 5 laps (red line, GRU + history) climbs in the lap or two before each of the three neutralizations. Red lines mark when each event started; yellow marks neutralized laps.*

---

## Data

| Source | Seasons | Races | What it adds |
| --- | --- | --- | --- |
| [Jolpica F1](https://github.com/jolpica/jolpica-f1) (Ergast successor) | 2000–2021 | 410 | Lap times, positions, retirements. **No flags**, so labels are inferred (see below). |
| Mendeley labeled F1 dataset + [FastF1](https://github.com/theOehrly/Fast-F1) | 2022–2025 | 91 | Official SC / VSC / red-flag labels, tires, weather, race control |
| [OpenF1](https://openf1.org) API | 2026 | 19 | Every finished 2026 race, labeled from race-control messages |

That's about **520 races across 27 seasons** and about **570,000 driver-laps**.

**Inferring pre-2022 safety cars.** The historical data has no flags. When the safety car comes out, though, the whole field slows down sharply, so a lap is labeled neutralized when both the median and the 25th-percentile lap times fall well below that race's normal green-flag pace. I checked this rule against official race-control messages for 68 races from 2023–25:

- It found **98%** of real deployments (82 of 84).
- **88%** of the periods it flagged were real (70 of 80).

## Approach

**Features (90 per lap).** Each lap uses only information available by the end of that lap:
- **Track history:** events per race, per-lap hazard by race phase, restart risk, street circuits
- **Lap-1 risk:** how often this track has an opening-lap incident
- **Driver risk:** incident rates of the drivers still running
- **Wet–dry transitions:** rain starting or stopping, tire crossovers, a field on mixed tires
- **Gaps between cars:** cars within 1 s, DRS trains, close battles
- **Race state:** pace, gaps, retirements, weather

**Leakage control**
- Time-based split: **train 2022–24 · validate 2025 · test 2026**
- Track and driver rates are fitted on training races only. Training rows use leave-one-race-out rates, shrunk toward the average with empirical Bayes.
- 2026 was used once, for the final evaluation. Nothing was tuned on it.

**Model.** A small **GRU recurrent network** (3,418 parameters, 5-seed ensemble) reads the race lap by lap, as it would see it live.
- **Hazard output.** For each lap ahead, the network predicts the chance an event starts on that exact lap. These combine into P(event within h laps), so the 10-lap risk can never come out lower than the 5-lap risk.
- **Transfer learning.** The model is pre-trained on the 410 historical races using the 55 features every era has, then fine-tuned on 2022+ with all 90.
- **Final model.** Settings were chosen on 2025, then the model was retrained on 2022–25 and tested on 2026.

**Baselines**
- **Track base rate:** each track's historical per-lap rate
- **LightGBM:** one model per horizon on the same features, with no memory of earlier laps

## Results: 2026 test season (19 races, 37 neutralizations)

**PR-AUC** is the main score. A model with no skill scores the share of laps that have an event coming.

| Horizon | No-skill | Track base rate | LightGBM | GRU | **GRU + history** |
| --- | --- | --- | --- | --- | --- |
| 1 lap | 0.035 | 0.037 | 0.088 | 0.062 | **0.131** |
| 3 laps | 0.100 | 0.105 | 0.129 | 0.130 | **0.179** |
| 5 laps | 0.158 | 0.165 | 0.182 | 0.186 | **0.211** |
| 10 laps | 0.290 | 0.304 | 0.318 | 0.337 | **0.343** |

*All models were trained on 2022–25.*

![Test PR-AUC by horizon](figures/pr_auc_by_horizon_2026.png)

- **GRU + history beats every baseline at every horizon from 1 to 10 laps.** It's strongest at short range: 3.7× no-skill at 1 lap.
- **Pre-training on 2000–21 doubles 1-lap PR-AUC** (0.131 vs. 0.062 without it). Most of what the model knows comes from the historical races.
- **Its advantage shrinks at longer horizons.** Ten laps out, a neutralization is close to random.

**As an alarm.** The table shows the trade-off on 2026 when the alarm fires on a set share of green laps. The threshold is set on 2022–25, never on 2026.

| Alarm rate | Events warned ≥ 1 lap ahead | Median warning | False alarms per race |
| --- | --- | --- | --- |
| 5% | 51% | 1 lap | 1.5 |
| **10%** | **62%** | **2 laps** | **1.8** |
| 20% | 70% | 3 laps | 2.6 |

![Alarm trade-off](figures/alarm_tradeoff_2026.png)

### Honest caveats
- **2026 ran hot.** It had almost twice the training seasons' event rate: 29% of green laps had an event within 10 laps, against 15% in 2022–24. That was the first season under the new regulations, so it's a hard test.
- **The model mostly reacts to precursors.** It reacts to early signs of an incident (slowing cars, retirements, a gap opening up), so most warnings come 1–2 laps ahead. It can't forecast a crash 10 laps out, and nothing can.
- **The test season is small:** 37 events, so the percentages above are noisy.

## Repository

```
00_history.ipynb               Download 2000–2021 laps (Jolpica), infer SC laps, validate the rule
00b_season_2026_v2.ipynb       Download finished 2026 races (OpenF1) with real labels
01_data_cleaning_v4.ipynb      Merge all sources, clean, label each lap, assign splits
02_feature_engineering_v4.ipynb  Leakage-safe features, saved feature config
03_model_v5.ipynb              GRU hazard model, baselines, evaluation, final 2026 test, live prediction
figures/                       Plots used in this README
```

## How to run

Run the notebooks in order: `00 → 00b → 01 → 02 → 03`. They were built in Google Colab and save to a `F1_SC_Project` folder in Google Drive. Outside Colab they use the current folder.

```bash
pip install numpy pandas pyarrow matplotlib scikit-learn torch lightgbm fastf1 requests
```

Raw data and trained models aren't in this repo because they're large. The notebooks download everything again:
- Jolpica database dump
- OpenF1 API
- FastF1 cache
- Mendeley dataset (download separately and place in `data/raw/`)

`predict_live()` in notebook 03 loads the saved model and returns the risk after the latest lap of a race in progress.

## Roadmap

- [ ] **Yellow flags as precursor events.** Add sector and double-yellow flags from race-control messages, since a yellow often comes just before a safety car.
- [ ] **Model tuning.** Try deeper and wider networks with a systematic hyperparameter search, plus stronger regularization so the extra epochs don't overfit.
- [ ] **Results notebook.** One clean notebook that loads the saved predictions and metrics and tells the story with the final tables and charts.
- [ ] **Live dashboard.** Replay a race lap by lap, or follow one live through OpenF1, showing the risk curve and the alarm.

## Tools

Python · PyTorch · LightGBM · scikit-learn · pandas · NumPy · Matplotlib · FastF1 · OpenF1 · Google Colab

## Data credits

- Historical lap data: [Jolpica F1](https://github.com/jolpica/jolpica-f1) database dump, for non-commercial use
- 2026 data: [OpenF1](https://openf1.org)
- Timing data: [FastF1](https://github.com/theOehrly/Fast-F1)
- 2022–25 labels: the labeled F1 dataset published on Mendeley Data

*Personal project by Taylor Stafford, MS Data Science student at UNC Chapel Hill. Not affiliated with Formula 1 or any F1 team.*
