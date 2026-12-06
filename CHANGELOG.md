# Changelog

## Version history

Rebuilt from the saved notebook versions, in date order. Versions that were not kept (01 v2–v3, 02 v2–v3, 03 v2–v4) are covered by the first saved version. The dashboard was `04_live_dashboard` and the incident model `05_incident_escalation` until the final swap.

### First pipeline (October)

* **00\_history:** 2000–2021 races from the Jolpica F1 database dump, about 410 extra races. They have lap times, positions and retirements but no SC flags, tires or weather, so neutralised laps are inferred (the whole field slows down sharply) and the rule is checked against the real 2023–2025 race-control labels. Saves the driver laps and a `race_id → track` table, so a circuit keeps one key across eras (e.g. San Marino and Emilia Romagna GP \= Imola)  
* **00b\_season\_2026:** every finished 2026 race from OpenF1, with real race-control labels (SC, VSC, red flag), tires and weather in 01's column names; races are cached, so re-running after a race weekend only downloads the new race  
* **01\_data\_cleaning:**  
  * reads the Mendeley files and maps their columns to standard names through an alias list (`MANUAL_OVERRIDES` for fixes); pre-built "SC in next N laps" columns are set aside so they can't leak  
  * fixes types (lap times in any format → seconds, flags → 0/1, tire compound names), removes duplicates, invalid laps, testing sessions and races under 10 laps, and sets impossible values to missing  
  * fills missing values using only earlier laps (weather, tire life, compound, position)  
  * appends the 2000–2021 races (00) and 2026 races (00b)  
  * builds one row per race per lap: SC / VSC / red flags, re-inserted laps missing for the whole field (red flags), race-state aggregates  
  * targets: `y_within_h` and `y_at_k` for 1–10 laps ahead, lead time and the type of the next event; a grid row (lap 0\) so lap-1 incidents can be predicted  
  * splits by season: 2000–21 history, 2022–24 train, 2025 validation, 2026 test; laps already under SC are not scored  
  * optional FastF1 section for red flags (off at first)  
* **02\_feature\_engineering:**  
  * track history: events per race, per-lap hazard, hazard by race phase, restart risk, street circuits  
  * lap-1 / Turn-1 risk, driver incident rates (DNFs that caused an SC, race-control incident notes), wet \<-\> dry tire switches and rain, gaps between cars (cars within 1 s, DRS/Overtake trains)  
  * leakage control: rates fitted on training races only, leave-one-race-out for training rows, shrunk toward the average (empirical Bayes)  
* **03\_model:**  
  * GRU hazard network (1 layer, 16 units, about 3,400 weights) with 10 hazard outputs, so P(within h) can never go down as h grows  
  * pre-trained on 2000–2021 with the features every era has, then fine-tuned on 2022–24, early stopping on 2025, 5-seed ensembles  
  * baselines: track base rate and LightGBM  
  * evaluation: PR-AUC per horizon, alarm threshold, lead time, false alarms; final models retrained on 2022–25 and tested on 2026

### Commenting pass (early November): 00b v2, 01 v4, 02 v4, 03 v5

* Every section got a step-by-step "What just happened" explanation and every function a docstring; long one-line expressions were split into readable steps  
* No change to results

### Feedback experiments and the live dashboard (early November)

* **03 v6:** Section 10, model comparison: normal GRU vs GRU \+ synthetic races (noisy, slightly stretched copies of every training race with an event) vs GRU \+ a random dummy feature, with permutation importance of every feature against the dummy  
  * As per feedback  
* **04 live dashboard v1** (for the 2026 Las Vegas GP): runs the GRU during a race from OpenF1, rebuilding 01/02's features after every lap; "replay" mode for finished races, and a fallback to the race clock \+ track history when live data is blocked; saves every lap's predictions  
  * Live mode not used: OpenF1 blocks live data without a paid account, so replay mode is used instead  
* **02 v5:** Section 7b, yellow flags and incident notes from race control (OpenF1 from 2023, FastF1 for 2022): yellow / double yellow on the lap, sectors still under yellow, recent yellows, incident notes; each feature group is used only if it covers at least 95% of races since 2022  
* **03 v7:** the yellow-flag features are hidden during pre-training, like the other modern-only features  
* **04 v2:** when OpenF1 blocks everything during a live session, the dashboard starts from `RACE_START_UTC` and keeps retrying  
* **04 v3:** yellow flags in the dashboard features and chart  
* **03 v8:** Section 11, deeper GRU: 1 vs 2 vs 3 layers and a wider 2-layer version, with seed spread and learning curves (deeper did not help; wider overfitted)  
* **04 v4:** loads the multi-layer comparison models

### More data and stopped cars (mid November)

* **00c\_sprints:** every sprint race 2023–2026 from OpenF1 as extra data (`race_id` ends in `_sprint`), split by season like the Grands Prix  
* **01 v5:** adds the sprints  
* **02 v6:**  
  * Section 7c, stopped cars from OpenF1 car speed: at or below 30 km/h for 3 s or more, not a pit stop, not the grid / a red flag / the finish (many cars at once), counted on the leader's lap  
  * sprints get every feature but never feed the track / driver rates (a sprint is a third of a race)  
* **03 v9:**  
  * sprints in training, extra targets (retirements, yellow flags, stopped cars in the next 1–10 laps)  
  * features below the random dummy cut  
  * new Attention GRU: 2 GRU layers \+ causal attention over earlier laps \+ the extra heads  
  * Section 10 trains five versions, one change at a time  
* **04 v5:** works with the Attention GRU; finds stopped cars live and adds a stop to the latest lap as soon as it happens (2026 Las Vegas: two cars stopped 44 s before the SC)

### Race remaining and the incident model (late November)

* **00c v2:** VSC matched in both wordings ("VIRTUAL SAFETY CAR DEPLOYED" until 2025, "VSC DEPLOYED" in 2026); v1 missed the 2023–24 sprint VSCs  
* **03 v10:**  
  * new race-remaining output: P(at least one more SC / VSC / red flag before the finish). The precursor analysis of 119 events showed that 3+ laps before an event the race looks normal, so "within 5 laps" can only be predicted weakly  
  * feature cut turned off (`DROP_BELOW_DUMMY = False`): it looked \+0.05 better on 2025 but equal on 2026, so it was fitted to 2025  
  * fewer versions (v8 features → \+ stopped cars → Attention GRU), sprints kept  
  * seed spread and race bootstrap on 2026 too  
* **05\_incident\_escalation** (new): when a car stops or a yellow flag comes out, P(nothing / VSC / SC or red flag) within 3 minutes, updated 0–60 s after the alert  
  * gradient boosting vs simple rules, OpenF1 2023–26 Grands Prix and sprints  
  * optional practice and qualifying incidents (red flag \= track needed neutralising) as extra training data  
  * lead time in seconds before race control  
* **04 v6:** three panels: next laps, race remaining and the live incident alert; `score_race()` checks the warnings after the race  
* **06\_results** (new): every figure and table for the report from the saved files, plus small extra experiments on the incident model

### Final submission (end of November)

* Code review of every notebook: same header (Data Sources / Problems / Purpose / Tasks / Output), markdown before the code instead of "What just happened", all code commented, no errors or warnings on a full run  
* 04 and 05 swapped (04 incident model, 05 dashboard) and version numbers dropped from the notebook names; 03 v8/v9 experiments rebuilt in 03 Section 12  
* Label fixes: VSC matched in both wordings and red flags end at "SESSION RESUMED" (00b, 00c, 05); the Mendeley SC column (`IsSafetyCar`) is now used (01)  
* Leaks removed in 01: the Mendeley author's model-output columns, and the grid row taking lap-1 values  
* FastF1 limited to 2022 (2023–25 now needs an F1 login); the download loop waits out the hourly limit  
* 06: environment table, figure index, reports zip, fig01 redrawn (Grands Prix only, line at 2022\)  
* Added `run_all.py` (single entry point), `README.md,` ‘CHANGELOG.md’, and a pinned `requirements.txt`