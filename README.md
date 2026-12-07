# Turbofan maintenance decision support (NASA C-MAPSS FD001)

From sensor readings to a maintenance decision: predict an engine's remaining useful life (RUL), check how far that prediction can be trusted, and compare maintenance policies by simulated cost, including spare-parts lead time.

> **The data are simulated (NASA C-MAPSS) and every cost is a hypothetical modelling assumption.** The results show how the method behaves in a simulation. They are not evidence of real-world savings.

## In one paragraph

Using 100 simulated run-to-failure turbofan engines (subset FD001), I built a pipeline in which every split is made by engine, never by row, so no engine appears in both training and evaluation. I compared simple RUL models, measured how reliable the predictions are (the safety margins under-cover in mid-life, which I report rather than hide), and simulated maintenance policies. In the simulation, a policy that triggers maintenance from the predicted RUL cost about a third less than the best fixed-interval policy and came close to a perfect-foresight benchmark. When spare parts take longer to arrive, keeping a spare in stock becomes cheaper than ordering on demand (a crossover at roughly 20 cycles of lead time under the assumed costs). The model itself is deliberately simple: the value of this project is the evaluation discipline and the decision layer, not leaderboard accuracy.

## Key results

| Question | Result |
|---|---|
| Do the sensors carry information beyond engine age? | Yes. Cross-validated RMSE 41.7 (constant guess), 28.7 (age only), 18.8 (14 sensors, gradient boosting) |
| Accuracy on the official FD001 test set (last recorded cycle, 100 engines) | Gradient boosting: RMSE 17.2, MAE 12.1, NASA score 892. Linear: RMSE 20.6, MAE 16.4, NASA score 1224 (true RUL capped at 125) |
| How reliable is a 90% one-sided RUL lower bound? | Overall coverage 92 to 94% on 20 holdout engines, but only about 83 to 87% where true RUL is below 100 cycles, and the worst single engine was covered 43 to 52% of the time. Not a guarantee |
| Predictive vs fixed-interval maintenance (failure costs 5x a planned replacement, 20 holdout engines) | 5.12 vs 7.69 cost units per 1,000 cycles, with no failures in either. Perfect-foresight benchmark: 4.90 |
| Does the conclusion depend on the cost assumption? | Predictive was 27 to 39% cheaper than the best fixed interval for failure costs of 2x to 20x |
| When does holding a spare beat ordering on demand? | Between 15 and 30 cycles of lead time, under an assumed holding cost of 0.001 per cycle |

## Data and provenance

- **Source:** NASA Prognostics Center of Excellence, *Turbofan Engine Degradation Simulation* (C-MAPSS). Download: https://data.nasa.gov/docs/legacy/CMAPSSData.zip. The dataset page states that no licence is specified.
- **Simulated, not real.** The engines were generated with the C-MAPSS turbofan simulation. This is not real aircraft maintenance data.
- **Citation:** A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08, Denver, 2008.
- **FD001:** 100 training engines run to failure (20,631 rows, lifetimes 128 to 362 cycles, mean 206.3) and 100 test engines that stop before failure (13,096 rows), with one operating condition and one fault mode (high-pressure compressor degradation).
- The data files are not included in this repository. Download them and place `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` in `data/raw/`.

Audit findings: no missing values, no duplicates, all cycles contiguous (cleaner than any real fleet). Seven columns are exactly constant (`op_3`, `s_1`, `s_5`, `s_10`, `s_16`, `s_18`, `s_19`), leaving 15 sensors that vary.

## Method

- **Splits by engine.** The 100 training engines are split 60 / 20 / 20 (fit / calibration / holdout, fixed seed). Model comparison uses 5-fold cross-validation over whole engines. The holdout engines were not used to choose any setting. The official test set was evaluated once at the end.
- **Target.** RUL, capped at 125 cycles, because early in life nothing distinguishes 300 cycles left from 200. The cap is a modelling choice.
- **Sensors.** Chosen using only the fit engines: 12 sensors drift in the same direction in every engine, 2 more (`s_9`, `s_14`) drift in opposite directions in different engines but improved cross-validated error (RMSE 21.6 to 18.8; I did not investigate why), and `s_6` was dropped (two distinct values). Smoothing sensors over the last 5 to 30 cycles did not help and got worse for longer windows.
- **Models.** Linear regression, random forest and gradient boosting, always compared against a constant guess and an age-only baseline. Preprocessing is fitted inside each training fold.
- **Metrics.** RMSE, MAE and the asymmetric NASA score (late predictions are penalised more than early ones).
- **Uncertainty.** A one-sided 90% lower bound on RUL: prediction minus a margin set from over-prediction errors on separate calibration engines.
- **Maintenance simulation.** Each engine's real simulated life is replayed. Policies: run to failure, fixed interval, predictive (replace when the predicted RUL is at or below a threshold for 3 consecutive cycles) and a perfect-foresight benchmark. Interval and threshold are tuned on 80 engines (out-of-fold predictions) and evaluated on the 20 holdout engines. Costs are per 1,000 operating cycles.

## Results

### Model comparison (5-fold CV over 60 fit engines, all cycles, RUL capped at 125)

| Model | RMSE | MAE |
|---|---|---|
| Constant (training mean) | 41.7 | 37.0 |
| Age only (cycle) + linear | 28.7 ± 1.7 | 21.6 ± 0.8 |
| 12 sensors + linear | 22.4 ± 1.4 | 17.3 ± 1.5 |
| 12 sensors + random forest | 21.7 ± 2.1 | 16.7 ± 1.4 |
| 12 sensors + gradient boosting | 21.6 ± 1.9 | 16.3 ± 1.4 |
| 14 sensors + linear | 20.9 ± 1.1 | 16.3 |
| 14 sensors + gradient boosting | 18.8 ± 1.7 | 13.5 ± 0.8 |

Differences among the three 12-sensor models are smaller than the fold-to-fold spread and should not be read as a ranking. The two models also disagree by metric: linear has the better NASA score in cross-validation, gradient boosting the better RMSE, which is why the final comparison is made on simulated cost.

### Uncertainty

The overall coverage of the 90% lower bound looks fine, but half of the rows are in the capped, early-life stage where the bound is trivially safe. Where true RUL is below 100 cycles, coverage is about 83% (linear) and 87% (gradient boosting) on the holdout and about 79% in out-of-fold tests on the 80 development engines. Making the margin depend on the predicted life stage did not improve this. Errors are engine-specific (the worst engine is covered only 43 to 52% of the time), so rows from one engine are not independent and the formal conformal guarantee does not apply. **The bounds are empirical, not guaranteed.**

### Maintenance policy simulation (20 holdout engines, failure = 5x planned replacement)

| Policy | Tuned setting | Cost per 1,000 cycles |
|---|---|---|
| Run to failure | none | 24.37 |
| Fixed interval | every 130 cycles | 7.69 |
| Predictive, linear | RUL <= 30 for 3 cycles | 5.22 |
| Predictive, gradient boosting | RUL <= 15 for 3 cycles | 5.12 |
| Perfect foresight (benchmark) | none | 4.90 |

The gradient-boosting policy had no failures and wasted about 10 cycles of remaining life per engine; the fixed-interval policies wasted 56 to 85 cycles depending on the failure cost.

![Policy cost](docs/fig_policy_cost.png)

Zero failures among 20 engines does not mean the failure rate is zero.

![Engine example](docs/fig_engine_example.png)

### Spare-parts lead time

Two strategies: order the part when the trigger fires (the part arrives after the lead time) or keep a spare in stock (replace immediately, pay a holding cost of 0.001 per cycle). Holding a spare adds exactly 1.0 cost unit per 1,000 cycles in this setup.

![Lead time](docs/fig_leadtime.png)

With long lead times, ordering on demand forces the trigger to fire earlier, where predictions are less reliable, so waste and failures increase.

## Limitations

- **Simulated data, one easy subset.** FD001 has one operating condition and one fault mode. FD002 to FD004 were not evaluated.
- **Hypothetical costs.** Conclusions depend on the assumed failure cost, planned cost, holding cost and lead times. Failure cost and lead time are varied; holding cost is a single assumed value.
- **Small sample.** 100 engines in total and 20 in the holdout. Differences of a few RMSE points are within noise.
- **Uncertainty bounds under-cover** in the stages that matter and are not guaranteed (see above).
- **Simplified maintenance model.** Replacement is instantaneous once a part is available, predictions are available every cycle, one spare is held per engine (no pooled stock or reorder-point model), and crew capacity and maintenance-induced failures are ignored.
- **Simple models.** Sequence models were not tried, and accuracy is not the claim of this project.
- **Evaluation hygiene.** Tuning used only the 80 development engines. The holdout was examined repeatedly for sensitivity analyses but no setting was changed afterwards. The official test set was evaluated once.

## Relation to enterprise maintenance workflows (conceptual)

The decision logic corresponds to a simplified maintenance process: condition is monitored, a maintenance need is identified from the predicted RUL, a maintenance notification is proposed, a maintenance order is prepared, spare parts are checked or ordered (lead time), and the work is scheduled and recorded. This repository does **not** integrate with any enterprise system (SAP or otherwise) and does not produce messages tested against one. It only shows the analytical step that could feed such a workflow.

## Reproduce

```
py -3.13 -m pip install -r requirements.txt
py -3.13 -m pytest tests -q
py -3.13 scripts/inspect_fd001.py        # data audit
py -3.13 scripts/check_split.py          # RUL labels and engine split
py -3.13 scripts/eda_fd001.py            # sensor analysis (fit engines only)
py -3.13 scripts/baseline_fd001.py       # model comparison
py -3.13 scripts/window_fd001.py         # does smoothing help?
py -3.13 scripts/uncertainty_fd001.py    # 90% lower bound, holdout coverage
py -3.13 scripts/uncertainty_stage_fd001.py
py -3.13 scripts/policy_fd001.py         # maintenance policy costs
py -3.13 scripts/leadtime_fd001.py       # spare-parts lead time
py -3.13 scripts/benchmark_fd001.py      # official test set, run once
py -3.13 scripts/make_figures_fd001.py   # figures in docs/
```

## Repository layout

```
src/cmapss/    data loading and audit, features, metrics, conformal margins, policies, experiment set-up
scripts/       one script per analysis step (above)
tests/         24 unit tests (no NASA data needed)
docs/          figures used in this README
data/raw/      NASA files (not included)
```

## Acknowledgement

Data: NASA Prognostics Center of Excellence data repository and the C-MAPSS authors cited above. Check the dataset page for current terms of use.
