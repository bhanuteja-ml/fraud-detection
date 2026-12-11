# Fraud Detection with Operating-Point Analysis

A fraud-classification project built the way production fraud models are actually evaluated: time-based splits, leakage-safe pipelines, thresholds locked on validation data under an explicit false-positive budget, and final metrics reported on a later test period.

The data is synthetic. The evaluation discipline is the point.

## Why this project exists

Fraud detection is not an accuracy problem. At a 1% fraud rate, a model that calls every transaction legitimate is 99% accurate and catches nothing. The questions that matter are operational:

- At a false-positive rate the business can tolerate, how much fraud do we catch?
- How many alerts does that create per day, and what share of them are real?
- Are the predicted probabilities calibrated well enough to set policy on them?

This project answers those questions end to end on a synthetic transaction stream with a realistic ~1% fraud rate.

## Approach

**Data.** `fraud_detection/data.py` generates 200,000 seeded synthetic transactions over ~180 days. Features are things a scoring system would know at transaction time: amount and amount-vs-customer-history z-score, velocity counts (last hour / last day), device and merchant risk scores, new-device and international flags, failed attempts, distance from home, account age, merchant category, and channel. Fraud probability is a noisy function of those features plus a latent random effect that is deliberately *not* exposed as a feature — real fraud is never fully separable from observable fields, and the dataset should not pretend otherwise. A few interaction effects (velocity burst + unusual amount, very risky device) keep the problem from being purely linear.

**Split by time, not at random.** Train on the first 60% of the timeline, choose thresholds on the next 20%, report on the final 20%. A random split would let the model train on transactions from after some test transactions; production models never get that advantage.

**Leakage-safe pipelines.** Scaling and one-hot encoding live inside each scikit-learn `Pipeline`, fit on training data only. Two models are compared:

- Logistic regression (baseline)
- HistGradientBoosting

Neither uses class weights. With an explicit threshold chosen later, keeping the natural base rate preserves probability calibration.

**Operating point.** For each model, thresholds are swept on validation data and the operating point is the threshold that maximizes recall subject to **false-positive rate ≤ 2%**. That threshold is then locked and applied unchanged to the test period. The champion model is selected by validation PR-AUC (average precision), never by test metrics.

**Evaluation.** ROC-AUC and PR-AUC for ranking, Brier score and quantile reliability bins for calibration, full confusion counts at the locked threshold, permutation importance on test, and a business translation of the operating point into alerts/day.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Train, evaluate, write results/metrics.json and plots
python -m fraud_detection.evaluate

# Tests
pytest -q
```

Useful flags: `--n-transactions`, `--seed`, `--max-fpr`, `--transactions-per-day`, `--output-dir`.

## Results

Dataset: 200,000 transactions, 1,976 fraud (**0.99%**). Chronological split — train 120,000 (Jan 1–Apr 19, 2025), validation 40,000 (Apr 19–May 25), test 40,000 (May 25–Jun 29). Test fraud rate: 1.02%.

### Ranking quality

| Model | Validation ROC-AUC | Validation PR-AUC | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.9414 | 0.2740 | 0.9255 | 0.2683 | 0.00850 |
| HistGradientBoosting | 0.9369 | 0.2485 | 0.9171 | 0.2306 | 0.00876 |

Logistic regression is the champion (highest validation PR-AUC). That is a plausible outcome here, not a bug: the generator's signal is mostly additive, so a well-specified linear model is hard to beat, and the boosting model has less structure to exploit than it would on messier real data.

![Precision-recall curve](results/pr_curve.png)
![ROC curve](results/roc_curve.png)

### Operating point (FPR budget ≤ 2%, threshold locked on validation)

| Model | Locked threshold | Validation recall / precision / FPR | Test recall | Test precision | Test FPR |
|---|---:|---|---:|---:|---:|
| Logistic regression | 0.0770 | 50.4% / 20.4% / 1.97% | **51.6%** | **20.8%** | **2.02%** |
| HistGradientBoosting | 0.0646 | 48.9% / 19.8% / 1.98% | 49.4% | 19.0% | 2.16% |

Champion test confusion counts: 210 fraud caught, 197 missed, 799 false positives, 38,794 true negatives. Note the test FPR lands slightly above the 2% budget (2.02%) even though the threshold satisfied it on validation — that gap is normal sampling/drift noise, and the honest response is to report it, not to quietly re-tune the threshold on test data.

![Validation threshold sweep](results/threshold_sweep.png)

### Why accuracy is the wrong headline

At the test base rate of 1.02%, predicting "legitimate" for every transaction scores **98.98% accuracy** and catches zero fraud. The champion at its locked threshold scores **97.51% accuracy** — lower than doing nothing — while catching 51.6% of fraud. Any evaluation that leads with accuracy would rank the useless model above the useful one.

### Calibration

Both models are reasonably calibrated in the low-probability bins and slightly *underpredict* in the highest-risk decile (logistic regression: mean predicted 7.51% vs observed 7.95%; HistGradientBoosting: 7.09% vs 7.83%). Brier scores: 0.00850 (logistic regression) vs 0.00876 (boosting), against ~0.0101 for a constant base-rate predictor. Full bin tables are in `results/metrics.json`.

![Calibration curve](results/calibration_curve.png)

### What the operating point means operationally

Scaled to 1M transactions/day at the test base rate (an explicit volume assumption, not a property of the synthetic data):

| Quantity | Per day |
|---|---:|
| Expected fraud | 10,175 |
| Fraud caught | 5,250 |
| Fraud missed | 4,925 |
| False alerts | 19,975 |
| Total alerts | 25,225 |
| Alert precision | 20.8% (about 1 in 5 alerts is fraud) |

The uncomfortable number is the alert queue: a 2% false-positive rate sounds small until it is multiplied by ~990k legitimate transactions a day. In production, the FPR budget should be set from analyst review capacity and the cost of customer friction, not picked as a round number — the threshold sweep in this project is exactly the tool for having that conversation with numbers attached.

### Feature importance (permutation, test, drop in average precision)

| Feature | Importance |
|---|---:|
| amount_zscore_30d | 0.231 |
| is_new_device | 0.075 |
| txn_count_1h | 0.061 |
| device_risk_score | 0.051 |
| merchant_category | 0.044 |
| channel | 0.041 |
| distance_from_home_km | 0.033 |
| account_age_days | 0.029 |
| failed_attempts_24h | 0.023 |
| txn_count_24h | 0.016 |

Amount-vs-history and velocity/device signals dominate, which matches how card fraud actually presents. Read these importances with one caveat: on synthetic data they partly reflect the generator's own coefficients. They show the pipeline can recover signal, not that real fraud weights these fields identically.

## Project structure

```
fraud_detection/
  data.py       Synthetic generation + chronological split
  train.py      Leakage-safe model pipelines
  metrics.py    Threshold sweep, operating-point selection, calibration, business math
  evaluate.py   End-to-end run: metrics.json + plots
tests/          Data, metrics, and pipeline tests (10 tests)
results/        metrics.json and plots from the run reported above
.github/workflows/ci.yml
```

## Limitations

- **Synthetic data.** The generator is documented in `data.py`, but real fraud has adversarial drift (fraudsters adapt to controls), label delay (chargebacks arrive weeks later), richer features (device fingerprints, network/graph signals, merchant history), and customer-level repetition that this row-independent generator does not model.
- **No entity grouping.** Transactions here are independent rows. On real data, the same customer appears in train and test; a time split handles most of that, but grouped evaluation is worth adding.
- **The 2% FPR budget is illustrative.** A production budget comes from review capacity, loss rates, and customer-friction costs, and the threshold would be set by expected cost, not FPR alone.
- **No cost matrix.** Precision/recall treat all fraud as equal; production systems weight by transaction amount and expected loss.

## What production adds

Real-time feature computation with point-in-time correctness, score and calibration drift monitoring with alerting, delayed-label handling in training data, champion/challenger deployment, analyst feedback loops from case outcomes, and threshold policy reviewed against measured loss and review capacity. The evaluation structure here — time split, locked threshold, calibration check, operational translation — is the part that carries over unchanged.
