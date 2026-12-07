# Viva notes (for your preparation, not for submission)

## 5-minute walkthrough (use only the report and code)
1. Problem: binary classification of incidents per station call; probability, not label. (30 s)
2. Data: 99,998 rows; 7.9% dwell_time missing; 974 impossible temperatures fixed. (45 s)
3. Features: station-median imputation, passengers per dwell minute, cyclical time, drops. (45 s)
4. Models: logistic vs forest, time-ordered CV, random search, AP 0.315 vs 0.365. (60 s)
5. Business: threshold 0.20 from costs; about GBP 803k over 4 months, under assumptions. (45 s)
6. Demo: web form, /health, invalid input, pytest, monitoring surge. (75 s)

## Demo commands (do not retrain live; it takes about 25 minutes)
    .venv\Scripts\activate
    pytest -q
    uvicorn app.main:app --port 8799      # http://127.0.0.1:8799  and /docs
    python -m src.monitor

## Likely "make a small change" requests
| Request | Where | Note |
|---|---|---|
| Change the alert threshold or costs | src/config.py | Restart the API: threshold is read from artifacts/incident_model_v1.0.0.json, so edit it there or retrain |
| Change the test period | TEST_START in src/config.py | Retrain |
| Add or remove a feature | NUMERIC / CATEGORICAL in src/features.py | Retrain |
| Add a third model | CANDIDATES in src/train.py | |
| Add an input check | Visit class in app/main.py | No retraining |
| Add a test | tests/test_pipeline.py | |

## Questions to be able to answer without notes
- Why average precision instead of accuracy?
  85% accuracy comes from always saying "no".
- Why a time split rather than a random one?
  Shuffled CV gave 0.388 against 0.365, because it learns from the months it is tested on.
- Why is the imputer inside the pipeline?
  So medians come from training folds only.
- Why is the threshold 0.2?
  250 / (1000 + 250). Act when probability x 1,250 saved exceeds 250.
- Why no SMOTE or class weights in the final model?
  The search preferred none, and resampling distorts probabilities.
- Is the forest overfitting?
  Training AP about 0.83 against 0.38 validation. Larger leaves were in the search but did not score higher.
- What is PSI?
  Sum of (actual - expected) x ln(actual / expected) over bins; above 0.2 is a significant shift.
- What is permutation importance?
  How much the score falls when one column is shuffled.
- Weakest point?
  Weak signal, uneven recall by station, assumed costs, no full dates.
