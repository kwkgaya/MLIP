# TNR train-delay incident prediction (7DATA001W)

## Setup
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    # put TNR_Data.csv in data/raw/

## Run
    python run_pipeline.py        # EDA, tuning, evaluation, monitoring (about 25 min)
    pytest -q                     # tests
    uvicorn app.main:app          # web page on http://127.0.0.1:8000, API docs on /docs

Individual steps: `python -m src.eda | src.train | src.evaluate | src.monitor`.

## Layout
    src/        data, features, training, evaluation, monitoring
    app/        FastAPI service
    tests/      pytest checks
    artifacts/  versioned model files and metadata
    logs/       experiments.jsonl (every tuning trial), predictions.jsonl
    reports/    figures and metric files
