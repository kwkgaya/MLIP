"""Run the whole pipeline end to end:  python run_pipeline.py"""
from src import eda, evaluate, monitor, train

if __name__ == "__main__":
    for step in (eda, train, evaluate, monitor):
        print(f"== {step.__name__}")
        step.run()
    print("Done. Figures in reports/figures, metrics in reports/results.")
