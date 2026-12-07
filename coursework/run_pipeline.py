# AI-GENERATED: written by Claude (Anthropic) for the student, not by the student.
"""Run the whole pipeline end to end:  python run_pipeline.py"""
from src import ablation, eda, evaluate, monitor, train

if __name__ == "__main__":
    for step in (eda, train, ablation, evaluate, monitor):
        print(f"== {step.__name__}")
        step.run()
    print("Done. Figures in reports/figures, metrics in reports/results.")
