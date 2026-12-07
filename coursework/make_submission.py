# AI-GENERATED: written by Claude (Anthropic) for the student, not by the student.
"""Build the code zip for submission (raw data and virtual environment excluded)."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = "7DATA001W_w2235286_Kulappuwa_Gayashan"
INCLUDE = ["README.md", "requirements.txt", "run_pipeline.py", "make_submission.py",
           "conftest.py", "src", "app", "tests", "artifacts", "logs/experiments.jsonl",
           "reports/figures", "reports/results"]

(ROOT / "submission").mkdir(exist_ok=True)
with zipfile.ZipFile(ROOT / "submission" / f"{NAME}.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for item in INCLUDE:
        path = ROOT / item
        for file in ([path] if path.is_file() else sorted(path.rglob("*"))):
            if file.is_file() and "__pycache__" not in file.parts:
                z.write(file, f"{NAME}/{file.relative_to(ROOT).as_posix()}")
    z.writestr(f"{NAME}/data/raw/PUT_TNR_Data.csv_HERE.txt", "Dataset from Blackboard.\n")
