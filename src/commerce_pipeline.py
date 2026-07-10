from pathlib import Path
import subprocess
import sys

PYTHON = sys.executable
SCRIPT_DIR = Path(__file__).resolve().parent
REPORT_PATH = SCRIPT_DIR.parent / "reports" / "Commerce_RAGAS_Report.html"

steps = [

("Generating Evaluation Dataset", "generate_eval_dataset.py"),

("Running RAGAS", "run_ragas.py"),

("Running QA Evaluation", "evaluate_qa.py"),

("Merging Results", "merge_results.py"),

("Generating HTML Report", "generate_html.py")

]

for title, script in steps:

    print(f"\n{'='*60}")
    print(title)
    print(f"{'='*60}")

    subprocess.run([PYTHON, str(SCRIPT_DIR / script)], check=True)

print("\n")
print("="*60)
print("Evaluation Pipeline Completed Successfully")
print("="*60)
print("Report Location:")
print(REPORT_PATH)
print("="*60)
