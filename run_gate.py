"""Run the three fixed HRSID gate jobs in order on one GPU."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from report_metrics import GATE, ROOT, gate_report, peak


def train(job):
    subprocess.run([sys.executable, str(ROOT / "train_job.py"), job], cwd=ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-if-pass", action="store_true", help="Run 300 epochs only if the new gate passes")
    args = parser.parse_args()
    subprocess.run([sys.executable, str(ROOT / "make_split.py")], cwd=ROOT, check=True)
    for job in ("exp06g_y11", "exp06g_lite", "exp06g_late"):
        train(job)
    verdict = gate_report({n: peak(ROOT / "runs" / n / "results.csv") for n in GATE})
    print(json.dumps(verdict, indent=2))
    if args.full_if_pass and verdict["passed"]:
        train("exp06_late")
