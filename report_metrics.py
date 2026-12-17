"""Summarize matching HRSID runs without mixing full and gate protocols."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GATE = ("exp06g-y11", "exp06g-lite", "exp06g-late")


def peak(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    ap50, ap5095 = "metrics/mAP50(B)", "metrics/mAP50-95(B)"
    best = max(rows, key=lambda row: float(row[ap5095]))
    return {"epochs": len(rows), "epoch": int(best["epoch"]), "mAP50": float(best[ap50]),
            "mAP50-95": float(best[ap5095]), "best_mAP50_independent": max(float(row[ap50]) for row in rows)}


def gate_report(results):
    base, lite, late = [results[r]["mAP50-95"] for r in GATE]
    complete = all(results[r]["epochs"] == 50 for r in GATE)
    a, b = late - lite, late - base
    return {"passed": complete and a >= 0.002 and b >= -0.0005,
            "complete": complete, "delta_late_minus_lite": a, "delta_late_minus_y11": b}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use newly trained runs instead of release metrics")
    args = parser.parse_args()
    paths = sorted(ROOT.glob("runs/*/results.csv" if args.live else "metrics/*.csv"))
    results = {(p.parent.name if args.live else p.stem): peak(p) for p in paths}
    print(json.dumps({"runs": results, "gate": gate_report(results) if all(n in results for n in GATE) else None},
                     indent=2))


if __name__ == "__main__":
    main()
