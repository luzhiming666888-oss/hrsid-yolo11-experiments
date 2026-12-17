"""Train YOLO11n / Lite-NSFE11 jobs on HRSID.

Usage:
  python train_job.py yolo11n
  python train_job.py lite_nsfe11
  python train_job.py exp06g_y11
  python train_job.py exp06g_lite
  python train_job.py exp06g_late
  python train_job.py exp06_late
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from _paths import configure_runtime, write_data_config

configure_runtime()

from ultralytics import YOLO  # noqa: E402
from ultralytics.engine import trainer as yolo_trainer  # noqa: E402
from ultralytics.utils import checks as yolo_checks  # noqa: E402

JOBS = {
    "yolo11n": {
        "cfg": ROOT / "yolo11n.yaml",
        "run_name": "yolo11n-hrsid-baseline",
        "exp_id": "exp04",
        "epochs": 300,
        "patience": 100,
        "board": "leaderboard",
    },
    "lite_nsfe11": {
        "cfg": ROOT / "yolo11n-lite-nsfe11.yaml",
        "run_name": "yolo11n-lite-nsfe11-hrsid",
        "exp_id": "exp05",
        "epochs": 300,
        "patience": 100,
        "board": "leaderboard",
    },
    "exp06g_y11": {
        "cfg": ROOT / "yolo11n.yaml",
        "run_name": "exp06g-y11",
        "exp_id": "exp06g_y11",
        "epochs": 50,
        "patience": 50,
        "board": "gate",
    },
    "exp06g_lite": {
        "cfg": ROOT / "yolo11n-lite-nsfe11.yaml",
        "run_name": "exp06g-lite",
        "exp_id": "exp06g_lite",
        "epochs": 50,
        "patience": 50,
        "board": "gate",
    },
    "exp06g_late": {
        "cfg": ROOT / "yolo11n-lite-nsfe11-late.yaml",
        "run_name": "exp06g-late",
        "exp_id": "exp06g_late",
        "epochs": 50,
        "patience": 50,
        "board": "gate",
    },
    "exp06_late": {
        "cfg": ROOT / "yolo11n-lite-nsfe11-late.yaml",
        "run_name": "yolo11n-lite-nsfe11-late-hrsid",
        "exp_id": "exp06",
        "epochs": 300,
        "patience": 100,
        "board": "leaderboard",
    },
}

STATE_PATH = ROOT / "loop_state.json"
LOG_DIR = ROOT / "logs"

BEST_MAP50 = 0.0
BEST_MAP5095 = 0.0
BEST_EPOCH = 0
PREV_MAP50 = None
CSV_PATH: Path
LAST_PT: Path
BEST_PT: Path
LOG_PATH: Path
SNAPSHOT: Path
TIMING_PATH: Path
TIMING_CSV: Path
JOB_NAME = ""
RUN_NAME = ""
N_EPOCHS = 300
WALL0: float | None = None
N_PARAMS = 0


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _hms(seconds: float) -> str:
    return str(timedelta(seconds=int(seconds)))


def _append_log(text: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")
        f.flush()


def _fmt(value, digits: int = 4):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "NA"


def _metric(metrics: dict, *keys):
    for key in keys:
        if key in metrics:
            return metrics[key]
    return None


def _skip_amp_download(_model) -> bool:
    print("AMP check skipped (offline); training with amp=True")
    return True


def _write_state(**updates) -> None:
    state = {}
    if STATE_PATH.exists():
        try:
            state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {}
    state.update(updates)
    state["updated"] = _now()
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_timing(**updates) -> None:
    data = {}
    if TIMING_PATH.exists():
        try:
            data = json.loads(TIMING_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
    data.update(updates)
    TIMING_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _csv_epochs(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return len(rows)


def _bootstrap_from_csv() -> None:
    global BEST_MAP50, BEST_MAP5095, BEST_EPOCH, PREV_MAP50
    if not CSV_PATH.exists():
        return
    with CSV_PATH.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    _append_log(f"[{_now()}] ===== 续训前已完成 {len(rows)} 个 epoch =====")
    for row in rows:
        epoch = int(float(row["epoch"]))
        map50 = float(row["metrics/mAP50(B)"])
        map5095 = float(row["metrics/mAP50-95(B)"])
        if map50 > BEST_MAP50:
            BEST_MAP50, BEST_EPOCH = map50, epoch
        if map5095 > BEST_MAP5095:
            BEST_MAP5095 = map5095
        PREV_MAP50 = map50
    last = rows[-1]
    _append_log(
        f"[{_now()}] last_finished=epoch {int(float(last['epoch']))}/{N_EPOCHS} | "
        f"mAP50={_fmt(last['metrics/mAP50(B)'])} mAP50-95={_fmt(last['metrics/mAP50-95(B)'])} | "
        f"best_mAP50={BEST_MAP50:.4f}@{BEST_EPOCH}"
    )


def _log_train_start(trainer) -> None:
    global N_PARAMS, WALL0
    N_PARAMS = sum(p.numel() for p in trainer.model.parameters())
    if WALL0 is None:
        WALL0 = time.time()
    n_train = getattr(getattr(trainer, "train_loader", None), "dataset", None)
    n_img = len(n_train) if n_train is not None else None
    _append_log(
        f"[{_now()}] TRAIN_START job={JOB_NAME} device={trainer.device} epochs={trainer.epochs} "
        f"start_epoch={getattr(trainer, 'start_epoch', 0) + 1} "
        f"batch={trainer.args.batch} imgsz={trainer.args.imgsz} "
        f"optimizer={trainer.args.optimizer} lr0={trainer.args.lr0} amp={trainer.args.amp} "
        f"params={N_PARAMS} ({N_PARAMS / 1e6:.4f}M) n_train={n_img}"
    )
    _write_state(
        phase="train",
        current_job=JOB_NAME,
        run_name=RUN_NAME,
        params=N_PARAMS,
        start_epoch=getattr(trainer, "start_epoch", 0) + 1,
        wall_start=_now(),
    )
    timing_kw = {
        "job": JOB_NAME,
        "wall_start_unix": WALL0,
        "params": N_PARAMS,
        "n_train": n_img,
        "epochs": trainer.epochs,
        "resume": LAST_PT.exists(),
    }
    if not LAST_PT.exists() or "wall_start" not in (json.loads(TIMING_PATH.read_text(encoding="utf-8")) if TIMING_PATH.exists() else {}):
        timing_kw["wall_start"] = _now()
    _write_timing(**timing_kw)


def _log_epoch(trainer) -> None:
    global BEST_MAP50, BEST_MAP5095, BEST_EPOCH, PREV_MAP50, WALL0
    metrics = trainer.metrics or {}
    epoch = int(trainer.epoch) + 1
    map50 = _metric(metrics, "metrics/mAP50(B)", "metrics/mAP50")
    map5095 = _metric(metrics, "metrics/mAP50-95(B)", "metrics/mAP50-95")
    precision = _metric(metrics, "metrics/precision(B)", "metrics/precision")
    recall = _metric(metrics, "metrics/recall(B)", "metrics/recall")
    note = ""
    if map50 is not None and map50 > BEST_MAP50:
        BEST_MAP50 = float(map50)
        BEST_EPOCH = epoch
        note += " [new best mAP50]"
    if map5095 is not None and map5095 > BEST_MAP5095:
        BEST_MAP5095 = float(map5095)
        note += " [new best mAP50-95]"
    if PREV_MAP50 is not None and map50 is not None and (PREV_MAP50 - float(map50)) > 0.4:
        note += f" [WARN mAP50 drop {PREV_MAP50:.4f}->{float(map50):.4f}]"
    epoch_s = getattr(trainer, "epoch_time", None)
    elapsed = time.time() - WALL0 if WALL0 else 0.0
    remain = ""
    if epoch_s and epoch < trainer.epochs:
        remain = f" ETA={_hms(float(epoch_s) * (trainer.epochs - epoch))}"
    time_s = f"{epoch_s:.1f}s" if epoch_s else "NA"
    line = (
        f"[{_now()}] {JOB_NAME} epoch {epoch}/{trainer.epochs} | {time_s} | "
        f"elapsed={_hms(elapsed)}{remain} | "
        f"P={_fmt(precision)} R={_fmt(recall)} mAP50={_fmt(map50)} mAP50-95={_fmt(map5095)} | "
        f"best_mAP50={BEST_MAP50:.4f}@{BEST_EPOCH} best_mAP50-95={BEST_MAP5095:.4f}"
        f"{note}"
    )
    _append_log(line)
    SNAPSHOT.write_text(line + "\n", encoding="utf-8")
    print(line, flush=True)
    new_csv = not TIMING_CSV.exists()
    with TIMING_CSV.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new_csv:
            w.writerow(["time", "epoch", "epoch_s", "elapsed_s", "mAP50", "mAP50-95"])
        w.writerow(
            [
                _now(),
                epoch,
                "" if epoch_s is None else f"{float(epoch_s):.3f}",
                f"{elapsed:.1f}",
                "" if map50 is None else f"{float(map50):.6f}",
                "" if map5095 is None else f"{float(map5095):.6f}",
            ]
        )
    _write_state(
        phase="train",
        current_job=JOB_NAME,
        last_epoch=epoch,
        last_map50=None if map50 is None else float(map50),
        last_map5095=None if map5095 is None else float(map5095),
        best_map50=BEST_MAP50,
        best_map5095=BEST_MAP5095,
        best_epoch=BEST_EPOCH,
        elapsed_s=elapsed,
        epoch_s=None if epoch_s is None else float(epoch_s),
    )
    _write_timing(
        last_epoch=epoch,
        last_epoch_s=None if epoch_s is None else float(epoch_s),
        elapsed_s=elapsed,
        elapsed_hms=_hms(elapsed),
        eta_hms=remain.replace(" ETA=", "") if remain else "",
        best_map50=BEST_MAP50,
        best_map5095=BEST_MAP5095,
        best_epoch=BEST_EPOCH,
    )
    if map50 is not None:
        PREV_MAP50 = float(map50)


def _log_train_end(trainer) -> None:
    elapsed = time.time() - WALL0 if WALL0 else 0.0
    _append_log(
        f"[{_now()}] TRAIN_END job={JOB_NAME} epochs_done={trainer.epoch + 1}/{trainer.epochs} "
        f"wall={_hms(elapsed)} ({elapsed:.1f}s) "
        f"best_fitness={_fmt(getattr(trainer, 'best_fitness', None))} "
        f"best_mAP50={BEST_MAP50:.4f}@{BEST_EPOCH} best_mAP50-95={BEST_MAP5095:.4f} "
        f"last={LAST_PT} best={BEST_PT}"
    )
    _write_state(
        phase="archive",
        current_job=JOB_NAME,
        last_epoch=int(trainer.epoch) + 1,
        best_map50=BEST_MAP50,
        best_map5095=BEST_MAP5095,
        best_epoch=BEST_EPOCH,
        elapsed_s=elapsed,
        last_pt=str(LAST_PT),
        best_pt=str(BEST_PT),
    )
    _write_timing(
        wall_end=_now(),
        elapsed_s=elapsed,
        elapsed_hms=_hms(elapsed),
        status="TRAIN_END",
        best_map50=BEST_MAP50,
        best_map5095=BEST_MAP5095,
        best_epoch=BEST_EPOCH,
        params=N_PARAMS,
    )


def main() -> None:
    global CSV_PATH, LAST_PT, BEST_PT, LOG_PATH, SNAPSHOT, TIMING_PATH, TIMING_CSV
    global JOB_NAME, RUN_NAME, N_EPOCHS, WALL0
    global BEST_MAP50, BEST_MAP5095, BEST_EPOCH, PREV_MAP50

    if len(sys.argv) < 2 or sys.argv[1] not in JOBS:
        raise SystemExit("usage: train_job.py [" + "|".join(JOBS) + "]")
    JOB_NAME = sys.argv[1]
    spec = JOBS[JOB_NAME]
    RUN_NAME = spec["run_name"]
    cfg = spec["cfg"]
    data = write_data_config(gate=spec["board"] == "gate")
    N_EPOCHS = int(spec["epochs"])
    run_dir = ROOT / "runs" / RUN_NAME
    CSV_PATH = run_dir / "results.csv"
    LAST_PT = run_dir / "weights" / "last.pt"
    BEST_PT = run_dir / "weights" / "best.pt"
    LOG_PATH = LOG_DIR / f"train_{JOB_NAME}.log"
    SNAPSHOT = LOG_DIR / "metrics_latest.txt"
    TIMING_PATH = run_dir / "timing.json"
    TIMING_CSV = run_dir / "epoch_timing.csv"

    BEST_MAP50 = BEST_MAP5095 = 0.0
    BEST_EPOCH = 0
    PREV_MAP50 = None

    yolo_checks.check_amp = _skip_amp_download
    yolo_trainer.check_amp = _skip_amp_download

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not data.exists():
        raise FileNotFoundError(data)

    done = _csv_epochs(CSV_PATH)
    if done >= N_EPOCHS and BEST_PT.exists():
        _append_log(f"[{_now()}] SKIP job={JOB_NAME} already has {done}/{N_EPOCHS} epochs")
        print(f"skip {JOB_NAME}: {done}/{N_EPOCHS} already done", flush=True)
        return

    WALL0 = time.time()
    if TIMING_PATH.exists():
        try:
            prev = json.loads(TIMING_PATH.read_text(encoding="utf-8"))
            prev_elapsed = float(prev.get("elapsed_s") or 0)
            if prev_elapsed > 0 and LAST_PT.exists():
                WALL0 = time.time() - prev_elapsed
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    _append_log("")
    _append_log(f"[{_now()}] ===== 启动 train_job.py {JOB_NAME} epochs={N_EPOCHS} =====")
    _bootstrap_from_csv()

    if LAST_PT.exists() and done > 0:
        _append_log(f"[{_now()}] RESUME from {LAST_PT}")
        _write_state(phase="train", current_job=JOB_NAME, resume=True, last_pt=str(LAST_PT))
        model = YOLO(str(LAST_PT))
        print("ultralytics from", sys.modules["ultralytics"].__file__, flush=True)
        model.add_callback("on_train_start", _log_train_start)
        model.add_callback("on_fit_epoch_end", _log_epoch)
        model.add_callback("on_train_end", _log_train_end)
        model.train(resume=True)
        return

    _append_log(f"[{_now()}] NEW run cfg={cfg} data={data}")
    _write_state(phase="train", current_job=JOB_NAME, resume=False, cfg=str(cfg), data=str(data))
    print("ultralytics from", end=" ", flush=True)
    model = YOLO(str(cfg))
    print(sys.modules["ultralytics"].__file__, flush=True)

    model.add_callback("on_train_start", _log_train_start)
    model.add_callback("on_fit_epoch_end", _log_epoch)
    model.add_callback("on_train_end", _log_train_end)
    model.train(
        data=str(data),
        epochs=N_EPOCHS,
        imgsz=640,
        batch=16,
        optimizer="Adam",
        lr0=0.01,
        device=os.environ.get("HRSID_DEVICE", "0"),
        project=str(ROOT / "runs"),
        name=RUN_NAME,
        workers=4,
        amp=True,
        pretrained=False,
        patience=int(spec["patience"]),
        seed=0,
        plots=True,
        exist_ok=True,
        save=True,
        val=True,
        fraction=1.0,
    )


if __name__ == "__main__":
    main()
