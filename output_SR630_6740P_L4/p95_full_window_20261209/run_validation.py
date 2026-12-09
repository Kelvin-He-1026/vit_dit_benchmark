#!/usr/bin/env python3
"""Repeat the explicit load levels and report the full scored-window p95."""

import csv
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess

from combine_results import write_combined


OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]
STATUS = OUT / "status.json"
TIMINGS = OUT / "server_dit_output"
WARMUP_MIN = 5
SCORED_MIN = 15

MODELS = {
    "sdxl-turbo": ("stabilityai/sdxl-turbo", 12, 8, (301, 303)),
    "sprint-16b": (
        "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers",
        4, 24, (94, 95, 96),
    ),
}
PLAN = [
    {"model": model, "offered_rpm": rate, "seed": seed}
    for model, (_, _, _, rates) in MODELS.items()
    for rate in rates
    for seed in (42, 43)
]

RESULT_LINE = re.compile(r"\bcap=\s*\S+/min\s+(PASS|FAIL)\s+(.*)$")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save(state):
    temporary = STATUS.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
    temporary.replace(STATUS)
    write_combined(OUT, state)


def percentile95(latencies):
    ordered = sorted(latencies)
    rank = 0.95 * (len(ordered) - 1)
    lower = math.floor(rank)
    fraction = rank - lower
    if fraction == 0:
        return ordered[lower]
    upper = ordered[lower + 1]
    if math.isinf(upper):
        return math.inf
    return ordered[lower] + fraction * (upper - ordered[lower])


def collect(case, log, timings):
    with timings.open(newline="") as source:
        scored = [row for row in csv.DictReader(source) if row["measured"] == "1"]
    expected = SCORED_MIN * case["offered_rpm"]
    if len(scored) != expected:
        raise RuntimeError(f"Expected {expected} scored request records in {timings}")
    resolved = [r for r in scored if r["status"] in ("ok", "dropped", "error")]
    if len(resolved) != expected:
        raise RuntimeError(f"Scored window incomplete in {timings}: {len(resolved)}/{expected}")
    ok = [r for r in resolved if r["status"] == "ok"]
    first_arrival = min(float(r["scheduled_offset_s"]) for r in scored)
    last_arrival = max(float(r["scheduled_offset_s"]) for r in scored)
    last_completion = max(float(r["done_offset_s"]) for r in resolved)
    p95 = percentile95([float(r["latency_s"]) for r in resolved])
    verdict_line = next(
        (line for line in log.read_text().splitlines()
         if "p50=" in line and "thr=" in line), "",
    )
    verdict = RESULT_LINE.search(verdict_line)
    replicas = MODELS[case["model"]][1]
    service_times = [float(r["service_s"]) for r in ok]
    capacity = replicas * 60 / statistics.fmean(service_times) if service_times else None
    return {
        **case,
        "p95_s": p95 if math.isfinite(p95) else "inf",
        "requests_scored": expected,
        "resolved": len(resolved),
        "ok": len(ok),
        "dropped": sum(r["status"] == "dropped" for r in resolved),
        "completed_images_per_min": round(60 * len(ok) / (last_completion - first_arrival), 4),
        "estimated_capacity_rpm": round(capacity, 4) if capacity is not None else None,
        "benchmark_verdict": verdict[1] if verdict else "",
        "benchmark_reason": verdict[2] if verdict else "",
        "scored_arrival_span_s": round(last_arrival - first_arrival, 4),
        "source_log": str(log),
        "requests_csv": str(timings),
    }


def run_case(case, state):
    model, replicas, threads, _ = MODELS[case["model"]]
    rate = case["offered_rpm"]
    label = f'{case["model"]}-{rate}rpm-s{case["seed"]}'
    log = OUT / f"{label}-{state['attempt']:02d}.log"
    command = [
        str(REPO / "ov_env/bin/python"), "-m", "dit.server_dit_benchmark",
        "--backend", "openvino", "--ov-weights", "fp16", "--device", "cpu",
        "--dtype", "bfloat16", "--model", model,
        "--replicas", str(replicas), "--threads", str(threads), "--cpu-cores", "0-95",
        "--max-batch-size", "1", "--batch-timeout-ms", "0",
        "--steps", "4", "--sla-s", "30", "--sla-percentile", "95",
        "--sweep", str(rate), "--no-early-stop",
        "--warmup-requests", str(WARMUP_MIN * rate),
        "--requests", str(SCORED_MIN * rate), "--calibrate", "5", "--save-images", "0",
        "--seed", str(case["seed"]), "--run-code", "ov-p95-full-window",
    ]
    state["current"] = {**case, "started_utc": utc_now(), "log": str(log), "command": command}
    save(state)
    print(f"{utc_now()} START {label}", flush=True)
    before = set(TIMINGS.glob("*_requests.csv"))
    env = {**os.environ, "BENCH_OUTPUT_ROOT": str(OUT), "HF_HUB_OFFLINE": "1",
           "HF_DATASETS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
    with log.open("x") as output:
        subprocess.run(command, cwd=REPO, env=env, stdout=output, stderr=subprocess.STDOUT,
                       check=True)
    new = set(TIMINGS.glob("*_requests.csv")) - before
    if len(new) != 1:
        raise RuntimeError(f"Expected one request CSV for {label}, found {len(new)}")
    row = collect(case, log, new.pop())
    state["observations"].append(row)
    state.pop("current")
    save(state)
    print(f"{utc_now()} DONE {label} p95={row['p95_s']} s", flush=True)


def main():
    with (REPO / ".server_dit_sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        TIMINGS.mkdir(exist_ok=True)
        state = json.loads(STATUS.read_text()) if STATUS.exists() else {
            "started_utc": utc_now(), "plan": PLAN, "observations": [],
            "warmup_min_target": WARMUP_MIN, "scored_min_target": SCORED_MIN, "attempt": 0,
        }
        state["status"] = "running"
        state["attempt"] += 1
        state.pop("error", None)
        state.pop("finished_utc", None)
        save(state)
        try:
            for case in PLAN:
                if not any(all(row[k] == v for k, v in case.items())
                           for row in state["observations"]):
                    run_case(case, state)
            state["status"] = "complete"
            state["finished_utc"] = utc_now()
            state.pop("current", None)
            save(state)
        except Exception as error:
            state["status"] = "failed"
            state["error"] = str(error)
            save(state)
            raise


if __name__ == "__main__":
    main()
