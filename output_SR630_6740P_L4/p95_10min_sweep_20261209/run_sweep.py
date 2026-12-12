#!/usr/bin/env python3
"""Run two serial 10-minute OpenVINO sweeps and carry forward the 0.6B data."""

import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import statistics
import subprocess


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
STATUS = OUT / "status.json"
TIMINGS = OUT / "server_dit_output"
PREVIOUS = OUT.parent / "p95_full_window_20261209" / "combined_results.csv"
WINDOW_S = 600
SLA_S = 30
SEED = 42
RATES = tuple(2 ** step for step in range(11))
MODELS = {
    "sdxl-turbo": ("stabilityai/sdxl-turbo", 12, 8),
    "sprint-16b": ("Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers", 4, 24),
}
DISPLAY_NAMES = {
    "sdxl-turbo": "SDXL-Turbo",
    "sprint-06b": "Sana-Sprint 0.6B",
    "sprint-16b": "Sana-Sprint 1.6B",
}
FIELDS = (
    "model", "source_run", "seed", "offered_rpm", "p95_s", "p95_outcome",
    "requests_scored", "resolved", "ok", "dropped", "scored_window_s",
    "scored_arrival_span_s", "completed_images_per_min", "estimated_capacity_rpm",
    "benchmark_verdict", "benchmark_reason", "source_log", "requests_csv",
)
PROBE = re.compile(r"^->\s*(\d+(?:\.\d+)?) req/min")
RESULT = re.compile(r"\bcap=\s*\S+/min\s+(PASS|FAIL)\s+(.*)$")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_text(path, text):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def report(state):
    with PREVIOUS.open(newline="", encoding="utf-8") as source:
        prior = [row for row in csv.DictReader(source) if row["model"] == "sprint-06b"]
    if len(prior) != 6:
        raise RuntimeError(f"Expected the six prior Sana-Sprint 0.6B observations in {PREVIOUS}")
    combined = prior + state["observations"]
    combined.sort(key=lambda row: (list(DISPLAY_NAMES).index(row["model"]),
                                   float(row["offered_rpm"]), int(row["seed"])))

    result = OUT / "combined_results.csv"
    temporary = result.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(combined)
    temporary.replace(result)

    lines = [
        "OpenVINO p95 latency sweep",
        f"Run status is {state['status']}.",
        "",
        "SDXL-Turbo and Sana-Sprint 1.6B use 600-second scored arrival windows.",
        "Each model walks the configured rates in order until p95 exceeds 30 s.",
        "Sana-Sprint 0.6B uses the existing Dec 8 results with about 5 min of scoring.",
        "Requests dropped or failed are scored as infinite latency.",
        "The p95 at low rates is sensitive to individual requests because the sample is small.",
    ]
    refinement = state.get("refinement")
    if refinement:
        lines.extend((
            "",
            f"Boundary refinement is {refinement['status']}.",
            "The endpoints bracket the 30 s measured p95 threshold. The target "
            "gap is at most 5% of the passing rate.",
        ))
        for model, bounds in refinement["bounds"].items():
            lower, upper = bounds["passing"], bounds["failing"]
            lines.append(
                f"  {DISPLAY_NAMES[model]}: {lower['offered_rpm']:g} req/min "
                f"(p95 {float(lower['p95_s']):.4g} s) to "
                f"{upper['offered_rpm']:g} req/min "
                f"(p95 {float(upper['p95_s']):.4g} s), "
                f"gap {bounds['relative_gap']:.2%}."
            )
    if state.get("error"):
        lines.append(f"Error: {state['error']}")
    for model, name in DISPLAY_NAMES.items():
        lines.extend(("", name))
        rows = [row for row in combined if row["model"] == model]
        if not rows:
            lines.append("  Awaiting observations.")
        for row in rows:
            rate = float(row["offered_rpm"])
            p95 = row["p95_s"]
            latency = f"{float(p95):.4g} s" if p95 not in ("", None) else "unavailable"
            lines.append(
                f"  {rate:g} req/min, seed {row['seed']}, p95 {latency} "
                f"({row['p95_outcome']}), {row['resolved']}/{row['requests_scored']} "
                f"scored requests resolved, {row['dropped']} dropped."
            )
    write_text(OUT / "summary.txt", "\n".join(lines) + "\n")


def save(state):
    write_text(STATUS, json.dumps(state, indent=2, allow_nan=False) + "\n")
    report(state)


def percentile95(resolved):
    if not resolved:
        return None
    # Match the benchmark's interpolation and infinite-latency sentinel.
    values = sorted(1e12 if row["latency_s"] == "inf" else float(row["latency_s"])
                    for row in resolved)
    rank = 0.95 * (len(values) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(values) - 1)
    value = values[lower] + (rank - lower) * (values[upper] - values[lower])
    return "inf" if value >= 5e11 else value


def read_verdicts(log):
    verdicts = {}
    rate = None
    for line in log.read_text(encoding="utf-8").splitlines():
        probe = PROBE.match(line)
        if probe:
            rate = float(probe[1])
        result = RESULT.search(line)
        if rate is not None and result:
            verdicts[rate] = (result[1], result[2])
    return verdicts


def collect(model, log, timings):
    verdicts = read_verdicts(log)
    levels = {rate: [] for rate in verdicts}
    with timings.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["measured"] == "1":
                levels.setdefault(float(row["level_rpm"]), []).append(row)
    if not levels:
        raise RuntimeError(f"No observed load levels in {timings}")

    observations = []
    replicas = MODELS[model][1]
    for rate, scored in sorted(levels.items()):
        resolved = [row for row in scored if row["status"] in ("ok", "dropped", "error")]
        ok = [row for row in resolved if row["status"] == "ok"]
        p95 = percentile95(resolved)
        if len(resolved) < len(scored):
            outcome = "partial window"
        elif p95 is None:
            outcome = "unavailable"
        elif float(p95) > SLA_S:
            outcome = "above 30 s"
        else:
            outcome = "at or below 30 s"
        starts = [float(row["scheduled_offset_s"]) for row in scored]
        end = max((float(row["done_offset_s"]) for row in resolved), default=0)
        span = end - min(starts) if starts else 0
        service_times = [float(row["service_s"]) for row in ok]
        capacity = replicas * 60 / statistics.fmean(service_times) if service_times else None
        verdict, reason = verdicts.get(rate, ("", ""))
        observations.append({
            "model": model,
            "source_run": "2026-12-09 (10 min)",
            "seed": SEED,
            "offered_rpm": rate,
            "p95_s": p95,
            "p95_outcome": outcome,
            "requests_scored": len(scored),
            "resolved": len(resolved),
            "ok": len(ok),
            "dropped": sum(row["status"] == "dropped" for row in resolved),
            "scored_window_s": WINDOW_S,
            "scored_arrival_span_s": round(max(starts) - min(starts), 4) if starts else None,
            "completed_images_per_min": round(60 * len(ok) / span, 4) if span > 0 else None,
            "estimated_capacity_rpm": round(capacity, 4) if capacity is not None else None,
            "benchmark_verdict": verdict,
            "benchmark_reason": reason,
            "source_log": str(log),
            "requests_csv": str(timings),
        })
    return observations


def run_levels(model, state, rates, log, run_code):
    model_id, replicas, threads = MODELS[model]
    command = [
        str(ROOT / "ov_env/bin/python"), "-m", "dit.server_dit_benchmark",
        "--backend", "openvino", "--ov-weights", "fp16", "--device", "cpu",
        "--dtype", "bfloat16", "--model", model_id,
        "--replicas", str(replicas), "--threads", str(threads), "--cpu-cores", "0-95",
        "--max-batch-size", "1", "--batch-timeout-ms", "0", "--steps", "4",
        "--sla-s", str(SLA_S), "--sla-percentile", "95", "--seed", str(SEED),
        "--level-seconds", str(WINDOW_S), "--warmup-requests", "0", "--no-early-stop",
        "--calibrate", "5", "--save-images", "0",
        "--sweep", ",".join(map(str, rates)), "--stop-on-p95-fail",
        "--run-code", run_code,
    ]
    state["current"] = {"model": model, "rates_req_min": rates, "started_utc": utc_now(),
                        "log": str(log), "command": command}
    save(state)
    print(f"{utc_now()} START {model} rates={rates}", flush=True)

    before = set(TIMINGS.glob("*_requests.csv"))
    env = {**os.environ, "BENCH_OUTPUT_ROOT": str(OUT), "HF_HUB_OFFLINE": "1",
           "HF_DATASETS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
    with log.open("x", encoding="utf-8") as output:
        subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT,
                       check=True)
    found = set(TIMINGS.glob("*_requests.csv")) - before
    if len(found) != 1:
        raise RuntimeError(f"Expected one request CSV for {model}, found {len(found)}")

    return collect(model, log, found.pop())


def run_model(model, state):
    log = OUT / f"{model}-s{SEED}-{state['attempt']:02d}.log"
    rows = run_levels(model, state, RATES, log, "ov-p95-10min-doubling")
    state["observations"].extend(rows)
    state["completed_models"].append(model)
    state.pop("current")
    save(state)
    print(f"{utc_now()} DONE {model}: {len(rows)} levels", flush=True)


def main():
    with (ROOT / ".server_dit_sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        TIMINGS.mkdir(exist_ok=True)
        state = json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.exists() else {
            "started_utc": utc_now(), "rates_req_min": RATES, "level_seconds": WINDOW_S,
            "seed": SEED, "attempt": 0, "completed_models": [], "observations": [],
        }
        state["status"] = "running"
        state["attempt"] += 1
        for key in ("current", "error", "finished_utc"):
            state.pop(key, None)
        save(state)
        try:
            for model in MODELS:
                if model not in state["completed_models"]:
                    run_model(model, state)
            state["status"] = "complete"
            state["finished_utc"] = utc_now()
            save(state)
        except Exception as error:
            state["status"] = "failed"
            state["error"] = str(error)
            save(state)
            raise


if __name__ == "__main__":
    main()
