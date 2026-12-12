#!/usr/bin/env python3
"""Measure intermediate rates after the doubling sweep releases the CPU lock."""

import fcntl
import json
import math

from run_sweep import MODELS, OUT, ROOT, SEED, SLA_S, STATUS, WINDOW_S
from run_sweep import run_levels, save, utc_now


TARGET_GAP = 0.05


def bracket(model, observations):
    rows = [
        row for row in observations
        if row["model"] == model and row["seed"] == SEED
        and row["scored_window_s"] == WINDOW_S
        and row["resolved"] == row["requests_scored"]
        and row["p95_s"] is not None
    ]
    passing = [row for row in rows if float(row["p95_s"]) <= SLA_S]
    failing = [row for row in rows if float(row["p95_s"]) > SLA_S]
    if not passing or not failing:
        raise RuntimeError(f"{model} needs a measured passing and failing rate")
    lower = max(passing, key=lambda row: row["offered_rpm"])
    upper = min(failing, key=lambda row: row["offered_rpm"])
    lo, hi = lower["offered_rpm"], upper["offered_rpm"]
    if hi <= lo:
        raise RuntimeError(f"{model} has conflicting measured p95 outcomes at {lo:g} and {hi:g} req/min")
    return {"passing": lower, "failing": upper, "relative_gap": (hi - lo) / lo}


def refine_model(model, state):
    results = state["observations"]
    bounds = state["refinement"]["bounds"]
    bounds[model] = bracket(model, results)
    while bounds[model]["relative_gap"] > TARGET_GAP:
        lo = bounds[model]["passing"]["offered_rpm"]
        hi = bounds[model]["failing"]["offered_rpm"]
        # Split by rate ratio so four tests suffice from a factor-of-two gap.
        rate = round(math.sqrt(lo * hi), 3)
        attempt = state["refinement"]["attempt"]
        log = OUT / f"{model}-refine-{rate:g}rpm-s{SEED}-{attempt:02d}.log"
        rows = run_levels(model, state, (rate,), log, "ov-p95-10min-refine")
        if len(rows) != 1 or rows[0]["offered_rpm"] != rate:
            raise RuntimeError(f"Expected one result at {rate:g} req/min from {log}")
        row = rows[0]
        if row["p95_outcome"] not in ("at or below 30 s", "above 30 s"):
            raise RuntimeError(f"No full-window p95 at {rate:g} req/min in {log}")
        row["source_run"] = "2026-12-09 (10 min refinement)"
        results.append(row)
        bounds[model] = bracket(model, results)
        state.pop("current")
        save(state)
        print(f"{utc_now()} DONE {model} {rate:g} req/min p95={row['p95_s']} s, "
              f"remaining gap {bounds[model]['relative_gap']:.2%}", flush=True)


def main():
    print(f"{utc_now()} Waiting for the doubling sweep to release the benchmark lock", flush=True)
    with (ROOT / ".server_dit_sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(STATUS.read_text(encoding="utf-8"))
        if set(state["completed_models"]) != set(MODELS):
            raise RuntimeError("Both doubling sweeps must finish before the boundary refinement")
        refinement = state.setdefault("refinement", {"attempt": 0, "bounds": {}})
        if refinement.get("status") == "complete":
            print(f"{utc_now()} Both model boundaries are already within 5%", flush=True)
            return
        refinement["attempt"] += 1
        refinement["status"] = "running"
        refinement.setdefault("started_utc", utc_now())
        state["status"] = "running"
        for key in ("current", "error", "finished_utc"):
            state.pop(key, None)
        try:
            refinement["bounds"] = {
                model: bracket(model, state["observations"]) for model in MODELS
            }
            save(state)
            for model in MODELS:
                refine_model(model, state)
            refinement["status"] = "complete"
            state["status"] = "complete"
            state["finished_utc"] = utc_now()
            save(state)
            print(f"{utc_now()} DONE both model boundaries within 5%", flush=True)
        except Exception as error:
            refinement["status"] = "failed"
            state["status"] = "failed"
            state["error"] = str(error)
            save(state)
            raise


if __name__ == "__main__":
    main()
