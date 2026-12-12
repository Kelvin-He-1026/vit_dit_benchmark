"""Add the requested SDXL-Turbo 296 req/min measurement to the 10-minute sweep."""

import fcntl
import json

from refine_sweep import bracket
from run_sweep import OUT, ROOT, SEED, STATUS, run_levels, save, utc_now


MODEL = "sdxl-turbo"
RATE = 296


def main():
    with (ROOT / ".server_dit_sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(STATUS.read_text(encoding="utf-8"))
        if state["refinement"]["status"] != "complete":
            raise RuntimeError("The existing boundary refinement must finish first")
        if any(row["model"] == MODEL and row["offered_rpm"] == RATE
               for row in state["observations"]):
            return

        attempt = state.get("sdxl_296_attempt", 0) + 1
        state["sdxl_296_attempt"] = attempt
        log = OUT / f"{MODEL}-{RATE}rpm-s{SEED}-{attempt:02d}.log"
        state["status"] = "running"
        state.pop("finished_utc", None)
        state.pop("error", None)
        try:
            rows = run_levels(MODEL, state, (RATE,), log, "ov-p95-10min-sdxl-296")
            if len(rows) != 1 or rows[0]["offered_rpm"] != RATE:
                raise RuntimeError(f"Expected one result at {RATE} req/min in {log}")
            row = rows[0]
            if row["p95_outcome"] not in ("at or below 30 s", "above 30 s"):
                raise RuntimeError(f"No full-window p95 at {RATE} req/min in {log}")
            row["source_run"] = "2026-12-09 (10 min follow-up)"
            updated = state["observations"] + rows
            state["refinement"]["bounds"][MODEL] = bracket(MODEL, updated)
            state["observations"] = updated
        except Exception as error:
            state["status"] = "failed"
            state["error"] = str(error)
            save(state)
            raise
        state["status"] = "complete"
        state["finished_utc"] = utc_now()
        state.pop("current")
        save(state)
        print(f"{utc_now()} DONE {MODEL} at {RATE} req/min, p95={row['p95_s']} s", flush=True)


if __name__ == "__main__":
    main()
