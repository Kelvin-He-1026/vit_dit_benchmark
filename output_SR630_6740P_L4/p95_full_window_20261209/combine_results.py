"""Combine the requested whole-window p95 reruns with the existing 0.6B results."""

import csv
from itertools import groupby
from pathlib import Path


MODELS = {
    "sdxl-turbo": "SDXL-Turbo",
    "sprint-06b": "Sana-Sprint 0.6B",
    "sprint-16b": "Sana-Sprint 1.6B",
}
FIELDS = [
    "model", "source_run", "seed", "offered_rpm", "p95_s", "p95_outcome",
    "requests_scored", "resolved", "ok", "dropped", "scored_arrival_span_s",
    "completed_images_per_min", "estimated_capacity_rpm", "benchmark_verdict",
    "benchmark_reason", "source_log", "requests_csv",
]


def previous_sprint_results(out: Path):
    previous = out.parent / "p95_revalidation_20261208"
    with (previous / "observations.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["model"] != "sprint-06b":
                continue
            rate = float(row["offered_rpm"])
            with Path(row["requests_csv"]).open(newline="", encoding="utf-8") as timings:
                # Rates in the summary were rounded to three decimal places.
                scored = [
                    req for req in csv.DictReader(timings)
                    if req["measured"] == "1" and abs(float(req["level_rpm"]) - rate) < 0.001
                ]
            yield {
                "model": row["model"],
                "source_run": "2026-12-08",
                "seed": int(row["seed"]),
                "offered_rpm": rate,
                "p95_s": float(row["p95_s"]) if row["p95_s"] else None,
                "requests_scored": len(scored),
                "resolved": int(row["resolved"]),
                "ok": int(row["ok"]),
                "dropped": sum(req["status"] == "dropped" for req in scored),
                "scored_arrival_span_s": float(row["scored_arrival_span_s"]),
                "completed_images_per_min": float(row["images_per_minute"]),
                "estimated_capacity_rpm": float(row["estimated_capacity_rpm"]),
                "benchmark_verdict": row["verdict"],
                "benchmark_reason": row["reason"],
                "source_log": str(previous / f"sprint-06b-{row['phase']}-s{row['seed']}.log"),
                "requests_csv": row["requests_csv"],
            }


def p95_outcome(row):
    if row["resolved"] < row["requests_scored"]:
        return "partial window"
    if row["p95_s"] is None:
        return "unavailable"
    if float(row["p95_s"]) <= 30:
        return "at or below 30 s"
    return "above 30 s"


def write_combined(out: Path, state: dict):
    """Refresh the three-model CSV and readable summary as new levels finish."""
    rows = list(previous_sprint_results(out))
    rows.extend(dict(row, source_run="2026-12-09") for row in state["observations"])
    model_order = list(MODELS)
    rows.sort(key=lambda row: (model_order.index(row["model"]), row["offered_rpm"], row["seed"]))
    for row in rows:
        row["p95_outcome"] = p95_outcome(row)

    csv_path = out / "combined_results.csv"
    with csv_path.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    csv_path.with_suffix(".tmp").replace(csv_path)

    lines = [
        "OpenVINO text-to-image p95 latency at a 30-second target",
        f"Run status is {state['status']}.",
        "",
        "Each complete observation uses all scored requests for its rate and seed.",
        "SDXL-Turbo and Sana-Sprint 1.6B target about 5 min warmup and 15 min scoring.",
        "Sana-Sprint 0.6B uses the Dec 8 rerun with about 2 min warmup and 5 min scoring.",
        "The CSV also includes the benchmark's capacity and stability verdicts.",
    ]
    for model, name in MODELS.items():
        lines.extend(["", name])
        model_rows = [row for row in rows if row["model"] == model]
        if not model_rows:
            lines.append("  Awaiting observations.")
            continue
        for rate, group in groupby(model_rows, key=lambda row: row["offered_rpm"]):
            observations = list(group)
            for row in observations:
                p95 = "unavailable" if row["p95_s"] is None else f"{float(row['p95_s']):.4f} s"
                complete = f"{row['resolved']}/{row['requests_scored']} scored requests resolved"
                outcome = row["p95_outcome"]
                if outcome == "partial window":
                    outcome = "partial window after early stop" if row["benchmark_reason"].startswith("stopped early") else outcome
                lines.append(
                    f"  {rate:g} req/min, seed {row['seed']}, p95 {p95} ({outcome}), {complete}."
                )
            full = [row for row in observations if row["p95_outcome"] in ("at or below 30 s", "above 30 s")]
            seeds = {row["seed"] for row in full}
            if len(seeds) > 1:
                below = sum(row["p95_outcome"] == "at or below 30 s" for row in full)
                lines.append(f"    {below}/{len(full)} full-window runs across {len(seeds)} seeds met the p95 target.")

    summary = out / "summary.txt"
    summary.with_suffix(".tmp").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary.with_suffix(".tmp").replace(summary)
