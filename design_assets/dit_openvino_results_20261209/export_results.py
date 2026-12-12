"""Export traceable OpenVINO CPU DiT serving results for the updated report."""

import csv
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import re
import statistics

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT / "output_SR630_6740P_L4"
HISTORIC = DATA / "server_dit_output"

MODELS = {
    "stabilityai/sdxl-turbo": "SDXL-Turbo (512 px)",
    "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers": "Sana-Sprint 0.6B",
    "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers": "Sana-Sprint 1.6B",
    "Efficient-Large-Model/Sana_600M_1024px_diffusers": "Sana 600M",
    "Efficient-Large-Model/Sana_1600M_1024px_diffusers": "Sana 1600M",
    "stabilityai/stable-diffusion-3.5-large-turbo": "SD3.5 Large Turbo",
    "black-forest-labs/FLUX.2-klein-4B": "FLUX.2 Klein 4B",
    "Tongyi-MAI/Z-Image-Turbo": "Z-Image-Turbo",
    "stabilityai/stable-diffusion-3.5-medium": "SD3.5 Medium",
}
LATEST_RATES = {"sdxl-turbo": 296, "sprint-06b": 157.05, "sprint-16b": 86.673}
HISTORIC_LAYOUTS = {
    "Sana 600M": (12, 8),
    "Sana 1600M": (4, 24),
    "SD3.5 Large Turbo": (2, 48),
    "FLUX.2 Klein 4B": (2, 48),
    "Z-Image-Turbo": (2, 48),
    "SD3.5 Medium": (2, 48),
}
HISTORIC_STAGES = {
    "queue_wait_p95_s": "queue_wait_ms",
    "text_encode_mean_s": "text_encode_ms",
    "denoise_mean_s": "denoise_ms",
    "vae_decode_mean_s": "vae_decode_ms",
    "jpeg_encode_mean_s": "jpeg_encode_ms",
}

FIELDS = (
    "model", "model_id", "sla_s", "replicas", "threads", "batch_size", "resolution",
    "steps", "backend", "device", "compute_precision", "weights", "seed",
    "test_protocol", "scored_window_s", "warmup_requests", "offered_rpm",
    "completed_images_per_min", "p95_s", "p95_met", "p95_outcome", "mean_latency_s",
    "users_30s", "peak_aggregate_rss_gib", "rss_source", "queue_wait_p95_s",
    "text_encode_mean_s", "denoise_mean_s", "vae_decode_mean_s", "jpeg_encode_mean_s",
    "estimated_capacity_rpm", "requests_scored", "resolved", "ok", "dropped",
    "scored_arrival_span_s", "benchmark_verdict", "benchmark_reason", "selected",
    "plot_point", "source_run", "run_code", "source_log", "requests_csv",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def relative(path):
    return str(path.relative_to(ROOT))


def source_path(value):
    # Resolve paths even if the source reports were generated from another clone.
    tail = value.split(f"{DATA.name}/", 1)[-1]
    return DATA / tail


@lru_cache(maxsize=None)
def log_fields(log):
    fields = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\s*([\w /%_-]+?)\s*:\s*(.*)$", line)
        if match:
            fields[match[1]] = match[2]
    return fields


@lru_cache(maxsize=None)
def scored_levels(path):
    levels = defaultdict(list)
    for row in read_csv(path):
        if row["measured"] == "1":
            levels[float(row["level_rpm"])].append(row)
    return levels


def get_requests(raw, rate):
    matches = [rows for key, rows in scored_levels(raw).items() if abs(key - rate) < 0.001]
    if len(matches) != 1:
        raise ValueError(f"{raw} cannot identify one level at {rate:g} req/min")
    return matches[0]


def mean(rows, field):
    values = [float(row[field]) for row in rows if row[field] not in ("-", "", "nan", "inf")]
    return statistics.fmean(values) if values else None


def percentile95(values):
    # Apply the original harness's timeout handling and p95 interpolation.
    ranked = sorted(1e12 if math.isinf(value) else value for value in values)
    rank = (len(ranked) - 1) * 0.95
    lower = math.floor(rank)
    upper = min(lower + 1, len(ranked) - 1)
    value = ranked[lower] + (rank - lower) * (ranked[upper] - ranked[lower])
    return "inf" if value >= 5e11 else value


def metrics(scored, rate, sla_s, replicas):
    resolved = [row for row in scored if row["status"] in ("ok", "dropped", "error")]
    ok = [row for row in resolved if row["status"] == "ok"]
    mean_latency = mean(ok, "latency_s")
    start = min(float(row["scheduled_offset_s"]) for row in scored)
    latest_arrival = max(float(row["scheduled_offset_s"]) for row in scored
                         if row["status"] != "not_sent")
    p95 = percentile95([float(row["latency_s"]) for row in resolved]) if resolved else None
    full_window = len(scored) == len(resolved)
    p95_met = int(float(p95) <= sla_s) if full_window and p95 is not None else None
    if not full_window:
        outcome = "partial window"
    elif p95_met is None:
        outcome = "unavailable"
    elif p95_met:
        outcome = f"at or below {sla_s:g} s"
    else:
        outcome = f"above {sla_s:g} s"
    per_request_service = [
        float(row["service_s"]) / max(1, int(row["batch_size"])) for row in ok
        if row["service_s"] not in ("-", "", "nan", "inf")
    ]
    window = max(float(row["done_offset_s"]) for row in resolved) - start if resolved else 0
    return {
        "completed_images_per_min": 60 * len(ok) / window if window > 0 else None,
        "p95_s": p95,
        "p95_met": p95_met,
        "p95_outcome": outcome,
        "mean_latency_s": mean_latency,
        "users_30s": rate / 60 * (mean_latency + 30) if mean_latency is not None else None,
        "queue_wait_p95_s": percentile95([float(row["queue_wait_s"]) for row in ok]) if ok else None,
        "text_encode_mean_s": mean(ok, "text_encode_s"),
        "denoise_mean_s": mean(ok, "denoise_s"),
        "vae_decode_mean_s": mean(ok, "decode_s"),
        "jpeg_encode_mean_s": mean(ok, "jpeg_s"),
        "estimated_capacity_rpm": replicas * 60 / statistics.fmean(per_request_service)
        if per_request_service else None,
        "requests_scored": len(scored),
        "resolved": len(resolved),
        "ok": len(ok),
        "dropped": sum(row["status"] == "dropped" for row in resolved),
        "scored_arrival_span_s": latest_arrival - start,
    }


def rss_for_rate(fields, rate):
    winner = fields.get("max_requests_per_minute")
    rss = fields.get("total_rss_gib_max")
    if rss and winner and abs(float(winner) - rate) < 0.001:
        return float(rss), "same operating point (benchmark winning level)"
    return None, "not recorded for this operating point"


def original_sweeps():
    summary = {row["files"]: row for row in read_csv(DATA / "consolidated_results_SR630.csv")}
    for row in read_csv(DATA / "consolidated_combined_SR630.csv"):
        if (row["script"], row["backend"], row["device"]) != ("server_dit_benchmark", "openvino", "cpu"):
            continue
        model = MODELS[row["model"]]
        sla_s = int(row["sla_seconds"])
        if model == "SD3.5 Large Turbo" and sla_s != 30:
            continue
        save = summary[row["file"]]
        log = HISTORIC / row["file"]
        raw = log.with_name(log.stem + "_requests.csv")
        rate = float(row["requests_per_minute"]) if row["requests_per_minute"] else None
        replicas, threads = int(row["replicas"]), int(row["threads"])
        batch_size = int(row["batch_size"])
        plot_point = (
            HISTORIC_LAYOUTS.get(model) == (replicas, threads) and batch_size == 1
            and save["ov_weights"] == "fp16"
        )
        selected = plot_point and (row["is_best"] == "yes")
        fields = log_fields(log)
        result = dict(
            model=model, model_id=row["model"], sla_s=sla_s, replicas=replicas,
            threads=threads, batch_size=batch_size, resolution=save["resolution"],
            steps=save["steps"], backend="openvino", device="cpu",
            compute_precision=row["dtype"], weights=save["ov_weights"],
            seed=save["seed"], test_protocol="fixed request count",
            warmup_requests=save["warmup_requests"], offered_rpm=rate,
            benchmark_verdict=row["result"], benchmark_reason=row["note"],
            selected=int(selected), plot_point=int(plot_point), source_run="original sweep",
            run_code=row["run_code"], source_log=relative(log), requests_csv=relative(raw),
        )
        if rate is not None:
            result.update(metrics(get_requests(raw, rate), rate, sla_s, replicas))
            result["peak_aggregate_rss_gib"], result["rss_source"] = rss_for_rate(fields, rate)
        else:
            result.update(p95_outcome="no capacity", rss_source="no measured operating point")
        if selected:
            # The published baseline table uses the winning-level log fields.
            result["completed_images_per_min"] = float(save["images_per_second"]) * 60
            result["p95_s"] = float(save["p95_ms"]) / 1000
            result["mean_latency_s"] = float(save["avg_ms_per_image"]) / 1000
            result["users_30s"] = rate / 60 * (result["mean_latency_s"] + 30)
            for key, source in HISTORIC_STAGES.items():
                result[key] = float(save[source]) / 1000
        yield result


def followup_sources():
    latest = DATA / "p95_10min_sweep_20261209" / "combined_results.csv"
    yield from ((row, True) for row in read_csv(latest))
    full = DATA / "p95_full_window_20261209" / "combined_results.csv"
    yield from ((row, False) for row in read_csv(full) if row["model"] != "sprint-06b")
    earlier = DATA / "p95_revalidation_20261208"
    for row in read_csv(earlier / "observations.csv"):
        if row["model"] == "sprint-06b":
            continue
        yield ({
            **row,
            "source_log": str(earlier / f"{row['model']}-{row['phase']}-s{row['seed']}.log"),
            "source_run": "2026-12-08 (count-based rerun)",
            "benchmark_verdict": row["verdict"],
            "benchmark_reason": row["reason"],
        }, False)


def followup_sweeps():
    for row, latest in followup_sources():
        log, raw = source_path(row["source_log"]), source_path(row["requests_csv"])
        fields = log_fields(log)
        model_id = fields["Model"]
        rate = float(row["offered_rpm"])
        scored = get_requests(raw, rate)
        # The serving logs print 3 decimals while request files retain 4.
        window_s = int(row["scored_window_s"]) if row.get("scored_window_s") else None
        warmup = re.search(r"(\d+) warmup", fields.get("Requests", fields.get("Measure", "")))
        replicas = int(fields["Replicas"])
        result = dict(
            model=MODELS[model_id], model_id=model_id, sla_s=30, replicas=replicas,
            threads=int(fields["Threads"]), batch_size=1, resolution=fields["Resolution"],
            steps=int(fields["Steps"]), backend="openvino", device="cpu",
            compute_precision=fields["Dtype"], weights=fields["OV weights"], seed=int(row["seed"]),
            test_protocol="fixed duration" if window_s else "fixed request count",
            scored_window_s=window_s, warmup_requests=int(warmup[1]) if warmup else None,
            offered_rpm=rate, benchmark_verdict=row["benchmark_verdict"],
            benchmark_reason=row["benchmark_reason"], selected=int(
                latest and LATEST_RATES[row["model"]] == rate
            ),
            plot_point=int(latest), source_run=row["source_run"], run_code=fields["Run code"],
            source_log=relative(log), requests_csv=relative(raw),
        )
        result.update(metrics(scored, rate, 30, replicas))
        result["peak_aggregate_rss_gib"], result["rss_source"] = rss_for_rate(fields, rate)
        yield result


def main():
    rows = [*original_sweeps(), *followup_sweeps()]
    order = list(MODELS.values())
    rows.sort(key=lambda row: (
        order.index(row["model"]), not row["selected"], not row["plot_point"],
        row["offered_rpm"] or 0,
    ))
    selected = [row for row in rows if row["selected"]]
    assert Counter(row["model"] for row in selected) == Counter(order)
    assert all(row["p95_met"] == 1 for row in selected)
    assert len({(row["requests_csv"], row["offered_rpm"]) for row in rows}) == len(rows)
    write_csv(OUT / "dit_output.csv", rows)
    write_csv(OUT / "selected_serving_results.csv", selected)
    print(f"Exported {len(rows)} operating-point records and {len(selected)} report selections")


if __name__ == "__main__":
    main()
