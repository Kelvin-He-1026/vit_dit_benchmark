"""Render Table 5 and the DiT benchmark figures from the integrated report CSVs."""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


OUT = Path(__file__).resolve().parent
NAVY = "#16334d"
MUTED = "#536b7d"
GRID = "#d8e2ea"
BLUE = "#204e73"
CURVE = "#8da7bc"
RED = "#b9233c"
AMBER = "#a96212"
VIOLET = "#73558b"
PAPER = "#ffffff"
LATEST_MODELS = {"SDXL-Turbo (512 px)", "Sana-Sprint 0.6B", "Sana-Sprint 1.6B"}
FULL_RANGE_INSET = {"SDXL-Turbo (512 px)", "Sana-Sprint 1.6B"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "axes.edgecolor": "#a7bdcc",
    "axes.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "savefig.facecolor": PAPER,
    "figure.facecolor": PAPER,
    "svg.fonttype": "none",
})


def read(filename):
    with (OUT / filename).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def numeric(value):
    if value in ("", None):
        return None
    value = float(value)
    return None if math.isnan(value) else value


def label_number(value, decimals=2):
    value = numeric(value)
    if value is None:
        return "—"
    if math.isinf(value):
        return "∞"
    return f"{value:,.{decimals}f}"


def enabled(value):
    return str(value).lower() in {"1", "true", "yes"}


def layout(row):
    return f"{row['replicas']} × {row['threads']}"


def selected_key(row):
    return row["model"], float(row["sla_s"])


def save(fig, stem):
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=250)
    plt.close(fig)


def render_table(selected):
    fig = plt.figure(figsize=(12.8, 6.05))
    fig.text(.045, .942, "Table 5. Selected OpenVINO CPU serving results",
             fontsize=18, weight="bold")
    fig.text(.045, .895, "FP16 weights  ·  BF16 inference  ·  Batch size 1",
             fontsize=10, color=MUTED)
    ax = fig.add_axes((.045, .205, .91, .637))
    ax.set_axis_off()
    headings = [
        "Model", "SLA\n(s)", "Replicas\n× threads", "Offered\n(req/min)",
        "Completed\n(img/min)", "p95\n(s)", "Users¹\n(30 s)", "Peak RSS\n(GiB)",
    ]
    table_rows = []
    for row in selected:
        note = "²" if row["model"] in LATEST_MODELS else ""
        table_rows.append([
            row["model"] + note, label_number(row["sla_s"], 0), layout(row),
            label_number(row["offered_rpm"]), label_number(row["completed_images_per_min"]),
            label_number(row["p95_s"]), label_number(row["users_30s"], 1),
            label_number(row["peak_aggregate_rss_gib"]),
        ])
    cells = ax.table(cellText=table_rows, colLabels=headings, cellLoc="right",
                     colLoc="center", bbox=[0, 0, 1, 1],
                     colWidths=[.246, .064, .110, .113, .122, .087, .101, .157])
    cells.auto_set_font_size(False)
    cells.set_fontsize(10.6)
    for (row, col), cell in cells.get_celld().items():
        cell.set_linewidth(.65)
        cell.set_edgecolor(GRID)
        cell.set_facecolor("#e5edf4" if row == 0 else ("#f4f8fb" if row % 2 == 0 else PAPER))
        cell.set_height(.12 if row == 0 else .088)
        cell.PAD = .07
        cell.get_text().set_color(NAVY)
        if row == 0:
            cell.get_text().set_weight("bold")
        if col == 0:
            cell.get_text().set_ha("left")
        if col == 2:
            cell.get_text().set_ha("center")
        if row and col == 5:
            cell.get_text().set_weight("bold")
        if row and cell.get_text().get_text() == "—":
            cell.get_text().set_color(MUTED)
    notes = [
        "¹ Estimated users = offered requests/s × (mean successful request latency + 30 s).",
        "² These points meet the measured p95 SLA and trigger the benchmark overload check.",
        "   SDXL-Turbo and Sana-Sprint 1.6B use 10-minute windows. Sana-Sprint 0.6B uses a prior run with about 5 minutes scored.",
        "The other six rows use the original sweeps with 30 scored requests per load level.",
        "An em dash indicates that aggregate peak RSS for the selected run is unavailable.",
    ]
    for index, note in enumerate(notes):
        fig.text(.046, .151 - index * .028, note, color=MUTED, fontsize=9.4)
    save(fig, "table5_openvino_cpu_serving")


def outcome_style(row):
    if "partial" in row["p95_outcome"].lower():
        return "^", VIOLET, False
    p95 = numeric(row["p95_s"])
    if p95 is None:
        return ".", MUTED, True
    if math.isinf(p95):
        return "^", RED, True
    if p95 > float(row["sla_s"]):
        return "x", RED, True
    if row["benchmark_verdict"].upper() == "FAIL":
        return "D", AMBER, True
    return "o", BLUE, True


def plot_points(ax, rows, inf_at, small=False):
    main_pass = [
        (float(row["offered_rpm"]), numeric(row["p95_s"]))
        for row in rows
        if (row["seed"] in ("", "42") or small)
        and numeric(row["p95_s"]) is not None
        and math.isfinite(numeric(row["p95_s"]))
        and "partial" not in row["p95_outcome"].lower()
    ]
    if main_pass:
        xy = sorted(main_pass)
        ax.plot(*zip(*xy), color=CURVE, lw=.85 if small else 1.35, zorder=1)
    for row in rows:
        p95 = numeric(row["p95_s"])
        if p95 is None:
            continue
        x = float(row["offered_rpm"])
        infinite = math.isinf(p95)
        y = inf_at if infinite else p95
        marker, color, filled = outcome_style(row)
        size = 3.2 if small else 5.4
        ax.plot(x, y, linestyle="none", marker=marker, color=color,
                markerfacecolor=color if filled else PAPER, markeredgewidth=1.2,
                markersize=size, zorder=3)
        if enabled(row["selected"]) and not small:
            ax.plot(x, y, linestyle="none", marker="o", markerfacecolor="none",
                    markeredgecolor=NAVY, markersize=9.4, markeredgewidth=1.4, zorder=4)
        if infinite:
            ax.annotate("∞", (x, y), xytext=(0, 3 if small else 5),
                        textcoords="offset points", ha="center", color=RED,
                        fontsize=7 if small else 10, zorder=4, annotation_clip=True)


def format_axis(ax, sla, top):
    ax.set_ylim(0, top)
    ax.axhline(sla, ls=(0, (4, 3)), lw=1.0, color="#cb586a", zorder=2)
    ax.yaxis.grid(color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(labelsize=9, length=3.4)
    ax.spines[["top", "right"]].set_visible(False)


def full_range_inset(ax, rows, sla, top):
    inset = ax.inset_axes((.075, .52, .405, .39))
    inset.set_facecolor("#f8fbfd")
    inset.set_xscale("log", base=2)
    rates = [float(row["offered_rpm"]) for row in rows]
    inset.set_xlim(min(rates) / 1.25, max(rates) * 1.20)
    inset.set_xticks([1, 8, 64, 512] if max(rates) > 200 else [1, 8, 64])
    inset.set_xticklabels(["1", "8", "64", "512"] if max(rates) > 200 else ["1", "8", "64"])
    inset.set_ylim(0, top)
    inset.set_yticks([])
    inset.tick_params(axis="x", labelsize=6.6, length=2, pad=1)
    inset.axhline(sla, ls="--", lw=.55, color="#d96c79")
    inset.set_title("Full sweep (log rate)", fontsize=7.3, color=MUTED, pad=2.6)
    plot_points(inset, rows, top * .74, small=True)


def render_latency(selected, all_rows):
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 9.6))
    fig.subplots_adjust(left=.082, right=.975, bottom=.153, top=.868,
                        wspace=.31, hspace=.58)
    fig.text(.052, .950, "Tail latency under offered load",
             fontsize=19, weight="bold")
    fig.text(.052, .909, "OpenVINO CPU serving  ·  FP16 weights  ·  BF16 inference",
             fontsize=10.8, color=MUTED)
    fig.text(.026, .51, "Measured p95 latency (s)", rotation="vertical",
             va="center", fontsize=11)
    fig.text(.509, .105, "Offered requests per minute", ha="center", fontsize=11)
    for ax, chosen in zip(axes.flat, selected, strict=True):
        key = selected_key(chosen)
        rows = [row for row in all_rows if enabled(row["plot_point"]) and selected_key(row) == key]
        rows.sort(key=lambda row: (float(row["offered_rpm"]), row["seed"]))
        sla = key[1]
        rates = [float(row["offered_rpm"]) for row in rows]
        finite = [float(row["p95_s"]) for row in rows if numeric(row["p95_s"]) is not None
                  and math.isfinite(float(row["p95_s"]))]
        if not rates or not finite:
            raise ValueError(f"No finite plot observations for {key}")
        top = max(sla, max(finite)) * 1.13
        if key[0] in FULL_RANGE_INSET:
            left, right = (248, 315) if key[0].startswith("SDXL") else (59, 94)
        else:
            span = max(rates) - min(rates)
            left, right = min(rates) - .07 * span, max(rates) + .11 * span
        ax.set_xlim(left, right)
        format_axis(ax, sla, top)
        plot_points(ax, rows, top * .86)
        ax.set_title(f"{key[0]}  |  {sla:g} s SLA", loc="left",
                     fontweight="bold", fontsize=11, pad=9)
        ax.text(.987, .055, layout(chosen), transform=ax.transAxes,
                ha="right", fontsize=8.9, color=MUTED)
        if key[0] in FULL_RANGE_INSET:
            full_range_inset(ax, rows, sla, top)
        if key[0] == "Sana-Sprint 0.6B":
            repeat = [row for row in rows if row["seed"] == "43"]
            for row in repeat:
                ax.annotate("seed 43", (float(row["offered_rpm"]), float(row["p95_s"])),
                            xytext=(-7, 7), textcoords="offset points",
                            ha="right", fontsize=7.7, color=MUTED)
    legend = [
        Line2D([], [], marker="o", ls="none", color=BLUE, label="Within SLA, benchmark PASS"),
        Line2D([], [], marker="D", ls="none", color=AMBER, label="Within SLA, benchmark FAIL"),
        Line2D([], [], marker="o", ls="none", color=NAVY, markerfacecolor="none",
               markersize=8, label="Selected point"),
        Line2D([], [], marker="x", ls="none", color=RED, label="Above SLA"),
        Line2D([], [], marker="^", ls="none", color=VIOLET, markerfacecolor="none",
               label="Partial window"),
        Line2D([], [], marker="^", ls="none", color=RED, label="p95 = ∞"),
        Line2D([], [], ls=(0, (4, 3)), color="#d96c79", label="SLA"),
    ]
    fig.legend(handles=legend, ncol=7, loc="lower center", bbox_to_anchor=(.51, .058),
               fontsize=8.65, frameon=False, handletextpad=.5, columnspacing=1.3)
    fig.text(.51, .038,
             "Infinite p95 values are placed near the top of the inset for display. "
             "Partial windows are excluded from full-window qualification.",
             ha="center", fontsize=9, color=MUTED)
    fig.text(.51, .016,
             "SDXL-Turbo and Sana-Sprint 1.6B use 10-minute windows. "
             "Sana-Sprint 0.6B uses an earlier run with about 5 minutes scored.",
             ha="center", fontsize=9, color=MUTED)
    save(fig, "figure_openvino_p95_sweeps")


def render_heatmap(selected):
    fields = ("queue_wait_p95_s", "text_encode_mean_s", "denoise_mean_s",
              "vae_decode_mean_s", "jpeg_encode_mean_s")
    titles = ["Queue wait\n(p95)", "Text encoding\n(mean)", "Denoising\n(mean)",
              "VAE decode\n(mean)", "JPEG encode\n(mean)"]
    values = [[numeric(row[field]) for field in fields] for row in selected]
    heat = [[math.nan if value is None else value for value in row] for row in values]
    vmax = max(value for row in values for value in row if value is not None)
    fig = plt.figure(figsize=(12.8, 6.35))
    fig.text(.055, .937, "Stage timing breakdown",
             fontsize=18, weight="bold")
    fig.text(.055, .888, "Stage times at the operating points selected in Table 5",
             fontsize=10.5, color=MUTED)
    ax = fig.add_axes((.25, .17, .65, .585))
    cmap = matplotlib.colormaps["Blues"].copy()
    cmap.set_bad("#f1f4f7")
    image = ax.imshow(heat, cmap=cmap, aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(range(len(fields)), titles)
    ax.set_yticks(range(len(selected)), [row["model"] for row in selected])
    ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False,
                   length=0, pad=9, labelsize=10.4)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_xticks([index - .5 for index in range(len(fields) + 1)], minor=True)
    ax.set_yticks([index - .5 for index in range(len(selected) + 1)], minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color=PAPER, lw=1.4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            ax.text(j, i, label_number(value, 3 if value is not None and value < .1 else 2),
                    ha="center", va="center", fontsize=10.4,
                    color=PAPER if value is not None and value / vmax > .58 else NAVY)
    legend_ax = fig.add_axes((.922, .17, .012, .585))
    legend = fig.colorbar(image, cax=legend_ax)
    legend.set_label("Seconds", color=MUTED, fontsize=9, labelpad=6)
    legend.outline.set_visible(False)
    legend.ax.tick_params(length=2.5, labelsize=8.3)
    fig.text(.25, .101,
             "Queue wait is a percentile. Component means use successful requests.",
             fontsize=9.6, color=MUTED)
    fig.text(.25, .065,
             "The stage statistics use different aggregations and should be read individually.",
             fontsize=9.6, color=MUTED)
    save(fig, "figure_openvino_stage_times")


def main():
    selected = read("selected_serving_results.csv")
    all_rows = read("dit_output.csv")
    if len(selected) != 9 or len({selected_key(row) for row in selected}) != 9:
        raise ValueError("Expected nine distinct selected model and SLA pairs")
    if any("Large Turbo" in row["model"] and float(row["sla_s"]) != 30 for row in all_rows):
        raise ValueError("SD3.5 Large Turbo should include the 30-second SLA only")
    render_table(selected)
    render_latency(selected, all_rows)
    render_heatmap(selected)


if __name__ == "__main__":
    main()
