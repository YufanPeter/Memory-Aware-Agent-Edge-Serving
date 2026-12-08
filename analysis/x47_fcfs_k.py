"""X47 (nod): FIFO fixed-K sweep at 16k x4 on dev, the motivation figure for the final report.

Fixed concurrency K must reserve the pool for all K agents' peaks: below the safe K the pool sits
idle, above it every in-flight request overflows. Goodput is the report's metric (EM-correct
tasks per minute over the whole run, failures counted wrong).

Data (dev_long_200, 16k pool, tool delay x4, B1 = FIFO fixed K, pinned slots, llama.cpp purge):
  K = 1, 2, 8, 16: kvsweep/results/fcfs_k_16k_d4 (X27, 1 rep each)
  K = 4, 6 and ours (omega = 1): results/repro_16k_d4 (X21, 3 reps each)
Both sweeps ran on the same g5.xlarge (A10G), llama.cpp b11960, 2026-11-24/25.

    <python with matplotlib> analysis/x47_fcfs_k.py   # writes docs/figures/x47/fcfs_k_16k_d4.{pdf,png}
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    1: ROOT / "kvsweep/results/fcfs_k_16k_d4/c16k_d4_b1_k1",
    2: ROOT / "kvsweep/results/fcfs_k_16k_d4/c16k_d4_b1_k2",
    4: ROOT / "results/repro_16k_d4/c16k_d4_b1_k4",
    6: ROOT / "results/repro_16k_d4/c16k_d4_b1_k6",
    8: ROOT / "kvsweep/results/fcfs_k_16k_d4/c16k_d4_b1_k8",
    16: ROOT / "kvsweep/results/fcfs_k_16k_d4/c16k_d4_b1_k16",
}
OURS = ROOT / "results/repro_16k_d4/c16k_d4_ours"
OUT = ROOT / "docs/figures/x47"

# Reference palette (dataviz skill, light mode; print figure): slot 1 blue, slot 2 orange.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def load(run_dir: Path) -> list[dict]:
    return [json.loads((rep / "summary.json").read_text()) for rep in sorted(run_dir.glob("rep*"))]


def stats(reps: list[dict], key) -> tuple[float, float, float]:
    vals = [key(r) for r in reps]
    return statistics.mean(vals), min(vals), max(vals)


def goodput(r: dict) -> float:
    return r["goodput_tasks_per_min"] or 0.0


def done_pct(r: dict) -> float:
    return 100.0 * r["completed"] / r["n_tasks"]


def main() -> None:
    ks = sorted(RUNS)
    reps = {k: load(RUNS[k]) for k in ks}
    ours = load(OURS)
    gp = {k: stats(reps[k], goodput) for k in ks}
    dn = {k: stats(reps[k], done_pct) for k in ks}
    ovf = {k: statistics.mean(r["kv"]["overflows"] for r in reps[k]) for k in ks}
    o_gp = stats(ours, goodput)
    o_dn = stats(ours, done_pct)

    x = list(range(len(ks)))          # K is ordinal here: 1, 2, 4, 6, 8, 16
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "font.family": "serif"})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.4), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12})
    fig.patch.set_facecolor(SURFACE)

    for ax, data, o, ylabel in ((ax1, gp, o_gp, "Goodput (correct/min)"),
                                (ax2, dn, o_dn, "Completed (%)")):
        mean = [data[k][0] for k in ks]
        lo = [data[k][0] - data[k][1] for k in ks]
        hi = [data[k][2] - data[k][0] for k in ks]
        ax.axhspan(o[1], o[2], color=ORANGE, alpha=0.12, lw=0, zorder=1)
        ax.axhline(o[0], color=ORANGE, lw=2, ls=(0, (4, 2)), zorder=2)
        ax.plot(x, mean, color=BLUE, lw=2, zorder=3)
        ax.errorbar(x, mean, yerr=[lo, hi], fmt="o", ms=5, color=BLUE, mec=SURFACE, mew=1.5,
                    elinewidth=1.2, capsize=0, zorder=4)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    ax1.set_ylim(0, 18)
    ax2.set_ylim(0, 105)
    # Direct labels instead of a legend box (two series, both labelled once).
    ax1.text(0.05, o_gp[0] + 0.7, r"KV manager (ours, $\omega$=1)", color=TEXT, fontsize=7)
    ax1.text(1.3, 3.0, "FIFO, fixed K (B1)", color=TEXT, fontsize=7)
    # Overflows per run: the reason goodput falls past the safe K. Labels sit below-left of the
    # falling line; K=16's points back to its marker with a thin leader.
    spots = {6: (2.9, 78), 8: (3.9, 40), 16: (4.0, 10)}
    for k, (tx, ty) in spots.items():
        i = ks.index(k)
        ax2.annotate(f"{ovf[k]:.0f} overflows", (i, dn[k][0]), xytext=(tx, ty), ha="right",
                     fontsize=6.5, color=TEXT2,
                     arrowprops={"arrowstyle": "-", "color": TEXT2, "lw": 0.6} if k == 16 else None)
    ax2.set_xticks(x, [str(k) for k in ks])
    ax2.set_xlabel("Fixed concurrency K")
    fig.align_ylabels((ax1, ax2))

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fcfs_k_16k_d4.{ext}", dpi=300, bbox_inches="tight")

    print("K  reps  goodput mean (min-max)   done% mean   overflows/run")
    for k in ks:
        g, d = gp[k], dn[k]
        print(f"{k:<3}{len(reps[k]):<6}{g[0]:6.2f} ({g[1]:.2f}-{g[2]:.2f})      {d[0]:6.1f}      {ovf[k]:6.1f}")
    print(f"ours {len(ours)}   {o_gp[0]:6.2f} ({o_gp[1]:.2f}-{o_gp[2]:.2f})      {o_dn[0]:6.1f}")


if __name__ == "__main__":
    main()
