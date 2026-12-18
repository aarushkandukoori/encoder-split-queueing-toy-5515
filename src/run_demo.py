"""Run the toy demo: P90 time to first token versus request rate.

Toy illustration on synthetic data only. Inspired by Socek et al.,
Workload-Dependent Latency Benefits of Heterogeneous E/PD Disaggregation in
Dynamo for Multimodal Inference (arXiv:2612.15515). Nothing here reproduces or
checks any number from that paper. All parameters are the toy's own.

Usage, from the repo root:  python3 src/run_demo.py
Needs only the Python 3 standard library. If matplotlib is installed it draws
the figure, otherwise a small built-in PNG writer draws a simpler version.
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import sim  # noqa: E402
import png_fallback  # noqa: E402

ROOT = os.path.dirname(HERE)
RESULTS_DIR = os.path.join(ROOT, "results")

RATES = [round(0.5 + 0.25 * i, 2) for i in range(29)]  # 0.5 to 7.5 requests per second
LIGHT_RATE = 0.5
MID_RATE = 5.0
Y_MIN, Y_MAX = 100.0, 20000.0  # plot range in ms, larger values are clipped
FAST_LINK_MS, SLOW_LINK_MS = 4.0, 56.0  # toy per-image embedding transfer times

VARIANTS = [
    ("shared", "shared accelerator (encode + prefill)", None),
    ("split_fast", f"split, fast link ({FAST_LINK_MS:g} ms per image)", FAST_LINK_MS),
    ("split_slow", f"split, slow link ({SLOW_LINK_MS:g} ms per image)", SLOW_LINK_MS),
]
STYLES = {  # black and white friendly: line style, marker, gray level (0 is black)
    "shared": ("-", "o", 0.0),
    "split_fast": ("--", "s", 0.4),
    "split_slow": (":", "^", 0.15),
}
DASHES = {"-": None, "--": (9, 5), ":": (2, 4)}
TITLE = "P90 TTFT vs request rate (toy queueing model, synthetic data)"
XLABEL = "arrival rate (requests per second)"
YLABEL = "P90 time to first token (ms, log scale)"
NOTE = "thin vertical lines: analytic bottleneck rate per layout"


def sweep():
    """P90 TTFT for every layout at every arrival rate."""
    curves = {key: [] for key, _, _ in VARIANTS}
    for rate in RATES:
        trace = sim.make_trace(rate)
        for key, _, link in VARIANTS:
            if link is None:
                tt = sim.ttft_shared(trace)
            else:
                tt = sim.ttft_split(trace, link)
            curves[key].append(sim.p90_ttft(tt))
    return curves


def onset_rate(p90s):
    """First swept rate where P90 is more than twice its own light-load value."""
    for rate, v in zip(RATES, p90s):
        if v > 2.0 * p90s[0]:
            return rate
    return "none in sweep"


def plot_matplotlib(curves, caps, path):
    """Draw the figure with matplotlib (Agg backend, 900x600 px)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=120)
    for key, label, _ in VARIANTS:
        ls, mk, g = STYLES[key]
        ys = [min(v, Y_MAX) for v in curves[key]]
        ax.plot(RATES, ys, linestyle=ls, marker=mk, color=str(g), markersize=4,
                markerfacecolor="white", linewidth=1.6, label=label)
        ax.axvline(caps[key], linestyle=ls, color=str(g), linewidth=0.8, alpha=0.7)
    ax.set_yscale("log")
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_xlim(RATES[0] - 0.1, RATES[-1] + 0.1)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL)
    ax.set_title(TITLE, fontsize=10)
    ax.grid(True, which="major", color="0.88")
    ax.legend(loc="upper left", fontsize=8)
    ax.text(0.99, 0.02, NOTE + ", values above 20 s clipped", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_fallback(curves, caps, path):
    """Draw a simpler figure with the standard-library PNG writer."""
    series = []
    for key, label, _ in VARIANTS:
        ls, mk, g = STYLES[key]
        series.append({"label": label, "ys": curves[key], "gray": int(g * 255),
                       "dash": DASHES[ls], "marker": mk, "vline": caps[key]})
    png_fallback.line_chart(path, RATES, series, TITLE, XLABEL, YLABEL,
                            xlim=(RATES[0] - 0.1, RATES[-1] + 0.1), ylim=(Y_MIN, Y_MAX),
                            xticks=[1, 2, 3, 4, 5, 6, 7],
                            yticks=[100, 200, 500, 1000, 2000, 5000, 10000, 20000],
                            note=NOTE)


def main():
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    curves = sweep()
    caps = {"shared": sim.capacity_shared_rps(),
            "split_fast": sim.capacity_split_rps(FAST_LINK_MS),
            "split_slow": sim.capacity_split_rps(SLOW_LINK_MS)}
    i_light = RATES.index(LIGHT_RATE)
    i_mid = RATES.index(MID_RATE)

    results = {}
    for key, _, _ in VARIANTS:
        results[f"p90_light_{key}_ms"] = round(curves[key][i_light], 1)
    for key, _, _ in VARIANTS:
        results[f"p90_at5rps_{key}_ms"] = round(curves[key][i_mid], 1)
    for key, _, _ in VARIANTS:
        results[f"onset2x_{key}_rps"] = onset_rate(curves[key])
    for key, _, _ in VARIANTS:
        results[f"cap_{key}_rps"] = round(caps[key], 2)
    with open(os.path.join(RESULTS_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    fig_path = os.path.join(RESULTS_DIR, "figure.png")
    try:
        plot_matplotlib(curves, caps, fig_path)
        backend = "matplotlib"
    except Exception:
        plot_fallback(curves, caps, fig_path)
        backend = "built-in PNG writer"

    print("Toy tandem-queue demo on synthetic data (not a measurement of any real system)")
    print(f"{'layout':<44}{'P90 light':>11}{'P90 5rps':>11}{'2x onset':>10}{'cap':>7}")
    for key, label, _ in VARIANTS:
        onset = results[f"onset2x_{key}_rps"]
        onset_s = f"{onset:g}" if isinstance(onset, float) else str(onset)
        print(f"{label:<44}{curves[key][i_light]:>9.0f}ms{curves[key][i_mid]:>9.0f}ms"
              f"{onset_s:>10}{caps[key]:>7.2f}")
    print(f"P90 light is at {LIGHT_RATE:g} requests per second. Onset is the first swept rate")
    print("where P90 exceeds twice its own light-load value. cap is the analytic bottleneck rate.")
    print(f"Figure drawn with {backend}. Wrote results/results.json and results/figure.png")
    print(f"Runtime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
