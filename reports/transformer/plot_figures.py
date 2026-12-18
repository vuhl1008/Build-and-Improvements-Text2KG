"""Generate the four standalone vector figures from the Improved training and evaluation logs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[1]
FIGURES = REPORT / "figures"
INK, TEAL, RUST, PURPLE = "#203044", "#217867", "#AF502F", "#774685"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#939DA7",
    "axes.axisbelow": True, "grid.color": "#D5DCE2", "grid.linewidth": 0.6,
})


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def decimal(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def save(fig, filename):
    fig.savefig(FIGURES / filename, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def learning_rate():
    history = read("hung_result_1/history_improved.json")
    epochs = np.array([row["epoch"] for row in history])
    duration = epochs[-1]
    warmup = duration * 0.1
    t = np.linspace(0, duration, 601)
    phase = (t - warmup) / (duration - warmup)
    rate = 3 * np.where(t < warmup, t / warmup, .05 + .95 * (1 + np.cos(np.pi * phase)) / 2)

    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    ax.axvspan(0, warmup, color="#F9E9CB", label="Warmup · 10% số bước")
    ax.axvspan(warmup, duration, color="#F2EFF6", label="Cosine decay")
    ax.plot(t, rate, color=PURPLE, linewidth=1.8)
    ax.scatter(epochs, [row["lr"] * 1e4 for row in history], marker="D",
               color=PURPLE, s=15, zorder=3, label="Cuối epoch")
    ax.set(xlim=(0, duration), ylim=(0, 3.25), xticks=[0, 1.5, 3, 6, 9, 12, 15],
           xlabel="Epoch", ylabel="Learning rate (×10⁻⁴)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: decimal(y, 1)))
    ax.grid(axis="y", linestyle=":")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    save(fig, "learning-rate.pdf")


def decoding_speed(g4, g6):
    configs = [(g4, "greedy", "Greedy"), (g4, "greedy_cached", "Greedy + KV Cache"),
               (g4, "pld", "PLD"), (g4, "pld_v2", "PLD-v2"),
               (g4, "draft_model", "Draft Model (2 lớp)"),
               (g6, "greedy_cached", "Greedy + KV Cache"), (g6, "pld_v2", "PLD-v2"),
               (g6, "draft_model", "Draft Model (2 lớp)")]
    fig, ax = plt.subplots(figsize=(5.1, 3.65))
    baseline = g4["greedy"]["efficiency"]["latency_ms_per_sample"]
    positions = [0, 1, 2, 3, 4, 6, 7, 8]
    for y, (results, mode, label) in zip(positions, configs):
        metrics = results[mode]["efficiency"]
        assert metrics["exact_token_match_vs_first_mode"] == 1.0
        speed = metrics["tokens_per_second"]
        ratio = baseline / metrics["latency_ms_per_sample"]
        ax.barh(y, speed, height=.62, color=TEAL if mode == "pld_v2" else "#58718A")
        ax.text(speed + 3, y, f"{decimal(speed, 1)}  ({decimal(ratio, 2)}×)",
                va="center", fontsize=8)
    ax.text(0, -.84, "Lượt γ = 4", va="center", weight="bold")
    ax.text(0, 5.16, "Lượt γ = 6", va="center", weight="bold")
    ax.set(yticks=positions, yticklabels=[c[2] for c in configs], ylim=(8.55, -1.25),
           xlim=(0, 241), xticks=[0, 50, 100, 150, 200], xlabel="Thông lượng (token/giây)")
    ax.grid(axis="x", linestyle=":")
    ax.tick_params(axis="y", length=0)
    save(fig, "decoding-speed.pdf")


def validation_test(test):
    validation = read("hung_result_2/eval_validation_seen.json")["results"]["greedy_cached"]
    fig, ax = plt.subplots(figsize=(4.8, 2.65))
    x = np.arange(4)
    for run, label, color, offset in [(validation, "Validation", TEAL, -.19),
                                      (test, "Test", RUST, .19)]:
        quality = run["quality"]
        groups = [quality["overall"], *(quality["by_triple_count"][k] for k in ("1", "2", ">=3"))]
        values = [100 * g["micro_f1"] for g in groups]
        bars = ax.bar(x + offset, values, width=.36, color=color, label=label)
        ax.bar_label(bars, labels=[decimal(v, 1) for v in values], fontsize=8, padding=2)
    ax.set(xticks=x, xticklabels=["Tổng thể", "1 bộ ba", "2 bộ ba", "≥3 bộ ba"],
           ylim=(0, 102), yticks=range(0, 101, 20), ylabel="Micro-F1 (%)")
    ax.grid(axis="y", linestyle=":")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.0))
    save(fig, "validation-test.pdf")


def attention_masks():
    pad = np.broadcast_to(np.arange(5) == 4, (5, 5))
    future = np.triu(np.ones((5, 5), dtype=bool), k=1)
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.28))
    for ax, mask, title in zip(axes, (pad, future, pad | future),
                               ("Che PAD", "Che tương lai", "Kết hợp bằng OR")):
        for i, j in np.ndindex(mask.shape):
            blocked = mask[i, j]
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, edgecolor="white",
                                   facecolor=INK if blocked else "#E0F1EA", linewidth=1))
            ax.text(j, i, "×" if blocked else "·", ha="center", va="center",
                    color="white" if blocked else TEAL, fontsize=11, weight="bold")
        ax.set(xlim=(-.5, 4.5), ylim=(4.5, -.5), aspect="equal",
               xticks=range(5), yticks=range(5),
               xticklabels=["k₁", "k₂", "k₃", "k₄", "PAD"],
               yticklabels=["q₁", "q₂", "q₃", "q₄", "q₅"])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, labelsize=9, pad=2)
        ax.set_title(title, fontsize=11, weight="bold", color=TEAL, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(left=.05, right=.99, bottom=.2, top=.76, wspace=.20)
    fig.text(.5, .075, "·  Được phép chú ý       ×  Bị che", ha="center", fontsize=10)
    save(fig, "attention-masks.pdf")


if __name__ == "__main__":
    g4 = read("hung_result_2/eval_all_5_modes_g4.json")["results"]
    g6 = read("hung_result_2/eval_spec_g6.json")["results"]
    learning_rate()
    decoding_speed(g4, g6)
    validation_test(g4["greedy"])
    attention_masks()
