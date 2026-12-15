"""Draw the report figures from the committed results files.

    py -3.10 report/make_figures.py

Needs pandas and matplotlib (report/requirements.txt), not the dataset or CLIP. Writes PNG files
to report/figures/. The demo screenshot (figure 4) is taken from the Space by hand.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "report" / "figures"

# The colours of the demo chart (app/views.py), checked there for colour blindness and contrast.
ASKPHOTO, UNSURE, RANDOM = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, LIGHT = "#191919", "#666666", "#e5e5e5", "#a3a3a3"
AMBER = "#f2a600"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.edgecolor": LIGHT,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "savefig.dpi": 300,
})


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def system_figure():
    """Figure 1: how one report goes through the system."""
    fig, ax = plt.subplots(figsize=(6.3, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, text, edge=LIGHT, face="white", bold=False, size=7.6):
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                    linewidth=1.0, edgecolor=edge, facecolor=face))
        ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=size, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.35)

    def arrow(x0, y0, x1, y1, label=None, label_at=None):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=0.9, shrinkA=0, shrinkB=0))
        if label:
            lx, ly = label_at
            ax.text(lx, ly, label, fontsize=7, color=MUTED, ha="left", va="center", style="italic")

    main_x, main_w = 3, 54
    side_x, side_w = 71, 28
    rows = {"report": 93, "text": 80, "policy": 67, "ask": 54, "photo": 41, "checks": 28, "fused": 15}
    h = 9.5
    box(main_x, rows["report"], main_w, h,
        "Text report from a reporter\ne.g. “Hurricane update from our street tonight”")
    box(main_x, rows["text"], main_w, h,
        "CLIP text encoder (frozen) → text-only model\nprobabilities of the five teams")
    box(main_x, rows["policy"], main_w, h,
        "Ask policy (logistic regression)\nseven numbers from the text-only model → photo score")
    box(main_x, rows["ask"], main_w, h, "Photo score ≥ 0.476?\n(about 30% of reports)",
        edge=AMBER, face="#fff8e6", bold=True)
    box(main_x, rows["photo"], main_w, h, "The reporter is asked for a photo")
    box(main_x, rows["checks"], main_w, h,
        "Quality check (sharpness) and match check\n(CLIP similarity of the text and the photo)")
    box(main_x, rows["fused"], main_w, h,
        "CLIP image encoder (frozen) → text + image model\n→ team", edge=ASKPHOTO)
    box(side_x, rows["ask"], side_w, h, "Team from the text\n(no photo asked)", edge=MUTED)
    box(side_x, rows["checks"], side_w, h, "Team from the text\n(the reporter is asked again)", edge=MUTED)
    box(side_x, rows["fused"], side_w, 12.5,
        "Warning to the operator if the\ntext-only and the image-only\nmodel name different teams", edge=UNSURE, size=7)

    centre = main_x + main_w / 2
    order = ["report", "text", "policy", "ask", "photo", "checks", "fused"]
    for upper, lower in zip(order, order[1:]):
        arrow(centre, rows[upper] - h / 2, centre, rows[lower] + h / 2,
              label={"ask": "yes", "checks": "passes"}.get(upper),
              label_at=(centre + 1.2, (rows[upper] + rows[lower]) / 2))
    edge = main_x + main_w
    arrow(edge, rows["ask"], side_x, rows["ask"], "no", (edge + 2, rows["ask"] + 2.6))
    arrow(edge, rows["checks"], side_x, rows["checks"], "fails, or\nno photo", (edge + 1.2, rows["checks"] - 4.2))
    arrow(edge, rows["fused"], side_x, rows["fused"])
    ax.text(main_x, 4.5, "Text first: every report. Photo: only when asked, and only if it passes both checks.",
            fontsize=7, color=MUTED, ha="left", va="center")
    fig.savefig(OUT / "fig1_system.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def curve_figure():
    """Figure 2: macro-F1 against the share of reports asked for a photo (test)."""
    curve = pd.read_csv(RESULTS / "policies_test.csv")
    main = pd.read_csv(RESULTS / "main_test.csv")
    never = main.loc[main.policy == "never", "macro_f1"].item()
    always = main.loc[main.policy == "always", "macro_f1"].item()

    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    tidy(ax)
    series = [("learned", "AskPhoto (learned policy)", ASKPHOTO, "-"),
              ("text uncertainty", "Ask when the text is unsure", UNSURE, (0, (5, 2))),
              ("random", "Ask at random (mean of 20 seeds)", RANDOM, (0, (1.2, 1.6)))]
    for policy, label, colour, style in series:
        rows = curve[curve.policy == policy]
        ax.plot(rows.budget * 100, rows.macro_f1, color=colour, linestyle=style, linewidth=2.0, label=label)

    for value, text in ((always, f"Every photo  {always:.3f}"), (never, f"Text only  {never:.3f}")):
        ax.axhline(value, color=MUTED, linewidth=0.7, zorder=1)
        ax.text(101, value, text, fontsize=7, color=MUTED, va="center", ha="left")
    ax.axvline(30, color=MUTED, linewidth=0.7, linestyle=(0, (2, 2)), zorder=1)
    at_30 = {}
    for policy, colour in (("learned", ASKPHOTO), ("text uncertainty", UNSURE), ("random", RANDOM)):
        at_30[policy] = curve[(curve.policy == policy) & (curve.budget.round(2) == 0.3)].macro_f1.item()
        ax.plot([30], [at_30[policy]], marker="o", markersize=5, color=colour, markeredgecolor="white",
                markeredgewidth=1.2, zorder=4)
    ax.text(31, 0.858, "30%, the share fixed in the protocol:\n"
            f"AskPhoto {at_30['learned']:.3f} · text unsure {at_30['text uncertainty']:.3f} · "
            f"random {at_30['random']:.3f}", fontsize=7, color=INK, va="top", linespacing=1.4)

    ax.set_xlim(0, 100)
    ax.set_ylim(0.70, 0.86)
    ax.set_xticks(range(0, 101, 10))
    ax.set_xticklabels([f"{x}%" for x in range(0, 101, 10)])
    ax.set_xlabel("Share of reports asked for a photo")
    ax.set_ylabel("Macro-F1 (970 test reports)")
    ax.legend(loc="lower right", fontsize=7.2, handlelength=3.2, bbox_to_anchor=(1.0, 0.09))
    fig.savefig(OUT / "fig2_curve.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def robustness_figure():
    """Figure 3: wrong and missing photos (test, policy at 30%, Always for comparison)."""
    rob = pd.read_csv(RESULTS / "robustness_test.csv")
    never = rob[(rob.condition == "clean") & (rob.policy == "never")].macro_f1.item()

    def value(condition, policy, guard):
        return rob[(rob.condition == condition) & (rob.policy == policy) & (rob.guard == guard)].macro_f1.item()

    shares = [0, 25, 50, 100]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.3, 2.75), gridspec_kw={"wspace": 0.32})
    lines = [("learned 30%", "checks", "AskPhoto, with the checks", ASKPHOTO, "-"),
             ("learned 30%", "none", "AskPhoto, no checks", ASKPHOTO, (0, (3, 1.6))),
             ("always", "checks", "Every photo, with the checks", "#555555", "-"),
             ("always", "none", "Every photo, no checks", "#555555", (0, (3, 1.6)))]
    for policy, guard, label, colour, style in lines:
        ys = [value("clean", policy, guard)] + [value(f"{s}% wrong", policy, guard) for s in shares[1:]]
        left.plot(shares, ys, color=colour, linestyle=style, linewidth=2.0, marker="o", markersize=3.2, label=label)
    for policy, colour in (("learned 30%", ASKPHOTO), ("always", "#555555")):
        ys = [value("clean", policy, "none")] + [value(f"{s}% missing", policy, "none") for s in shares[1:]]
        right.plot(shares, ys, color=colour, linestyle=(0, (3, 1.6)), linewidth=2.0, marker="o", markersize=3.2)

    for ax, title, ylim in ((left, "a) Requested photos that are wrong", (0.25, 0.86)),
                            (right, "b) Requested photos that never arrive (nothing to check)", (0.70, 0.84))):
        tidy(ax)
        ax.axhline(never, color=MUTED, linewidth=0.9, linestyle=(0, (1, 1.5)), zorder=1,
                   label=f"Text only (never ask), {never:.3f}")
        ax.set_title(title, fontsize=8, loc="left", color=INK)
        ax.set_xticks(shares)
        ax.set_xticklabels([f"{s}%" for s in shares])
        ax.set_ylim(*ylim)
        ax.set_xlabel("Share of the requested photos")
    left.set_ylabel("Macro-F1 (970 test reports)")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7, handlelength=3.0,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.6)
    fig.savefig(OUT / "fig3_robustness.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    system_figure()
    curve_figure()
    robustness_figure()
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
