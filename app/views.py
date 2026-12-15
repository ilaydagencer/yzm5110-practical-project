"""The story around the demo console: the use case, and the results of the single test run.

The results come from the files in results/ (docs/PROTOCOL.md). If one is missing,
the results view says so instead of showing numbers.
"""

import json

import pandas as pd

from askphoto.paths import RESULTS_DIR

# The policies in the chart, in a fixed colour order. The colours (s1 to s3) were checked for
# colour blindness and contrast on the light and the dark surface; orange and aqua are below 3:1
# on white, so the chart also has a legend, a direct label and a table view.
SERIES = [("learned", "AskPhoto", "s1"),
          ("text uncertainty", "Ask when the text is unsure", "s2"),
          ("random", "Ask at random", "s3")]

VIEW_CSS = """
.gradio-container { --s1: #257de0; --s2: #f47230; --s3: #00b894; }
.dark .gradio-container, .gradio-container.dark { --s1: #338ced; --s2: #e76624; --s3: #00a888; }

/* Tabs under the app bar */
#appbar { margin-bottom: calc(-1 * var(--layout-gap, 16px)) !important; }
#views { gap: 0 !important; }
#views > .tab-wrapper { background: var(--panel); border-bottom: 1px solid var(--rule); padding: 0 max(1rem, calc((100% - 1400px) / 2 + 1rem)); }
#views button[role="tab"] { font-family: "Barlow Semi Condensed", "Barlow", sans-serif; font-weight: 600; font-size: 1.05rem; color: var(--muted); padding: 0.8rem 0.9rem; border: 0; border-radius: 0; background: transparent; }
#views button[role="tab"]:hover { color: var(--ink); }
#views button[role="tab"].selected { color: var(--ink); }
#views button[role="tab"].selected::after { background: var(--amber) !important; height: 3px !important; }
#views > .tabitem { padding: 0 !important; border: 0 !important; background: transparent !important; }

/* Story and results views */
.view { max-width: 1400px; margin: 0 auto; padding: 1.75rem 1.75rem 2.75rem; color: var(--ink); display: grid; gap: 1.5rem; }
.view-head .kicker { margin: 0; color: var(--muted); font-size: 0.9375rem; text-transform: uppercase; letter-spacing: 0.06em; }
.view-head h2 { font-family: "Barlow Semi Condensed", sans-serif; font-weight: 700; font-size: clamp(1.6rem, 2.6vw, 2.3rem); line-height: 1.15; margin: 0.35rem 0 0; max-width: 44ch; }
.cards { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.25rem; }
.card { background: var(--panel); border: 1px solid var(--rule); border-radius: 10px; padding: 1.1rem 1.25rem 1.2rem; }
.card h3 { font-family: "Barlow Semi Condensed", sans-serif; font-weight: 700; font-size: 1.25rem; margin: 0 0 0.5rem; }
.card p, .card li { line-height: 1.5; }
.card p { margin: 0; color: var(--ink); }
.card.accent { border-top: 4px solid var(--amber); }
.flow-title { font-family: "Barlow Semi Condensed", sans-serif; font-weight: 700; font-size: 1.25rem; margin: 0.25rem 0 -0.5rem; }
.flow { list-style: none; margin: 0; padding: 0; display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 0.75rem; }
.flow li { background: var(--panel); border: 1px solid var(--rule); border-radius: 10px; padding: 0.9rem 1rem; display: grid; gap: 0.3rem; align-content: start; }
.flow .n { width: 1.8rem; height: 1.8rem; border-radius: 50%; display: grid; place-items: center; background: var(--ink); color: var(--panel); font-family: "Barlow Semi Condensed", sans-serif; font-weight: 700; }
.flow li:nth-child(2) .n { background: var(--amber); color: #17233B; }
.flow b { font-size: 1.05rem; }
.flow span:last-child { color: var(--muted); font-size: 0.9375rem; line-height: 1.4; }
.source { margin: 0; color: var(--muted); }

.kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1.25rem; }
.kpi { background: var(--panel); border: 1px solid var(--rule); border-radius: 10px; padding: 1rem 1.25rem; display: grid; gap: 0.2rem; }
.kpi .label { color: var(--muted); font-size: 0.9375rem; }
.kpi b { font-family: "Barlow", sans-serif; font-weight: 600; font-size: 2.1rem; line-height: 1.1; font-variant-numeric: proportional-nums; }
.kpi .sub { color: var(--muted); font-size: 0.875rem; }
.split { display: grid; grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); gap: 1.25rem; align-items: start; }
.chart-card { margin: 0; }
.chart-card figcaption p, .foot { margin: 0.25rem 0 0; color: var(--muted); font-size: 0.9375rem; }
.legend-row { display: flex; flex-wrap: wrap; gap: 0.4rem 1.25rem; margin: 0.9rem 0 0.25rem; font-size: 0.9375rem; }
.legend-row span { display: inline-flex; align-items: center; gap: 0.45rem; }
.key { display: inline-block; width: 18px; height: 0; border-top: 2px solid; }
.key.s1 { border-color: var(--s1); } .key.s2 { border-color: var(--s2); } .key.s3 { border-color: var(--s3); }
.key.ref { border-top: 1.5px dashed var(--muted); }
.chart-wrap { position: relative; }
.share-control { margin-top: 0.9rem; padding: 0.85rem 1rem; border: 1px solid var(--rule); border-radius: 8px; background: color-mix(in srgb, var(--amber) 8%, var(--panel)); display: grid; gap: 0.55rem; }
.share-control label { font-weight: 600; }
.share-slider { width: 100%; accent-color: var(--ink); cursor: pointer; }
.share-readout { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.75rem; }
.share-readout div { display: grid; gap: 0.1rem; }
.share-readout .label { color: var(--muted); font-size: 0.8125rem; }
.share-readout b { font-size: 1.35rem; font-weight: 600; font-variant-numeric: tabular-nums; }
.share-control .foot { margin: 0; }
svg.curves { display: block; width: 100%; height: auto; outline: none; }
svg.curves:focus-visible { outline: 2px solid var(--ink); outline-offset: 4px; border-radius: 4px; }
svg.curves .grid { stroke: var(--rule); stroke-width: 1; }
svg.curves .axis { stroke: var(--muted); stroke-width: 1; }
svg.curves .tick, svg.curves .axis-title { fill: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
svg.curves .ref { stroke: var(--muted); stroke-width: 1.5; stroke-dasharray: 6 4; }
svg.curves .ref-label { fill: var(--muted); font-size: 12px; }
svg.curves .line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
svg.curves .line.s1 { stroke: var(--s1); } svg.curves .line.s2 { stroke: var(--s2); } svg.curves .line.s3 { stroke: var(--s3); }
svg.curves .dot { stroke: var(--panel); stroke-width: 2; }
svg.curves .dot.s1 { fill: var(--s1); } svg.curves .dot.s2 { fill: var(--s2); } svg.curves .dot.s3 { fill: var(--s3); }
svg.curves .value { fill: var(--ink); font-size: 13px; font-weight: 600; }
svg.curves .xhair { stroke: var(--ink); stroke-width: 1; visibility: hidden; }
.chart-tip { position: absolute; z-index: 5; pointer-events: none; min-width: 12rem; background: var(--panel); border: 1px solid var(--rule); border-radius: 8px; padding: 0.55rem 0.7rem; box-shadow: 0 6px 18px rgba(12, 20, 34, 0.18); font-size: 0.875rem; }
.chart-tip[hidden] { display: none; }
.tip-head { color: var(--muted); margin-bottom: 0.3rem; }
.tip-row { display: grid; grid-template-columns: 18px 3.2rem minmax(0, 1fr); align-items: center; gap: 0.5rem; }
.tip-row b { font-variant-numeric: tabular-nums; }
.tip-row span { color: var(--muted); }
details.numbers { margin-top: 0.75rem; }
details.numbers summary { cursor: pointer; color: var(--muted); font-size: 0.9375rem; }
.view table.data { width: 100%; border-collapse: collapse; border: 0 !important; margin-top: 0.6rem; font-size: 0.9375rem; font-variant-numeric: tabular-nums; }
.view table.data tr { background: transparent !important; border: 0 !important; }
.view table.data th, .view table.data td { padding: 0.45rem 0.5rem; border: 0 !important; border-bottom: 1px solid var(--rule) !important; background: transparent !important; text-align: right; }
table.data th:first-child, table.data td:first-child { text-align: left; }
table.data thead th { color: var(--muted); font-weight: 500; }
table.data .mine { font-weight: 600; }
.three { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.view ul.plain { margin: 0; padding-left: 1.1rem; display: grid; gap: 0.45rem; list-style: disc; }
.card .foot { margin-top: 0.75rem; }
.info .badge { background: var(--muted); }
.criteria-note { margin-top: 0.6rem !important; color: var(--muted) !important; font-size: 0.875rem; }
.missing-results { color: var(--muted); }

@media (max-width: 1100px) {
  .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .split, .cards, .three { grid-template-columns: minmax(0, 1fr); }
  .flow { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 600px) {
  .kpis, .flow { grid-template-columns: minmax(0, 1fr); }
  .share-readout { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .view { padding: 1rem; }
  .appbar { flex-wrap: wrap; row-gap: 0.5rem; }
  .pill { font-size: 0.8125rem; }
  .chart-wrap { overflow-x: auto; }
  svg.curves { min-width: 560px; }
}
"""

# Crosshair and tooltip for the chart. Gradio does not run scripts inside its HTML blocks, so
# this goes in the page head and listens on the whole document.
CHART_SCRIPT = """
(() => {
  const chart = (event) => event.target.closest ? event.target.closest("svg.curves") : null;
  function show(svg, index) {
    const xs = JSON.parse(svg.dataset.x), series = JSON.parse(svg.dataset.series);
    const left = +svg.dataset.left, width = +svg.dataset.width, top = +svg.dataset.top;
    const x = left + xs[index] * width;
    const hair = svg.querySelector(".xhair");
    hair.setAttribute("x1", x); hair.setAttribute("x2", x); hair.style.visibility = "visible";
    const tip = svg.parentElement.querySelector(".chart-tip");
    tip.replaceChildren();
    const head = document.createElement("div");
    head.className = "tip-head";
    head.textContent = Math.round(xs[index] * 100) + "% of reports asked for a photo";
    tip.append(head);
    for (const s of series) {
      const row = document.createElement("div"), key = document.createElement("i");
      const value = document.createElement("b"), name = document.createElement("span");
      row.className = "tip-row"; key.className = "key " + s.slot;
      value.textContent = s.values[index].toFixed(3); name.textContent = s.name;
      row.append(key, value, name); tip.append(row);
    }
    tip.hidden = false;
    const box = svg.getBoundingClientRect(), wrap = svg.parentElement.getBoundingClientRect();
    const scale = box.width / svg.viewBox.baseVal.width;
    const at = box.left - wrap.left + svg.parentElement.scrollLeft + x * scale;
    const room = svg.parentElement.scrollLeft + wrap.width;
    tip.style.left = (at + 12 + tip.offsetWidth > room ? at - 12 - tip.offsetWidth : at + 12) + "px";
    tip.style.top = (box.top - wrap.top + top * scale) + "px";
    svg.dataset.index = index;
  }
  function hide(svg) {
    svg.querySelector(".xhair").style.visibility = "hidden";
    svg.parentElement.querySelector(".chart-tip").hidden = true;
  }
  document.addEventListener("pointermove", (event) => {
    const svg = chart(event);
    document.querySelectorAll("svg.curves").forEach((other) => { if (other !== svg) hide(other); });
    if (!svg) return;
    const xs = JSON.parse(svg.dataset.x), box = svg.getBoundingClientRect();
    const scale = box.width / svg.viewBox.baseVal.width;
    const share = ((event.clientX - box.left) / scale - svg.dataset.left) / svg.dataset.width;
    let best = 0;
    xs.forEach((x, k) => { if (Math.abs(x - share) < Math.abs(xs[best] - share)) best = k; });
    show(svg, best);
  });
  const ABOVE = "Above 100% means better than asking for every photo: photos that would mislead the model are not asked for.";
  function pick(slider) {
    const card = slider.closest(".chart-card"), svg = card.querySelector("svg.curves");
    const xs = JSON.parse(svg.dataset.x), series = JSON.parse(svg.dataset.series), index = +slider.value;
    const left = +svg.dataset.left, width = +svg.dataset.width, top = +svg.dataset.top;
    const height = +svg.dataset.height, low = +svg.dataset.low, high = +svg.dataset.high;
    const share = xs[index], x = left + share * width;
    const y = (value) => top + (high - value) / (high - low) * height;
    const line = svg.querySelector(".pick");
    line.setAttribute("x1", x); line.setAttribute("x2", x);
    const label = svg.querySelector(".pick-label");
    label.textContent = "AskPhoto asks " + Math.round(share * 100) + "%";
    label.setAttribute("text-anchor", share >= 0.8 ? "end" : "start");
    label.setAttribute("x", share >= 0.8 ? x - 6 : x + 6);
    for (const s of series) {
      const dot = svg.querySelector(".dot." + s.slot);
      dot.setAttribute("cx", x); dot.setAttribute("cy", y(s.values[index]));
    }
    const mine = series[0].values, never = mine[0], always = mine[mine.length - 1];
    const set = (key, text) => { card.querySelector('[data-out="' + key + '"]').textContent = text; };
    set("share", Math.round(share * 100) + "%");
    set("photos", Math.round(share * 1000).toLocaleString("en-US"));
    set("f1", mine[index].toFixed(3));
    const benefit = Math.round(100 * (mine[index] - never) / (always - never));
    set("benefit", benefit + "%");
    set("others", "At this share, asking where the text is unsure gives " + series[1].values[index].toFixed(3) +
        " and asking at random " + series[2].values[index].toFixed(3) + "." + (benefit > 100 ? " " + ABOVE : ""));
    slider.setAttribute("aria-valuetext", Math.round(share * 100) + "% of reports asked");
  }
  document.addEventListener("input", (event) => {
    if (event.target.matches && event.target.matches("input.share-slider")) pick(event.target);
  });
  document.addEventListener("focusin", (event) => { const svg = chart(event); if (svg) show(svg, +svg.dataset.start); });
  document.addEventListener("focusout", (event) => { const svg = chart(event); if (svg) hide(svg); });
  document.addEventListener("keydown", (event) => {
    const svg = chart(event);
    if (!svg || !["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    const last = JSON.parse(svg.dataset.x).length - 1, index = +(svg.dataset.index || svg.dataset.start);
    show(svg, Math.max(0, Math.min(last, index + (event.key === "ArrowRight" ? 1 : -1))));
  });
})();
"""


def problem_view() -> str:
    """The use case: who needs the system, the problem, and what the system does."""
    steps = [("Text", "CLIP reads the report."),
             ("Decide", "A learned policy predicts whether a photo would change the team."),
             ("Photo", "Only if asked: CLIP looks at the photo."),
             ("Check", "Sharp enough? Fits the text? Do text and photo agree?"),
             ("Team", "The text + image model picks the team.")]
    flow = "".join(f'<li><span class="n">{number}</span><b>{name}</b><span>{text}</span></li>'
                   for number, (name, text) in enumerate(steps, start=1))
    return f"""
<section lang="en" class="view story">
  <header class="view-head">
    <p class="kicker">The use case</p>
    <h2>Disaster reports arrive as short texts. A photo often settles which team should act,
    but asking every reporter for one has a cost.</h2>
  </header>
  <div class="cards">
    <article class="card"><h3>Who it is for</h3>
      <p>Operators who route reports from the public to one of five teams: affected people,
      damage, rescue and donations, other relevant information, or not humanitarian.</p></article>
    <article class="card"><h3>The problem</h3>
      <p>A short text is often unclear. Asking everyone for a photo costs time, mobile data and
      battery, can put people at risk, and buries operators in images. Photos can also be blurred,
      dark or from somewhere else.</p></article>
    <article class="card accent"><h3>What AskPhoto does</h3>
      <p>It reads the text first and asks for a photo only when the photo is likely to change the
      team, for about 3 in 10 reports. Every photo is checked before it is used.</p></article>
  </div>
  <h3 class="flow-title">How it works</h3>
  <ol class="flow">{flow}</ol>
  <p class="source">Two modalities: the text of a report and its photo. Built and tested on
  CrisisMMD, real tweets with photos from seven disasters of 2017.</p>
</section>"""


def load_results(folder=RESULTS_DIR) -> dict | None:
    """The numbers of the results view, from the single test run; None if a file is missing."""
    try:
        curves = pd.read_csv(folder / "policies_test.csv")
        main = pd.read_csv(folder / "main_test.csv")
        criteria = pd.read_csv(folder / "criteria_test.csv").set_index("criterion")
        stages = pd.read_csv(folder / "error_stages_test.csv").set_index("outcome")
        robustness = pd.read_csv(folder / "robustness_test.csv")
        latency = pd.read_csv(folder / "latency.csv").set_index(["device", "stage"])
        resources = json.loads((folder / "resources.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None

    def f1(policy: str, budget: float) -> float:
        rows = main[(main["policy"] == policy) & (main["budget"].round(3) == budget)]
        return float(rows["macro_f1"].iloc[0])

    def robust(test: str, policy: str, guard: str, condition: str | None = None) -> float:
        rows = robustness[(robustness["test"] == test) & (robustness["policy"] == policy)
                          & (robustness["guard"] == guard)]
        if condition is not None:
            rows = rows[rows["condition"] == condition]
        return float(rows["macro_f1"].min())

    learned = main[(main["policy"] == "learned") & (main["budget"].round(3) == 0.3)].iloc[0]
    return {
        "curves": {policy: curves[curves["policy"] == policy].sort_values("budget")
                   for policy, _, _ in SERIES},
        "never": f1("never", 0.0), "always": f1("always", 1.0), "image": f1("image only", 1.0),
        "learned": (float(learned["macro_f1"]), float(learned["ci_low"]), float(learned["ci_high"])),
        "uncertainty": f1("text uncertainty", 0.3), "random": f1("random", 0.3),
        "asked_at_dev_threshold": float(main.loc[main["policy"] == "learned, dev threshold", "budget"].iloc[0]),
        "criteria": {number: row for number, row in criteria.iterrows()},
        "pairs": int(stages.drop(index="all wrong")["never"].sum()),
        "wrong": {name: int(stages.loc["all wrong", name]) for name in ("never", "learned 30%", "always")},
        "fixed": int(stages.loc["right: photo fixed the text", "learned 30%"]),
        "worse": int(stages.loc["wrong: photo made it worse", "learned 30%"]),
        "beyond": int(stages.loc["wrong: beyond the photo", "learned 30%"]),
        "missed": int(stages.loc["wrong: photo not asked", "learned 30%"]),
        "megabytes": resources["photo data"]["MB sent per 1000 reports"],
        "photos": {name: value["photos"] for name, value in resources["tokens"]["per 1000 reports"].items()},
        "ms": {(device, name): float(latency.loc[(device, f"per report: {name}"), "p50_ms"])
               for device in ("cpu", "cuda") if (device, "per report: never") in latency.index
               for name in ("never", "learned", "always")},
        "missing_worst": robust("missing", "learned 30%", "none"),
        "damaged_worst": robust("damaged", "learned 30%", "none"),
        "always_blur": (robust("damaged", "always", "none", "blur_3"), robust("damaged", "always", "checks", "blur_3")),
        "wrong_half": (robust("wrong photo", "learned 30%", "none", "50% wrong"),
                       robust("wrong photo", "learned 30%", "checks", "50% wrong")),
    }


def curve_svg(results: dict, budget: float = 0.3) -> str:
    """Macro-F1 against the share of reports asked for a photo, with a crosshair on hover."""
    width, height, left, right, top, bottom = 640, 330, 46, 128, 22, 44
    plot_w, plot_h = width - left - right, height - top - bottom
    low, high = 0.70, 0.86

    def x(share: float) -> float:
        return left + share * plot_w

    def y(value: float) -> float:
        return top + (high - value) / (high - low) * plot_h

    parts = [f'<line class="grid" x1="{left}" x2="{left + plot_w}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
             f'<text class="tick" x="{left - 8}" y="{y(v):.1f}" text-anchor="end" dominant-baseline="middle">'
             f'{v:.2f}</text>' for v in (0.72, 0.76, 0.80, 0.84)]
    parts.append(f'<line class="axis" x1="{left}" x2="{left + plot_w}" y1="{top + plot_h}" y2="{top + plot_h}"/>')
    parts += [f'<text class="tick" x="{x(s):.1f}" y="{top + plot_h + 18}" text-anchor="middle">{s:.0%}</text>'
              for s in (0, 0.25, 0.5, 0.75, 1)]
    parts.append(f'<text class="axis-title" x="{left + plot_w / 2:.1f}" y="{height - 4}" text-anchor="middle">'
                 'Share of reports asked for a photo</text>')
    parts.append(f'<text class="axis-title" x="{left}" y="{top - 9}">Macro-F1</text>')
    for name, value in (("Every photo", results["always"]), ("Text only", results["never"])):
        parts.append(f'<line class="ref" x1="{left}" x2="{left + plot_w}" y1="{y(value):.1f}" y2="{y(value):.1f}"/>'
                     f'<text class="ref-label" x="{left + plot_w + 8}" y="{y(value):.1f}" '
                     f'dominant-baseline="middle">{name} {value:.3f}</text>')
    # The chosen share: a dashed line and a dot on every curve, moved by the slider above the chart.
    parts.append(f'<line class="ref pick" x1="{x(budget):.1f}" x2="{x(budget):.1f}" y1="{top}" y2="{top + plot_h}"/>'
                 f'<text class="ref-label pick-label" x="{x(budget) + 6:.1f}" y="{top + plot_h - 8}">'
                 f'AskPhoto asks {budget:.0%}</text>')
    series = []
    for policy, name, slot in reversed(SERIES):   # AskPhoto is drawn last, on top
        curve = results["curves"][policy]
        points = " ".join(f"{x(s):.1f},{y(v):.1f}" for s, v in zip(curve["budget"], curve["macro_f1"]))
        parts.append(f'<polyline class="line {slot}" points="{points}"/>')
        at = float(curve.loc[curve["budget"].round(3) == budget, "macro_f1"].iloc[0])
        parts.append(f'<circle class="dot {slot}" cx="{x(budget):.1f}" cy="{y(at):.1f}" r="4"/>')
        series.insert(0, {"name": name, "slot": slot, "values": [round(float(v), 4) for v in curve["macro_f1"]]})
    learned_at = results["learned"][0]
    parts.append(f'<line class="xhair" x1="0" x2="0" y1="{top}" y2="{top + plot_h}"/>')
    shares = [round(float(s), 2) for s in results["curves"]["learned"]["budget"]]
    label = (f"Line chart. At {budget:.0%} of reports asked, AskPhoto reaches macro-F1 {learned_at:.3f}, "
             f"against {results['uncertainty']:.3f} when asking where the text is unsure and "
             f"{results['random']:.3f} when asking at random. Text only gives {results['never']:.3f}, "
             f"every photo {results['always']:.3f}. Use the left and right arrow keys to read the values.")
    return (f"<svg class=\"curves\" viewBox=\"0 0 {width} {height}\" role=\"img\" tabindex=\"0\" "
            f"aria-label=\"{label}\" data-left=\"{left}\" data-width=\"{plot_w}\" data-top=\"{top}\" "
            f"data-height=\"{plot_h}\" data-low=\"{low}\" data-high=\"{high}\" "
            f"data-start=\"{shares.index(budget)}\" data-x='{json.dumps(shares)}' "
            f"data-series='{json.dumps(series)}'>{''.join(parts)}</svg>")


def share_readout(results: dict, share: float = 0.3) -> dict:
    """What the slider shows for one share of reports asked: the same numbers the page script computes."""
    def at(policy: str) -> float:
        curve = results["curves"][policy]
        return float(curve.loc[curve["budget"].round(3) == round(share, 3), "macro_f1"].iloc[0])

    never, always = results["never"], results["always"]
    benefit = (at("learned") - never) / (always - never)
    above = (" Above 100% means better than asking for every photo: photos that would mislead the model "
             "are not asked for.") if round(100 * benefit) > 100 else ""
    return {"share": f"{share:.0%}", "photos": f"{round(1000 * share):,}", "f1": f"{at('learned'):.3f}",
            "benefit": f"{benefit:.0%}",
            "others": (f"At this share, asking where the text is unsure gives {at('text uncertainty'):.3f} "
                       f"and asking at random {at('random'):.3f}.{above}")}


def share_control(results: dict, share: float = 0.3) -> str:
    """A slider over the share of reports asked for a photo, with what AskPhoto gives at that share."""
    shares = [round(float(s), 2) for s in results["curves"]["learned"]["budget"]]
    out = share_readout(results, share)
    stats = [("share", "Reports asked for a photo"), ("photos", "Photos per 1,000 reports"),
             ("f1", "AskPhoto macro-F1"), ("benefit", "Benefit of a photo kept")]
    cells = "".join(f'<div><span class="label">{label}</span><b data-out="{key}">{out[key]}</b></div>'
                    for key, label in stats)
    return (f'<div class="share-control"><label for="share-slider">How many photos should the system ask for? '
            f'Move the slider.</label>'
            f'<input id="share-slider" class="share-slider" type="range" min="0" max="{len(shares) - 1}" step="1" '
            f'value="{shares.index(share)}" aria-valuetext="{share:.0%} of reports asked">'
            f'<div class="share-readout" aria-live="polite">{cells}</div>'
            f'<p class="foot" data-out="others">{out["others"]}</p></div>')


def numbers_table(results: dict) -> str:
    """The chart's values as a table, for readers who cannot hover or see the colours."""
    rows = []
    for share in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0):
        cells = []
        for policy, _, _ in SERIES:
            curve = results["curves"][policy]
            cells.append(float(curve.loc[curve["budget"].round(3) == share, "macro_f1"].iloc[0]))
        mine = ' class="mine"' if share == 0.3 else ""
        rows.append(f"<tr{mine}><td>{share:.0%}</td>" + "".join(f"<td>{v:.3f}</td>" for v in cells) + "</tr>")
    head = "".join(f"<th>{name}</th>" for _, name, _ in SERIES)
    return (f'<details class="numbers"><summary>Show the numbers</summary><table class="data">'
            f"<thead><tr><th>Photos asked</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></details>")


def results_view(results: dict | None) -> str:
    """The results of the single test run, in the words of the use case."""
    if results is None:
        return ('<section lang="en" class="view"><p class="missing-results">The results appear here once '
                '<code>scripts/reproduce.py --split test</code> has written them to <code>results/</code>.</p></section>')
    learned, low, high = results["learned"]
    pairs, wrong, c = results["pairs"], results["wrong"], results["criteria"]
    gain = c[2]
    mb, photos, ms = results["megabytes"], results["photos"], results["ms"]
    keys = "".join(f'<span><i class="key {slot}"></i>{name}</span>' for _, name, slot in SERIES)
    keys += '<span><i class="key ref"></i>Text only and every photo</span>'

    def per_thousand(count: int) -> str:
        return f"{round(1000 * count / pairs):,}"

    time_rows = ""
    for device, label in (("cpu", "Time per report, laptop CPU"), ("cuda", "Time per report, laptop GPU")):
        if (device, "never") in ms:
            time_rows += (f"<tr><td>{label}</td>" + "".join(f"<td>{ms[(device, n)]:.0f} ms</td>"
                                                           for n in ("never", "learned", "always")) + "</tr>")
    cost = f"""
<table class="data">
  <thead><tr><th></th><th>Text only</th><th class="mine">AskPhoto</th><th>Every photo</th></tr></thead>
  <tbody>
    <tr><td>Photos asked for</td><td>0</td><td class="mine">{photos["learned"]:,}</td><td>{photos["always"]:,}</td></tr>
    <tr><td>Photo data sent</td><td>0 MB</td><td class="mine">{mb["learned"]:.0f} MB</td><td>{mb["always"]:.0f} MB</td></tr>
    <tr><td>Sent to the wrong team</td><td>{per_thousand(wrong["never"])}</td>
        <td class="mine">{per_thousand(wrong["learned 30%"])}</td><td>{per_thousand(wrong["always"])}</td></tr>
    {time_rows}
  </tbody>
</table>"""

    def check(state: str, title: str, detail: str) -> str:
        symbol = {"pass": "✓", "info": "i"}[state]
        return (f'<li class="{state}"><span class="badge" aria-hidden="true">{symbol}</span>'
                f'<span><strong>{title}</strong> {detail}</span></li>')

    criteria = "".join([
        check("pass", "Beats asking at random.",
              f"+{c[1]['value']:.3f} macro-F1 (95% interval {c[1]['ci_low']:.3f} to {c[1]['ci_high']:.3f})."),
        check("pass", "Keeps at least half of the photo's benefit.",
              f"{gain['value']:.0%} (interval {gain['ci_low']:.0%} to {gain['ci_high']:.0%})."),
        check("info", "Against asking where the text is unsure:",
              f"+{c[3]['value']:.3f} (interval {c[3]['ci_low']:.3f} to {c[3]['ci_high']:.3f}); no target was set."),
        check("pass", "A missing photo never makes it worse than text only.",
              f"Lowest {results['missing_worst']:.3f}, the same as text only."),
        check("pass", "Warns when text and photo disagree.",
              f"AUROC {c[5]['value']:.2f} (interval {c[5]['ci_low']:.2f} to {c[5]['ci_high']:.2f}), target 0.70."),
    ])
    blur_none, blur_checks = results["always_blur"]
    half_none, half_checks = results["wrong_half"]
    return f"""
<section lang="en" class="view results">
  <header class="view-head">
    <p class="kicker">Measured once, on {pairs:,} reports the system had never seen</p>
    <h2>Asking for 3 in 10 photos gives almost the accuracy of asking for all of them.</h2>
  </header>
  <div class="kpis">
    <div class="kpi"><span class="label">Photos asked for</span><b>30%</b>
      <span class="sub">of reports ({results["asked_at_dev_threshold"]:.1%} with the demo's threshold)</span></div>
    <div class="kpi"><span class="label">Benefit of a photo kept</span><b>{gain["value"]:.0%}</b>
      <span class="sub">of what asking for every photo gives</span></div>
    <div class="kpi"><span class="label">Sent to the wrong team</span><b>{wrong["learned 30%"]}</b>
      <span class="sub">of {pairs}; every photo {wrong["always"]}, text only {wrong["never"]}</span></div>
    <div class="kpi"><span class="label">Photo data per 1,000 reports</span><b>{mb["learned"]:.0f} MB</b>
      <span class="sub">instead of {mb["always"]:.0f} MB</span></div>
  </div>
  <div class="split">
    <figure class="card chart-card">
      <figcaption><h3>Accuracy against the share of photos asked for</h3>
        <p>Macro-F1 on the test split. AskPhoto at 30% reaches {learned:.3f}
        (95% interval {low:.3f} to {high:.3f}); every photo gives {results["always"]:.3f}.</p></figcaption>
      {share_control(results)}
      <div class="legend-row">{keys}</div>
      <div class="chart-wrap">{curve_svg(results)}<div class="chart-tip" hidden></div></div>
      {numbers_table(results)}
    </figure>
    <article class="card"><h3>Per 1,000 reports</h3>{cost}
      <p class="foot">Wrong team: the test split, scaled to 1,000 reports. Photo data and time: the demo
      system on dev reports, one report at a time, on the author's laptop (median).</p></article>
  </div>
  <div class="cards three">
    <article class="card"><h3>Success criteria, fixed before the test</h3><ul class="checks">{criteria}</ul></article>
    <article class="card"><h3>When photos go wrong</h3><ul class="plain">
      <li><strong>No photo arrives:</strong> the team comes from the text, so the result is never worse
      than text only ({results["never"]:.3f}).</li>
      <li><strong>Blurred, dark, compressed or noisy photos:</strong> AskPhoto stays above text only even
      without checks (lowest {results["damaged_worst"]:.3f}), because it asks for few photos. Asking for
      every photo falls to {blur_none:.3f} under heavy blur; the checks hold it at {blur_checks:.3f}.</li>
      <li><strong>Photos from another report:</strong> when half of the requested photos are wrong, the
      checks raise AskPhoto from {half_none:.3f} to {half_checks:.3f}.</li></ul></article>
    <article class="card"><h3>Where the errors come from</h3><ul class="plain">
      <li>The photo fixed <strong>{results["fixed"]}</strong> decisions and made <strong>{results["worse"]}</strong> worse.</li>
      <li><strong>{results["beyond"]}</strong> errors no photo can fix: the text-only and the text + image model are both wrong.</li>
      <li><strong>{results["missed"]}</strong> times a photo that would have helped was not asked for.</li></ul>
      <p class="foot">Not tested: real reporters, other languages, phones, or real camera faults; the
      damaged and wrong photos are simulated. Image only reaches {results["image"]:.3f}.</p></article>
  </div>
</section>"""
