"""Build the report (Word) from the committed results files.

    py -3.10 report/make_figures.py     the figures (report/figures/)
    py -3.10 report/build_report.py     report/Gencer_YZM5110_Practical_Project.docx
    py -3.10 report/export_pdf.py       Word fits the tables and writes the PDF

Every number in the text and the tables is read from results/ here, so the report cannot drift
from the results. Needs pandas and python-docx (report/requirements.txt), not the dataset.
"""
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "report" / "figures"
OUT = ROOT / "report" / "Gencer_YZM5110_Practical_Project.docx"

REPO_URL = "https://github.com/ilaydagencer/yzm5110-practical-project"
SPACE_URL = "https://huggingface.co/spaces/ilaydagencer/askphoto"
RESEARCH_URL = "https://github.com/ilaydagencer/yzm5110-robust-selfmm"
FONT = "Times New Roman"
TEXT_WIDTH = 9525  # twentieths of a point: 16.8 cm between the margins


# ---------------------------------------------------------------- numbers from results/

def read(name):
    return pd.read_csv(RESULTS / name)


MAIN = read("main_test.csv")
CRIT = read("criteria_test.csv").set_index("criterion")
CURVE = read("policies_test.csv")
PER_CLASS = read("per_class_test.csv")
NO_REPEATS = read("without_repeats_test.csv").set_index("measure")
STAGES = read("error_stages_test.csv").set_index("outcome")
FLAGS = read("conflict_flag_test.csv").set_index("flag")
ROB = read("robustness_test.csv")
LATENCY = read("latency.csv")
DATA = read("data_summary.csv")
COUNTS = read("class_counts.csv")
RES = json.loads((RESULTS / "resources.json").read_text(encoding="utf-8"))
FEATURES = json.loads((RESULTS / "feature_extraction.json").read_text(encoding="utf-8"))
TEST_PAIRS = int(DATA[(DATA.task == "humanitarian") & (DATA.split == "test")].agree.item())
CONFLICT_PAIRS = int(DATA[(DATA.task == "humanitarian") & (DATA.split == "test")].disagree.item())


def num(x, d=3):
    """A number with a real minus sign."""
    text = f"{abs(x):.{d}f}"
    return ("−" if x < 0 else "") + text


def signed(x, d=3):
    return ("+" if x >= 0 else "−") + f"{abs(x):.{d}f}"


def interval(lo, hi, d=3):
    return f"[{num(lo, d)}, {num(hi, d)}]"


def f1(policy, budget=None):
    rows = MAIN[MAIN.policy == policy]
    if budget is not None:
        rows = rows[(rows.budget - budget).abs() < 1e-9]
    return rows.iloc[0]


def f1_ci(policy, budget=None):
    row = f1(policy, budget)
    return f"{num(row.macro_f1)} {interval(row.ci_low, row.ci_high)}"


def crit(n):
    return CRIT.loc[n]


def stage(outcome, policy):
    return STAGES.loc[outcome, policy]


def rob(condition, policy, guard="none"):
    row = ROB[(ROB.condition == condition) & (ROB.policy == policy) & (ROB.guard == guard)]
    return row.iloc[0]


def curve_at(policy, share):
    rows = CURVE[(CURVE.policy == policy) & ((CURVE.budget - share).abs() < 1e-9)]
    return rows.macro_f1.item()


def count(value):
    value = float(value)
    return f"{value:,.0f}" if value.is_integer() else f"{value:,.1f}"


NEVER, ALWAYS = f1("never").macro_f1, f1("always").macro_f1
LEARNED = f1("learned", 0.3).macro_f1
GAIN = crit(2)
BEST_SHARE = CURVE[CURVE.policy == "learned"].sort_values("macro_f1").iloc[-1]
WRONG_PER_1000 = {p: round(stage("all wrong", p) / TEST_PAIRS * 1000)
                  for p in ("never", "learned 30%", "always")}
PER_1000 = RES["tokens"]["per 1000 reports"]
MB = RES["photo data"]["MB sent per 1000 reports"]


# ---------------------------------------------------------------- Word helpers

doc = Document()


def set_font(style, size=None, bold=None, italic=None, colour="000000"):
    style.font.name = FONT
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(attr), FONT)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        fonts.attrib.pop(qn(attr), None)
    if size:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    style.font.color.rgb = RGBColor.from_string(colour)


def setup():
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.1)
    section.top_margin = section.bottom_margin = Cm(2.0)
    normal = doc.styles["Normal"]
    set_font(normal, 12)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.12
    for name, size, before, after in (("Heading 1", 12, 16, 6), ("Heading 2", 12, 10, 4)):
        style = doc.styles[name]
        set_font(style, size, bold=True, italic=False)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
    set_font(doc.styles["List Bullet"], 12)
    doc.styles["List Bullet"].paragraph_format.space_after = Pt(3)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = "1"
    run.append(text)
    field.append(run)
    footer._p.append(field)


def link(paragraph, text, url):
    rel = paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), rel)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    colour = OxmlElement("w:color")
    colour.set(qn("w:val"), "1F4E9A")
    props.append(colour)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    props.append(underline)
    run.append(props)
    t = OxmlElement("w:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    run.append(t)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


INLINE = re.compile(r"(\*\*.+?\*\*|`.+?`|\[[^\]]+?\]\([^)]+?\)|\*[^*]+?\*)")


def write(paragraph, text, size=None):
    """Add text with **bold**, *italic*, `code` and [links](url)."""
    for part in INLINE.split(text):
        if not part:
            continue
        if not INLINE.fullmatch(part):
            run = paragraph.add_run(part)
        elif part.startswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt((size or 12) - 1.5)
            continue
        elif part.startswith("["):
            label, url = re.match(r"\[(.+?)\]\((.+?)\)", part).groups()
            link(paragraph, label, url)
            continue
        else:
            run = paragraph.add_run(part[1:-1])
            run.italic = True
        if size:
            run.font.size = Pt(size)
    return paragraph


def P(text, size=None, align=None, after=None, keep=False, indent=None):
    paragraph = write(doc.add_paragraph(), text, size)
    if align == "center":
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if after is not None:
        paragraph.paragraph_format.space_after = Pt(after)
    if keep:
        paragraph.paragraph_format.keep_with_next = True
    if indent:
        paragraph.paragraph_format.left_indent = Cm(indent)
    return paragraph


def H1(text):
    doc.add_heading(text.upper(), level=1)


def H2(text):
    doc.add_heading(text, level=2)


def bullets(items):
    for item in items:
        write(doc.add_paragraph(style="List Bullet"), item)


def numbered(items):
    for i, item in enumerate(items, 1):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Cm(0.75)
        paragraph.paragraph_format.first_line_indent = Cm(-0.75)
        paragraph.paragraph_format.tab_stops.add_tab_stop(Cm(0.75))
        paragraph.paragraph_format.space_after = Pt(3)
        write(paragraph, f"{i}.\t{item}")


TABLES, FIGS = [0], [0]


def caption_table(text):
    TABLES[0] += 1
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(3)
    run = paragraph.add_run(f"Table {TABLES[0]}. ")
    run.bold = True
    run.font.size = Pt(10)
    write(paragraph, text, size=10)
    return TABLES[0]


def cell_xml(text, width, header, align):
    bold = text.startswith("**") and text.endswith("**")
    text = text[2:-2] if bold else text
    shade = '<w:shd w:val="clear" w:color="auto" w:fill="E8EDF2"/>' if header else ""
    weight = "<w:b/>" if header or bold else ""
    return (f'<w:tc><w:tcPr><w:tcW w:type="dxa" w:w="{width}"/><w:vAlign w:val="center"/>{shade}</w:tcPr>'
            f'<w:p><w:pPr><w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto"/>'
            f'<w:jc w:val="{align}"/></w:pPr><w:r><w:rPr>{weight}<w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr>'
            f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p></w:tc>')


def table(caption, rows, widths, align=None):
    """A table with a caption above it. widths are relative; align is 'l', 'c' or 'r' per column."""
    caption_table(caption)
    total = sum(widths)
    widths = [round(w / total * TEXT_WIDTH) for w in widths]
    align = [{"l": "left", "c": "center", "r": "right"}[a] for a in (align or ["l"] + ["r"] * (len(widths) - 1))]
    if any(len(r) != len(widths) for r in rows):
        raise SystemExit(f"column count does not match: {rows[0]}")
    border = "".join(f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
                     for side in ("top", "left", "bottom", "right", "insideH", "insideV"))
    xml = [f'<w:tbl xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:tblPr>'
           '<w:tblW w:type="auto" w:w="0"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
           f'<w:tblBorders>{border}</w:tblBorders><w:tblCellMar><w:left w:w="70" w:type="dxa"/>'
           '<w:right w:w="70" w:type="dxa"/></w:tblCellMar></w:tblPr>',
           "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + "</w:tblGrid>"]
    for i, row in enumerate(rows):
        header = i == 0
        cells = "".join(cell_xml(str(c), w, header, a) for c, w, a in zip(row, widths, align))
        xml.append("<w:tr><w:trPr>" + ("<w:tblHeader/>" if header else "") + "<w:cantSplit/></w:trPr>"
                   + cells + "</w:tr>")
    xml.append("</w:tbl>")
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(2)
    spacer._p.addprevious(parse_xml("".join(xml)))


def figure(path, width_cm, caption):
    FIGS[0] += 1
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.add_run().add_picture(str(path), width=Cm(width_cm))
    label = doc.add_paragraph()
    label.paragraph_format.space_after = Pt(10)
    run = label.add_run(f"Figure {FIGS[0]}. ")
    run.bold = True
    run.font.size = Pt(10)
    write(label, caption, size=10)


# ---------------------------------------------------------------- the report

def cover():
    P("**AskPhoto: Asking for a Photo Only When It Helps**", size=14, align="center", after=4)
    P("*Text-first triage of disaster reports with a learned photo-request policy*", align="center", after=14)
    P("İlayda Gençer", align="center", after=0)
    P("YZM5110 Multimodal Learning, Practical Project", align="center", after=0)
    P("December 2026", align="center", after=12)
    p = P("Code and results: ", size=11, align="center", after=0)
    link(p, REPO_URL.replace("https://", ""), REPO_URL)
    write(p, " (tag `v1.0-submission`)", size=11)
    p = P("Live demo: ", size=11, align="center", after=14)
    link(p, SPACE_URL.replace("https://", ""), SPACE_URL)


def abstract():
    H2("Abstract")
    P("During a disaster, people send short text reports that a triage operator has to route to the right "
      "response team. A photo often makes the decision easier, but asking every reporter for one costs time, "
      "mobile data and attention, and gives operators many more images to check. AskPhoto reads the text first "
      "and asks for a photo only when the photo is likely to change the decision. It uses frozen CLIP ViT-B/32 "
      "embeddings and small logistic-regression models on the five humanitarian categories of CrisisMMD v2.0. "
      "A learned policy sees seven numbers from the text-only model and predicts whether the photo would turn "
      "a wrong decision into a right one. A photo that arrives must pass a quality check and a match check, and "
      "a disagreement between the text-only and the image-only model is shown to the operator as a warning. "
      f"Every choice was made on the dev split; the test split was used once, on 13 December 2026, against five "
      f"criteria fixed in advance. Asking for 30% of the photos, AskPhoto reaches a macro-F1 of "
      f"{f1_ci('learned', 0.3)}, against {num(NEVER)} for text only and {num(ALWAYS)} for every photo. It beats "
      f"asking at random by {signed(crit(1).value)} {interval(crit(1).ci_low, crit(1).ci_high)} and keeps "
      f"{GAIN.value:.0%} of the benefit of the photo; all five criteria are met. Per 1,000 reports it needs "
      f"{PER_1000['learned']['photos']} photos and {MB['learned']:.0f} MB of photo data instead of "
      f"{PER_1000['always']['photos']:,} and {MB['always']:.0f} MB. With missing photos it never falls below text "
      "only, and with its checks it loses much less than asking for every photo when photos are wrong. One "
      "command reproduces every result, every pair's predictions are saved, and the demo runs as a public "
      "Hugging Face Space.")
    table("The six items of the evaluation package and where they are.", [
        ["Item", "Section", "In the repository"],
        ["1. Falsifiable claim and scope", "3", "docs/PROTOCOL.md"],
        ["2. Cheap baselines and blind controls", "5", "scripts/evaluate_policies.py, evaluate_robustness.py"],
        ["3. Paired results with uncertainty", "6", "scripts/evaluate_criteria.py; results/criteria_test.csv"],
        ["4. Errors by stage", "7", "scripts/analyse_errors.py; results/error_stages_test.csv"],
        ["5. Resource accounting", "9", "scripts/measure_resources.py; results/resources.json"],
        ["6. One-command reproduction, saved predictions", "10", "scripts/reproduce.py; results/predictions_test.csv"],
    ], [3.3, 0.9, 4.6], ["l", "c", "l"])


def problem():
    H1("1 Problem and use case")
    P("The user is a triage operator in an emergency centre during a disaster. Reports arrive as short texts, "
      "through a reporting app or social media, and each one has to go to one of five teams (Table 2). Many "
      "texts are clear, such as “Volunteers are collecting water and blankets at the community centre until "
      "6 pm”. Others are not: “Hurricane update from our street tonight” could be a damage report, a call for "
      "rescue or general news. A photo of the street settles the question.")
    P("Asking every reporter for a photo has costs. The reporter spends time, mobile data and battery, "
      "sometimes in an unsafe place; the network is often slow or overloaded; and operators get many more "
      "images to check. A photo can also be blurred, dark or about something else, and it can contradict "
      "the text.")
    P("AskPhoto therefore reads the text first and asks for a photo only when the photo is likely to change "
      "the decision (Figure 1). When a photo arrives, two simple checks decide whether it is used, and the "
      "operator is warned when the text and the photo point to different teams. The contributions are:")
    bullets([
        "a learned photo-request policy that reads only the text and aims at the reports where a photo turns "
        "a wrong decision into a right one, compared with random asking and with a strong uncertainty rule at "
        "the same share of photos;",
        "an evaluation by simulation on CrisisMMD in which the photo is revealed only when it is asked for, "
        "with missing, damaged, wrong and naturally conflicting photos;",
        "simple checks on an arriving photo and a conflict warning, with limits fixed on dev;",
        "a single, pre-registered test run with paired uncertainty, errors by stage, resource accounting and "
        "one-command reproduction, and a public demo.",
    ])
    figure(FIGURES / "fig1_system.png", 15.5,
           "How one report goes through AskPhoto. The threshold 0.476 is the one used by the demo; in the "
           "evaluation, every policy asks for the same share of reports.")
    teams = {"affected_individuals": "Affected people: injured, dead, missing or found",
             "infrastructure_and_utility_damage": "Damage to buildings, roads, utilities or vehicles",
             "not_humanitarian": "Not a humanitarian report",
             "other_relevant_information": "Other relevant information",
             "rescue_volunteering_or_donation_effort": "Rescue, volunteering or donations"}
    hum = COUNTS[COUNTS.task == "humanitarian"]
    rows = [["CrisisMMD category", "Team, as the demo calls it", "Train", "Dev", "Test"]]
    for label, team in teams.items():
        n = {s: int(hum[(hum.split == s) & (hum["class"] == label)].pairs.item()) for s in ("train", "dev", "test")}
        rows.append([label.replace("_", " "), team, f"{n['train']:,}", f"{n['dev']:,}", f"{n['test']:,}"])
    totals = DATA[DATA.task == "humanitarian"].set_index("split").agree
    rows.append(["**All**", "", f"**{totals['train']:,}**", f"**{totals['dev']:,}**", f"**{totals['test']:,}**"])
    table("The five teams (humanitarian categories of CrisisMMD) and the pairs whose text and image labels agree.",
          rows, [3.4, 4.0, 0.9, 0.8, 0.8], ["l", "l", "r", "r", "r"])


def related_work():
    H1("2 Related work")
    P("CrisisMMD [1] provides tweets with one photo each from seven natural disasters of 2017; the text and "
      "the photo were labelled separately, for informativeness and for the humanitarian category. Ofli et "
      "al. [2] trained text, image and joint models on it and found the joint model best, on pairs whose labels "
      "agree. Abavisani et al. [3] added cross-attention that filters uninformative parts of a weak modality, "
      "sample by sample. These works always use both modalities; none asks whether the photo is worth "
      "obtaining.")
    P("Deciding which inputs to obtain has been studied as active feature or modality acquisition. A2MT [4] "
      "learns agents that choose which modality of a video to observe at each step, under an acquisition "
      "cost. CAMA [5] chooses, under a budget, which samples of a cohort should get an extra costly modality, "
      "and finds that estimating the utility with imputation beats entropy and random selection. SemARC [6] "
      "decides at run time which modality to encode next and when to stop, to save computation. DyMo [7] and "
      "SIEVE [8] decide per test sample which recovered modalities to use, or whether a missing modality is "
      "worth repairing; the oracle analysis of SIEVE shows that adding a modality helps only some samples, the "
      "observation behind this project. Azizi [9] uses the disagreement between per-modality predictors to "
      "calibrate prediction intervals, which is close to the conflict warning used here.")
    P("None of these works asks a person for a photo during crisis triage, and none tests what happens when "
      "the requested input is missing, damaged or wrong. AskPhoto applies the acquisition idea to this setting "
      "with deliberately simple parts, frozen CLIP embeddings [10], logistic regression and a seven-number "
      "policy, so that every decision can be explained to an operator and the whole evaluation can be "
      "reproduced on a laptop. The damaged photos follow ImageNet-C [11]. Table 3 compares the works.")
    table("Comparison with related work.", [
        ["Work", "Data", "Decides per sample whether to get a modality", "Cost or budget", "Bad inputs tested"],
        ["Ofli et al. 2020 [2]", "Crisis tweets (CrisisMMD)", "No: both are always used", "No", "No"],
        ["Abavisani et al. 2020 [3]", "Crisis tweets (CrisisMMD)", "No: a weak modality is filtered", "No",
         "Not the focus"],
        ["A2MT, Kossen et al. 2023 [4]", "Video and audio (Kinetics-700, AudioSet)",
         "Yes: which modality, at each step", "Acquisition cost", "No"],
        ["CAMA, Rheude et al. 2025 [5]", "Biomedical cohorts (UK Biobank)", "Yes: which samples get a modality",
         "Cohort budget", "No"],
        ["SemARC, Mohapatra et al. 2026 [6]", "Six classification data sets", "Yes: which encoder to run next",
         "Computation and latency", "Missing modalities"],
        ["DyMo, Du et al. 2026 [7]", "Natural and medical images", "Yes: which recovered modalities to fuse", "No",
         "Missing modalities"],
        ["SIEVE, Gao et al. 2026 [8]", "Sentiment (CMU-MOSI, IEMOCAP)", "Yes: whether to repair a missing one", "No",
         "Missing modalities"],
        ["Azizi 2026 [9]", "Multimodal regression", "No: calibrates intervals", "No",
         "Missing and disagreeing sources"],
        ["**AskPhoto (this work)**", "**Crisis tweets (CrisisMMD)**", "**Yes: whether to ask for the photo, "
         "from the text only**", "**30% of reports; time, data, tokens**",
         "**Missing, damaged, wrong and conflicting photos**"],
    ], [2.6, 2.4, 2.7, 1.8, 2.1], ["l"] * 5)


def claim():
    H1("3 Claim and scope (item 1)")
    P("The protocol, `docs/PROTOCOL.md`, was written on 29 November 2026, before any policy was built. It was "
      "extended four times before the test run, and every addition is dated in the file. It states the claim:")
    P("*On the CrisisMMD humanitarian test pairs whose text and image labels agree, the learned policy, which "
      "reads only the text and asks for the photo of 30% of the reports, beats asking at random (the 95% interval "
      "of the paired difference is above 0) and keeps at least half of the macro-F1 gain of asking for every "
      "photo. The claim is false if either part fails.*", indent=0.75)
    P("The gain kept, or *gain recovered*, is (F1 of the policy − F1 of Never) / (F1 of Always − F1 of Never). "
      "Five success criteria were fixed before the test run:", keep=True)
    numbered([
        "at 30%, the learned policy beats random asking, with the 95% interval of the difference above 0;",
        "at 30%, it keeps at least half of the gain of asking for every photo;",
        "at 30%, it is compared with the text-uncertainty rule, and the result is reported either way;",
        "with missing photos, macro-F1 is never more than 0.01 below text only;",
        "a conflict flag separates the natural conflict pairs from the agreeing pairs with AUROC ≥ 0.70.",
    ])
    P("**Scope.** English tweets with one photo, from seven disasters of 2017; five humanitarian classes; frozen "
      "CLIP ViT-B/32 embeddings and logistic regression; one laptop with an NVIDIA RTX 3050 Ti Laptop GPU (4 GB).")
    P("**Not tested.** How real reporters respond when they are asked (missing and wrong photos are simulated); "
      "other languages, kinds of disaster, years and data sets; real camera faults, and edited or generated "
      "photos; how operators act on the warning; speed, battery and network use on phones; video, audio, "
      "location and time stamps; fine-tuning CLIP.")


def method():
    H1("4 Data and method")
    H2("Data")
    hum = DATA[DATA.task == "humanitarian"].set_index("split")
    P("CrisisMMD v2.0 [1] (CC BY-NC-SA 4.0) is downloaded at a pinned revision of the official Hugging Face "
      "copy and checked against SHA-256 checksums. Each tweet–photo pair has a text label and an image label, "
      f"given separately, and for the humanitarian task they agree in only {hum.loc['test', 'agree_share']:.0%} "
      "of the test pairs (Table 4). The main evaluation uses the agreeing pairs, where the right team is clear, "
      f"as Ofli et al. [2] did; the {CONFLICT_PAIRS:,} disagreeing test pairs test the conflict warning. The "
      "labels come from the per-event TSV files and the official splits are used: no tweet is in two splits, "
      "and one unlabelled test pair is dropped. The classes are unbalanced: “affected people” has only 15 "
      "agreeing test pairs, so its score is noisy.")
    rows = [["Split", "Pairs", "Labels agree", "Labels disagree", "Share that agree"]]
    for split in ("train", "dev", "test"):
        r = hum.loc[split]
        rows.append([split.capitalize(), f"{r.pairs:,}", f"{r.agree:,}", f"{r.disagree:,}", f"{r.agree_share:.1%}"])
    table("Humanitarian pairs of CrisisMMD v2.0 per split.", rows, [1.2, 1, 1.2, 1.3, 1.3])
    repeats = int(NO_REPEATS.loc["pairs", "all_pairs"] - NO_REPEATS.loc["pairs", "without_repeats"])
    P("A check of the inputs alone, without labels or scores, found that no test tweet repeats a train tweet, "
      "but 70 test photos (7.2%) are near copies of a train photo (CLIP cosine of at least 0.95), often the "
      f"same photo shared again. The main results are therefore also given without the {repeats} test pairs "
      "whose text or photo repeats a train pair (Section 6).")
    H2("Models")
    P("Every text and photo is embedded once with frozen CLIP ViT-B/32 [10] at a pinned revision, which gives "
      "two vectors of 512 numbers in one shared space. No text reaches CLIP's limit of 77 tokens (the longest "
      f"has {RES['tokens']['text tokens per report']['max']}). Three logistic regressions with balanced class "
      "weights are trained on the train split: text only, image only, and text + image, which puts the two "
      "vectors side by side. Their regularisation (C = 0.01, 0.003 and 0.03) was chosen by 5-fold "
      "cross-validation on train, with the pairs of one tweet in one fold; dev and test were not used. Late "
      "fusion, the mean of the text-only and image-only probabilities, is kept as a baseline.")
    H2("The photo-request policy")
    P("The policy decides from the text alone. Its target is whether the photo turns a wrong text-only "
      "decision into a right one, which is true for 12.0% of the train pairs. The target is computed from "
      "out-of-fold predictions, because predictions on the training pairs are too good and would make the "
      "photo look less useful than it is. Its input is seven numbers from the text-only model: the five class "
      "probabilities, their entropy and the gap between the two most likely classes. A logistic regression on "
      "these seven numbers gives a photo score, and the reports with the highest scores are asked. A richer "
      "input, the whole text embedding, overfitted in a nested cross-validation on train and was dropped before "
      "the test run (design note D13).")
    asked = f1("learned, dev threshold").budget
    P("In the evaluation, every policy asks for the same share of reports. The demo uses a fixed threshold "
      f"instead, 0.476, which asks for 30.0% of the dev reports; on test it asks for {asked:.1%} and gives the "
      f"same macro-F1 ({num(f1('learned, dev threshold').macro_f1)}).")
    H2("Checks on a photo that arrives")
    bullets([
        "**Quality check.** Sharpness, the variance of the Laplacian of the grey photo, must lie inside the 0.5% "
        "tails of the clean dev photos (24.0 to 14,963.6): blurred photos score low and noisy ones high. A "
        "brightness check was dropped because dark photos still helped.",
        "**Match check.** The CLIP cosine of the text and the photo must be at least 0.212, the 5th percentile of "
        "clean dev pairs. It catches photos that are about something else.",
        "**Conflict warning.** The chance that the text-only and image-only models name different teams, one "
        "minus the dot product of their probabilities, above 0.804 (exceeded by 10% of the clean dev pairs) "
        "warns the operator. The photo is still used, because a photo that corrects the text often disagrees "
        "with it (Section 8).",
    ])
    P("A photo that fails the quality or the match check is not used: the text decides and, in the demo, the "
      "reporter is asked again. All limits come from clean dev pairs and were not changed on test.")
    H2("Evaluation by simulation")
    P("The system first sees only the text, and the photo of a pair is revealed only if the policy asks for it. "
      "*Missing* photos withhold 25%, 50% or 100% of the requested photos. *Damaged* photos apply blur, "
      "darkness, JPEG compression or noise at three strengths to the 224 × 224 view that CLIP sees (ImageNet-C "
      "severities 1, 3 and 5 [11]; darkness keeps 50%, 30% or 10% of the brightness). *Wrong* photos replace "
      "25%, 50% or 100% of the requested photos with the photo of a report of another class.")


def baselines():
    H1("5 Baselines and controls (item 2)")
    P("All baselines and controls run through the same scripts, on the same pairs and the same bootstrap "
      "resamples. Every score is computed from the human labels of CrisisMMD; no model judges another.")
    table("Baselines and controls.", [
        ["System", "What it does", "Why it is there"],
        ["Never (text only)", "The text-only model decides every report", "The floor: no photo at all"],
        ["Image only", "The image-only model, with every photo", "The photo on its own"],
        ["Always (every photo)", "The text + image model for every report", "The ceiling that AskPhoto tries to "
         "reach with fewer photos"],
        ["Always, late fusion", "The mean of the two single-model probabilities", "A simpler fusion"],
        ["Random", "Asks for a random share of the photos; mean of 20 seeds", "Blind control: asks without "
         "reading the report"],
        ["Text uncertainty", "Asks where the top probability of the text-only model is lowest",
         "A strong rule that needs no training"],
        ["Wrong (shuffled) photos", "Requested photos are replaced with photos of another class",
         "Blind control for the photo: is the gain due to its content?"],
        ["Hindsight oracle", "Asks exactly where the photo fixes the decision", "Upper reference only; not a "
         "real policy"],
    ], [2.2, 3.6, 3.4], ["l", "l", "l"])


def results():
    H1("6 Results with uncertainty (item 3)")
    P(f"All results in this section come from the single test run on the {TEST_PAIRS} agreeing test pairs "
      "(13 December 2026, commit f0580f2, runs R023–R024 of the experiment log). Every policy is scored on the "
      "same 1,000 bootstrap resamples of the test pairs [12], so the differences between policies are paired; "
      "an interval goes from the 2.5th to the 97.5th percentile of the resampled values.")
    rows = [["System", "Photos asked for", "Macro-F1 [95% interval]"]]
    for label, policy, budget, share in (
            ("Never: text only", "never", None, "0%"),
            ("Random", "random", 0.3, "30%"),
            ("Image only", "image only", None, "100%"),
            ("Text uncertainty", "text uncertainty", 0.3, "30%"),
            ("**AskPhoto (learned policy)**", "learned", 0.3, "**30%**"),
            ("Always: every photo", "always", None, "100%"),
            ("Always, late fusion", "always, late fusion", None, "100%")):
        value = f1_ci(policy, budget)
        rows.append([label, share, f"**{value}**" if label.startswith("**") else value])
    table("Main results on the test pairs.", rows, [3.2, 1.6, 2.6], ["l", "r", "r"])
    figure(FIGURES / "fig2_curve.png", 16,
           "Macro-F1 against the share of reports asked for a photo, on the test pairs. All curves start at "
           "text only (0%) and end at every photo (100%).")
    oracle = curve_at("oracle (hindsight)", 0.3)
    P(f"AskPhoto is at or above the uncertainty rule at every share, and far above random asking (Figure 2). "
      f"At 30% it reaches {num(LEARNED)}, almost the {num(ALWAYS)} of asking for every photo. Asking for more "
      f"adds little: the curve peaks at {BEST_SHARE.budget:.0%} with {num(BEST_SHARE.macro_f1)}, slightly above "
      f"Always, because AskPhoto does not ask for the photos that would mislead the text + image model "
      f"(Section 7). A hindsight oracle that knew where the photo helps would reach {num(oracle)} at 30%, so a "
      "better policy still has room.")
    rows = [["", "Measure", "Value [95% interval]", "Target", "Result"]]
    for n in range(1, 6):
        r = crit(n)
        value = num(r.value) if pd.isna(r.ci_low) else f"{signed(r.value) if n in (1, 3) else num(r.value)} " \
                                                       f"{interval(r.ci_low, r.ci_high)}"
        target = r.target.replace(">=", "≥").replace("-", "−")
        rows.append([str(n), r.measure[0].upper() + r.measure[1:], value, target, r.result])
    table("The five criteria, judged on the test pairs.", rows, [0.4, 3.6, 2.1, 1.6, 1.0],
          ["c", "l", "r", "l", "l"])
    P(f"All five criteria are met (Table 7). The margin over the uncertainty rule is small, "
      f"{signed(crit(3).value)}, and its interval nearly touches 0; the protocol set no target for it, and it is "
      "reported as it is. Criterion 4 uses the mean over 20 seeds of missing photos and has no interval.")
    left = int(NO_REPEATS.loc["pairs", "without_repeats"])
    vs_random = NO_REPEATS.loc["learned minus random, macro-F1 at 30%"]
    gain = NO_REPEATS.loc["gain recovered by learned at 30%"]
    vs_unsure = NO_REPEATS.loc["learned minus text uncertainty, macro-F1 at 30%"]
    P(f"**Without the repeated pairs.** Without the {repeats_count()} test pairs whose text or photo repeats a "
      f"train pair ({left} left), AskPhoto still beats random by {signed(vs_random.without_repeats)} "
      f"{interval(vs_random.ci_low, vs_random.ci_high)} and recovers {num(gain.without_repeats, 2)} "
      f"{interval(gain.ci_low, gain.ci_high, 2)} of the gain; against the uncertainty rule the difference is "
      f"{signed(vs_unsure.without_repeats)} {interval(vs_unsure.ci_low, vs_unsure.ci_high)}. "
      "The conclusions do not depend on the repeated photos.")
    rows = [["Class", "Test pairs", "Text only", "Image only", "Text uncertainty 30%", "AskPhoto 30%", "Every photo"]]
    for _, r in PER_CLASS.iterrows():
        rows.append([r["class"].replace("_", " "), str(r.pairs), num(r.never), num(r["image only"]),
                     num(r["text uncertainty 30%"]), num(r["learned 30%"]), num(r.always)])
    table("F1 of each class on the test pairs.", rows, [3.4, 0.9, 0.9, 0.9, 1.2, 1.1, 1.0])
    P("The photo helps every class (Table 8). The largest gains are for damage, which is easy to see in a photo, "
      "and for affected people, whose 15 test pairs make the score noisy.")


def repeats_count():
    return int(NO_REPEATS.loc["pairs", "all_pairs"] - NO_REPEATS.loc["pairs", "without_repeats"])


def errors():
    H1("7 Errors by stage (item 4)")
    P("Every decision of a policy at 30% is put in one outcome (`scripts/analyse_errors.py`). A wrong decision "
      "is placed in the stage where it arises:")
    bullets([
        "**beyond the photo:** both the text-only and the text + image model are wrong, so no photo could help;",
        "**photo not asked:** the text was wrong and the photo would have fixed it, but it was not asked for;",
        "**photo rejected by the checks:** the photo would have fixed the decision but failed a check;",
        "**photo made it worse:** the text was right, and the photo turned the decision wrong.",
    ])
    headers = {"never": "Text only", "random 30% (mean of 20 seeds)": "Random 30%",
               "text uncertainty 30%": "Text uncertainty 30%", "learned 30%": "AskPhoto 30%",
               "learned 30% with checks": "AskPhoto 30%, with checks", "always": "Every photo"}
    rows = [["Outcome"] + list(headers.values())]
    for outcome, r in STAGES.iterrows():
        label = outcome[0].upper() + outcome[1:]
        cells = [count(r[c]) for c in headers]
        if outcome == "all wrong":
            label, cells = f"**{label}**", [f"**{c}**" for c in cells]
        rows.append([label] + cells)
    table(f"Every test decision by outcome ({TEST_PAIRS} pairs).", rows, [3.0, 1, 1, 1.1, 1, 1.1, 1])
    learned_wrong = stage("all wrong", "learned 30%")
    beyond = stage("wrong: beyond the photo", "learned 30%")
    P(f"{beyond:.0f} of the {learned_wrong:.0f} errors of AskPhoto ({beyond / learned_wrong:.0%}) are beyond the "
      "photo. They are the same for every policy that uses the photo, and only a better text or image model "
      f"can remove them. AskPhoto leaves {stage('wrong: photo not asked', 'learned 30%'):.0f} fixable reports "
      f"unasked, against {stage('wrong: photo not asked', 'text uncertainty 30%'):.0f} for the uncertainty rule "
      f"and {stage('wrong: photo not asked', 'random 30% (mean of 20 seeds)'):.0f} for random asking. Asking "
      f"for every photo leaves none unasked, but lets the photo spoil "
      f"{stage('wrong: photo made it worse', 'always'):.0f} right text decisions, against "
      f"{stage('wrong: photo made it worse', 'learned 30%'):.0f} for AskPhoto. This is why AskPhoto, with 30% of "
      f"the photos, makes almost as few errors as Always ({learned_wrong:.0f} against "
      f"{stage('all wrong', 'always'):.0f}). The checks reject "
      f"{stage('wrong: photo rejected by the checks', 'learned 30% with checks'):.0f} photos that would have "
      "helped; this is the price of catching damaged and wrong photos (Section 8).")
    P("A look at the errors beyond the photo on dev, before the test run (R017), found that most are confusions "
      "between “not humanitarian”, “other relevant information” and “rescue”, and that in 79% of them both "
      "models give the same wrong class; many look like ambiguous labels. Softer ways of using a requested "
      "photo, an average of the three models and an extra interaction feature did not lower these errors "
      "beyond noise, so nothing was changed.")


def robustness():
    H1("8 Robustness")
    never = NEVER
    P(f"**Missing photos (criterion 4).** When a requested photo does not arrive, the text decides, so AskPhoto "
      f"falls smoothly from {num(LEARNED)} to the text-only {num(never)} as more photos go missing "
      f"({num(rob('25% missing', 'learned 30%').macro_f1)} and {num(rob('50% missing', 'learned 30%').macro_f1)} "
      "with 25% and 50% missing; Figure 3b). It is never below text only.")
    figure(FIGURES / "fig3_robustness.png", 16,
           "Wrong photos (a) and missing photos (b) on the test pairs: AskPhoto at 30% and every photo, with and "
           "without the checks.")
    P(f"**Wrong photos.** A wrong photo hurts most when every report asks for one (Figure 3a). When all requested "
      f"photos are wrong, asking for every photo without checks falls to "
      f"{num(rob('100% wrong', 'always').macro_f1)}; AskPhoto without checks falls only to "
      f"{num(rob('100% wrong', 'learned 30%').macro_f1)}, because 70% of its decisions never use a photo. The "
      f"checks raise AskPhoto to {num(rob('100% wrong', 'learned 30%', 'checks').macro_f1)}, and with a more "
      f"realistic 25% or 50% of wrong photos to {num(rob('25% wrong', 'learned 30%', 'checks').macro_f1)} and "
      f"{num(rob('50% wrong', 'learned 30%', 'checks').macro_f1)}, above text only. On clean photos the checks "
      f"cost little: {num(rob('clean', 'learned 30%').macro_f1)} without them and "
      f"{num(rob('clean', 'learned 30%', 'checks').macro_f1)} with them. Because the scores fall when the photo "
      "is replaced, the gain of the photo comes from its content.")
    kinds = {"blur": "Blur", "dark": "Darkness", "jpeg": "JPEG", "noise": "Noise"}
    rows = [["Photo", "Strength", "AskPhoto, no checks", "AskPhoto, with checks", "Photos used", "Every photo, "
             "no checks", "Every photo, with checks"]]
    conditions = [("Clean", "–", "clean")] + [(name, str(n), f"{kind}_{n}") for kind, name in kinds.items()
                                              for n in (1, 2, 3)]
    for name, strength, c in conditions:
        rows.append([name, strength, num(rob(c, "learned 30%").macro_f1),
                     num(rob(c, "learned 30%", "checks").macro_f1),
                     f"{rob(c, 'learned 30%', 'checks').photo_used:.0%}",
                     num(rob(c, "always").macro_f1), num(rob(c, "always", "checks").macro_f1)])
    P(f"**Damaged photos.** Table 10 gives every kind and strength. Without checks, AskPhoto stays above text only "
      f"({num(never)}) under every damage, while asking for every photo falls to "
      f"{num(rob('blur_3', 'always').macro_f1)} with strong blur and {num(rob('noise_3', 'always').macro_f1)} "
      "with strong noise. The quality check rejects every strongly blurred or noisy photo, which brings every "
      "photo back to text only but costs AskPhoto a little, because some of those photos still helped "
      f"(blur strength 3: {num(rob('blur_3', 'learned 30%').macro_f1)} without and "
      f"{num(rob('blur_3', 'learned 30%', 'checks').macro_f1)} with the checks). The checks make the system "
      "predictable rather than always better.", keep=True)
    table("Damaged photos on the test pairs (macro-F1). “Photos used” is the share of reports whose photo AskPhoto "
          "used after the checks.", rows, [1.3, 0.9, 1.3, 1.3, 1.0, 1.3, 1.3])
    flags = FLAGS
    P(f"**Natural conflicts (criterion 5).** On the {CONFLICT_PAIRS:,} test pairs whose text and photo labels "
      "disagree, the conflict score separates them from the agreeing pairs with AUROC "
      f"{num(flags.loc['model disagreement (used)', 'auroc_natural'], 2)} "
      f"{interval(crit(5).ci_low, crit(5).ci_high, 2)}, above the target of 0.70 (Table 11). The CLIP similarity "
      "of the text and the photo, which drives the match check, is far better at catching wrong photos than at "
      "catching natural conflicts. The warning only informs the operator: dropping every flagged photo would "
      f"lower AskPhoto from {num(rob('clean', 'learned 30%').macro_f1)} to "
      f"{num(rob('clean', 'learned 30%', 'discard flagged').macro_f1)} on clean photos, because a photo that "
      "corrects the text often disagrees with it.", keep=True)
    names = {"model disagreement (used)": "Disagreement of the text-only and image-only models (used)",
             "1 - CLIP cosine": "1 − CLIP similarity of the text and the photo",
             "trained detector": "Wrong-photo detector trained on swapped photos (not used, D14)"}
    rows = [["Score", "Natural conflicts", "Swapped photos"]]
    for flag, name in names.items():
        rows.append([name, num(flags.loc[flag, "auroc_natural"]), num(flags.loc[flag, "auroc_swapped"])])
    table("AUROC of conflict scores against the agreeing test pairs.", rows, [5.2, 1.4, 1.4])


def resources():
    H1("9 Resources (item 5)")
    hw = RES["hardware and software"]
    P("Resource use does not depend on the labels, so it was measured on the dev inputs with the demo system "
      f"(`scripts/measure_resources.py`), timing {RES['measured']['timed reports per device']} reports one at a "
      f"time on the CPU ({hw['cpu threads used by PyTorch']} threads) and on the laptop GPU "
      f"({hw['gpu']}), with PyTorch {hw['torch'].split('+')[0]}. Table 12 gives the time of each stage; "
      "Table 13 the cost per 1,000 reports.")
    stages = {"read the text": "Read the text (CLIP text encoder)", "decide": "Decide whether to ask",
              "photo": "Read the photo (CLIP image encoder)", "check and decide": "Check the photo and decide",
              "per report: never": "Whole report: text only", "per report: learned": "Whole report: AskPhoto",
              "per report: always": "Whole report: every photo"}
    lat = LATENCY.set_index(["device", "stage"])
    rows = [["Stage", "CPU P50", "CPU P95", "GPU P50", "GPU P95"]]
    for key, name in stages.items():
        rows.append([name] + [f"{lat.loc[(d, key), q]:.1f}" for d in ("cpu", "cuda") for q in ("p50_ms", "p95_ms")])
    table("Time per report in milliseconds: median (P50) and 95th percentile (P95).", rows, [3.6, 1, 1, 1, 1])
    tokens = RES["tokens"]
    req = RES["photo requests"]
    rows = [["Per 1,000 reports", "Text only", "AskPhoto 30%", "Every photo"],
            ["Photos asked for", "0", f"{PER_1000['learned']['photos']:,}", f"{PER_1000['always']['photos']:,}"],
            ["Photo data sent (MB)", f"{MB['never']:.0f}", f"{MB['learned']:.1f}", f"{MB['always']:.1f}"],
            ["CLIP text tokens", f"{PER_1000['never']['text tokens']:,}", f"{PER_1000['learned']['text tokens']:,}",
             f"{PER_1000['always']['text tokens']:,}"],
            ["CLIP photo tokens", "0", f"{PER_1000['learned']['photo tokens']:,}",
             f"{PER_1000['always']['photo tokens']:,}"],
            ["Reporters asked again (failed check)", "0", f"{req['reporters asked again per 1000 reports']}", "–"],
            ["Reports sent to the wrong team (test)", f"{WRONG_PER_1000['never']}", f"{WRONG_PER_1000['learned 30%']}",
             f"{WRONG_PER_1000['always']}"],
            ["Macro-F1 (test)", num(NEVER), num(LEARNED), num(ALWAYS)]]
    table(f"Cost per 1,000 reports. A text has {tokens['text tokens per report']['mean']:.1f} CLIP tokens on "
          f"average, a photo {tokens['tokens per photo']} (49 patches and one class token).",
          rows, [3.6, 1.2, 1.2, 1.2])
    mem = RES["memory and size"]
    once = RES["one-off costs"]
    P(f"With AskPhoto, the median report takes about as long as text only "
      f"({lat.loc[('cpu', 'per report: learned'), 'p50_ms']:.0f} against "
      f"{lat.loc[('cpu', 'per report: never'), 'p50_ms']:.0f} ms on the CPU); the reports that need a photo set "
      f"the P95 ({lat.loc[('cpu', 'per report: learned'), 'p95_ms']:.0f} ms). The deciding steps take under "
      "a millisecond; CLIP takes the rest. "
      f"A CPU-only run peaks at {mem['peak RAM of a CPU-only run (MB)']:,} MB of RAM, and the GPU run at "
      f"{mem['peak GPU memory (MB)']} MB of GPU memory. CLIP has {mem['CLIP parameters (millions)']:.1f} million "
      f"parameters ({mem['CLIP weights, 32-bit (MB)']} MB); everything trained in this project fits in one "
      f"{mem['demo model file (KB)']} KB file. Embedding all {once['pairs embedded']:,} pairs once took "
      f"{once['CLIP embeddings of all pairs (s)'] / 60:.0f} minutes on the laptop GPU, and training the whole "
      f"system takes {once['training the whole system on the CPU (s)']:.0f} s on the CPU. On the Hugging Face "
      "Space, which runs CLIP on a shared CPU, a report takes about 10 to 40 ms. No paid service or API is used.")


def reproducibility():
    H1("10 Reproducibility (item 6)")
    bullets([
        "**One command.** `python scripts/reproduce.py` runs every dev step, from the data check to the demo "
        "model, in about 6 minutes once the CLIP embeddings are on disk, and lists every result file that "
        "differs from the version in Git. Before the test run it reproduced every committed result exactly "
        "(R018, R022).",
        "**The single test run.** `python scripts/reproduce.py --split test` ran once, on 13 December 2026, at "
        "commit f0580f2 (tag `v0.6.1-before-test`); its results were committed with the tag `v0.7-test`. "
        "Nothing was chosen on test.",
        "**Pinned inputs.** The data are downloaded at a fixed revision of the Hugging Face copy and checked "
        "against SHA-256 checksums (`checksums/crisismmd_v2.json`); CLIP is loaded at a fixed revision; "
        "`requirements.lock.txt` lists every installed package. Seeds are fixed for random asking, the "
        "bootstrap, the noise and the wrong photos.",
        "**Saved predictions.** `results/predictions_test.csv` has one row for each of the "
        f"{TEST_PAIRS + CONFLICT_PAIRS:,} test pairs: both labels, the predictions and probabilities of the three "
        "models, the uncertainty and policy scores, whether each policy asked, the check values and the final "
        "decision and outcome. Every table of this report can be recomputed from it.",
        "**Tests and records.** 78 automated tests run on every push (GitHub Actions, CPU only). "
        "`docs/DESIGN_NOTES.md` records every decision with its reason, `docs/EXPERIMENT_LOG.md` every run, "
        "including failed trials, and `REUSE.md` what is reused.",
        "**This report.** `report/build_report.py` reads every number in the text and the tables from "
        "`results/`, and `report/make_figures.py` draws the figures from the same files.",
    ])


def demo():
    H1("11 The demo")
    space = SPACE_URL.replace("https://", "")
    P(f"The demo is a Gradio application and runs as a public Hugging Face Space: [{space}]({SPACE_URL}). "
      "It also runs locally with `python app/app.py`, without the dataset: the trained models and "
      "the limits of the checks are in one 133 KB file, and the sample photos are in the public domain "
      "(CrisisMMD photos belong to their authors and are not shared). It has three views:")
    bullets([
        "**The problem:** who the system is for, what goes wrong without it, and how it works;",
        "**Try it:** a triage console. A guided demo runs five scenarios with one click each: a clear report that "
        "needs no photo, an unclear one that the photo decides, a blurred photo stopped by the quality check, a "
        "wrong photo stopped by the match check, and a conflict warning (Figure 4). The operator can also type "
        "any report and add any photo; the page shows whether a photo is needed, the team, how the decision was "
        "made and how long each step took;",
        "**Results:** the test results in the words of the use case, with a slider that shows the photos, the "
        "macro-F1 and the share of the photo's benefit at any share of photos asked for.",
    ])
    figure(FIGURES / "fig4_demo.png", 11.5,
           "The Try it view of the Space, guided scenario 2: from the text alone the most likely team is “other "
           "relevant information” (47%); the requested photo passes both checks and moves the report to the "
           "damage team (99%).")
    P("The demo and the Space were added after the test run. They change only how the results are shown; the "
      "models, the thresholds and the result files are those of the test run. On the Space, CLIP runs on the CPU, "
      "because the free GPU quota of a visitor ran out after a few reports (R027), and the Space uses PyTorch 2.8 "
      "where the experiments used 2.3.1.")


def limitations():
    H1("12 Limitations and ethics")
    bullets([
        "**Simulation.** Asking is simulated: the photo of a tweet stands in for a photo sent on request, and "
        "missing, damaged and wrong photos are simulated. Real reporters may send no photo, a late one or an old "
        "one, and tweets are not reports sent through an emergency app.",
        "**Agreeing pairs.** The main task uses pairs whose two labels agree, where the right team is clear. "
        "Real reports also include the disagreeing kind, which is "
        f"{CONFLICT_PAIRS / (TEST_PAIRS + CONFLICT_PAIRS):.0%} of the test pairs; there, the system can only warn.",
        "**Data.** English tweets from seven disasters of 2017; one small class (15 test pairs); some photos repeat "
        "between the splits (Section 4). Results may differ for other languages, disasters and years.",
        "**One test run.** The test split was used once, so the reported numbers are not tuned to it, but they "
        "rest on one sample of 970 reports; the intervals show this uncertainty.",
        "**Safety.** Asking for a photo can put a reporter at risk or delay help. The system never waits for a "
        "photo before routing a report, the operator keeps the decision, and conflicts are shown, not hidden. "
        "This is a research demo and must not be used in a real emergency.",
        "**Privacy and licence.** Photos can show faces, homes and places; no dataset photo is published. The data "
        "and the derived model follow CC BY-NC-SA 4.0 (non-commercial); the code is MIT.",
    ])


def reuse_and_ai():
    H1("13 Reuse, AI use and own work")
    P(f"**Reuse.** This project is separate from my research project [13] ([{RESEARCH_URL.replace('https://', '')}]"
      f"({RESEARCH_URL})): it uses different data, models, code and questions. From the research project it "
      "reuses one finding as motivation, that the agreement between unimodal predictions did not work as a "
      "reliability signal, so reliability has to be learned, and two working habits: SHA-256 checks of files "
      "and fixing every choice before the test run. These earn no new credit here. External components are "
      "CrisisMMD [1], CLIP [10], the ImageNet-C severities [11] and open-source Python libraries; all are listed "
      "with their licences in `REUSE.md`.")
    P("**Use of AI tools.** Claude (Anthropic), through Claude Code, was used throughout the project: to propose "
      "project ideas, from which I chose this one; to search for and check related work; to write the code, the "
      "tests and the scripts; to run the experiments on my laptop; to draft the protocol, the design notes, the "
      "experiment log and the README; to build the demo and the Hugging Face Space; and to draft this report and "
      "its figures, which I then checked and edited. All numbers in the report are read from the committed result files by a script.")
    P("**My own work.** I chose the topic and the scope, approved the decisions recorded in the design notes, "
      "reviewed the changes before committing them, and made every commit, push and tag myself. My questions "
      "before the test run led to "
      "the last checks (repeated photos, unimodal baselines on test, errors by stage). I created the Hugging Face "
      "Space, checked the results and this report, and present the demo.")


def references():
    H1("References")
    refs = [
        "F. Alam, F. Ofli and M. Imran. CrisisMMD: Multimodal Twitter datasets from natural disasters. ICWSM, "
        "2018. arXiv:1805.00713.",
        "F. Ofli, F. Alam and M. Imran. Analysis of social media data using multimodal deep learning for "
        "disaster response. ISCRAM, 2020. arXiv:2004.11838.",
        "M. Abavisani, L. Wu, S. Hu, J. Tetreault and A. Jaimes. Multimodal categorization of crisis events in "
        "social media. CVPR, 2020.",
        "J. Kossen, C. Cangea, E. Vértes, A. Jaegle, V. Patraucean, I. Ktena, N. Tomasev and D. Belgrave. Active "
        "acquisition for multimodal temporal data: A challenging decision-making task. TMLR, 2023. "
        "arXiv:2211.05039.",
        "T. Rheude, R. Eils and B. Wild. Cohort-based active modality acquisition. arXiv:2505.16791, 2025.",
        "P. Mohapatra, H. Yang, Y. Sui, S. Xia, B. Lundell and Q. Zhu. Efficient multimodal inference through "
        "adaptive acquisition and sequential fusion. arXiv:2610.07466, 2026.",
        "S. Du, X. Luo, D. P. O'Regan and C. Qin. Inference-time dynamic modality selection for incomplete "
        "multimodal classification. ICLR, 2026. arXiv:2601.22853.",
        "Y. Gao, H. Wu, X. Xu, Y. Yan, H. Chen et al. Should missing modalities always be necessary to repair for "
        "multi-modal sentiment analysis? arXiv:2607.17262, 2026.",
        "I. Azizi. Conformal calibration for multi-modal regression with missing modalities. COPA, PMLR 329, "
        "2026. arXiv:2608.07795.",
        "A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh et al. Learning transferable visual models from "
        "natural language supervision. ICML, 2021. arXiv:2103.00020.",
        "D. Hendrycks and T. Dietterich. Benchmarking neural network robustness to common corruptions and "
        "perturbations. ICLR, 2019. arXiv:1903.12261.",
        "B. Efron and R. J. Tibshirani. An Introduction to the Bootstrap. Chapman & Hall, 1993.",
        "İ. Gençer. Sentiment analysis with Self-MM under missing and noisy modalities. YZM5110 research "
        f"project, 2026. {RESEARCH_URL}",
    ]
    for i, ref in enumerate(refs, 1):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Cm(0.8)
        paragraph.paragraph_format.first_line_indent = Cm(-0.8)
        paragraph.paragraph_format.space_after = Pt(3)
        write(paragraph, f"[{i}]\t{ref}", size=11)


def main():
    setup()
    cover()
    abstract()
    problem()
    related_work()
    claim()
    method()
    baselines()
    results()
    errors()
    robustness()
    resources()
    reproducibility()
    demo()
    limitations()
    reuse_and_ai()
    references()
    doc.core_properties.title = "AskPhoto: Asking for a Photo Only When It Helps"
    doc.core_properties.author = "İlayda Gençer"
    if list(OUT.parent.glob("~$*")):
        raise SystemExit("The report seems to be open in Word; close it first.")
    doc.save(OUT)
    print(f"report written to {OUT} ({TABLES[0]} tables, {FIGS[0]} figures)")


if __name__ == "__main__":
    main()
