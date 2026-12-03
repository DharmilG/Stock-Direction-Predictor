"""Build College_Review_v3_NSE_Direction.pptx — black and white, 21 slides."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "CV" / "slides" / "assets"
OUT = ROOT / "College_Review_v3_NSE_Direction.pptx"

BLACK = RGBColor(0, 0, 0)
WHITE = RGBColor(255, 255, 255)
GRAY = RGBColor(110, 110, 110)
LIGHT = RGBColor(242, 242, 242)
FONT = "Aptos"
MONO = "Consolas"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, value, left, top, width, height, size=14, *, bold=False, color=BLACK, font=FONT, align=PP_ALIGN.CENTER):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    p = frame.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = value
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return box


def rule(slide, left, top, width, *, color=GRAY, height=0.015):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape


def base(number: int, title: str, subtitle: str, footnote: str = ""):
    slide = prs.slides.add_slide(BLANK)
    text(slide, f"{number:02d} / 21", 0.6, 7.05, 2.0, 0.25, 9, color=GRAY, font=MONO, align=PP_ALIGN.LEFT)
    rule(slide, 0.6, 7.32, 12.13)
    text(slide, title, 0.7, 0.6, 11.9, 0.95, 30, bold=True)
    text(slide, subtitle, 0.7, 1.6, 11.9, 0.75, 13, color=GRAY)
    if footnote:
        text(slide, footnote, 0.7, 6.75, 11.9, 0.28, 8.5, color=GRAY, font=MONO)
    return slide


def card(slide, value, label, left, top, width, height, *, value_size=30):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = WHITE
    shape.line.color.rgb = BLACK
    shape.line.width = Pt(1.1)
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_left = Inches(0.12)
    frame.margin_right = Inches(0.08)
    p = frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = value
    r.font.name = FONT
    r.font.size = Pt(value_size)
    r.font.bold = True
    r.font.color.rgb = BLACK
    p2 = frame.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = label
    r2.font.name = MONO
    r2.font.size = Pt(9)
    r2.font.color.rgb = GRAY
    return shape


def band(slide, value, left, top, width, height, *, fill=BLACK, color=WHITE, size=13):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_left = Inches(0.15)
    p = frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = value
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = color
    return shape


def table(slide, rows, left, top, width, height, col_widths=None, size=10.5):
    tbl = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width), Inches(height)).table
    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)
    for ri, row in enumerate(rows):
        tbl.rows[ri].height = Inches(height / len(rows))
        for ci, value in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = BLACK if ri == 0 else (LIGHT if ri % 2 else WHITE)
            cell.margin_left = Inches(0.1)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            frame = cell.text_frame
            frame.clear()
            p = frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(value)
            r.font.name = FONT if ri == 0 else MONO
            r.font.size = Pt(size)
            r.font.bold = ri == 0
            r.font.color.rgb = WHITE if ri == 0 else BLACK
    return tbl


def box(slide, value, left, top, width, height, *, size=10.5, fill=WHITE):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = BLACK
    shape.line.width = Pt(1.0)
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = value
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = BLACK
    return shape


def arrow(slide, left, top, value="→", width=0.4, height=0.5):
    return text(slide, value, left, top, width, height, 20, bold=True, align=PP_ALIGN.CENTER)


def image_fit(slide, path, left, top, width, height):
    with Image.open(path) as im:
        ratio = im.width / im.height
    box_ratio = width / height
    if ratio > box_ratio:
        w, h = width, width / ratio
    else:
        h, w = height, height * ratio
    return slide.shapes.add_picture(str(path), Inches(left + (width - w) / 2), Inches(top + (height - h) / 2), width=Inches(w), height=Inches(h))


# 01 cover
s = base(1, "From one model to a research stack.", "Tabular baseline. Nine-step LLM fine-tune. One isolated vision lane.")
card(s, "16 years", "HISTORY", 0.7, 2.7, 2.8, 1.5)
card(s, "50 symbols", "NIFTY 50", 3.7, 2.7, 2.8, 1.5)
card(s, "9 steps", "FINE-TUNE + TRAIN", 6.7, 2.7, 2.8, 1.5)
card(s, "3,100", "CHART IMAGES", 9.7, 2.7, 2.9, 1.5)
band(s, "Read the numbers. Read the text. Read the chart.", 0.7, 4.7, 11.9, 0.85, fill=BLACK, color=WHITE, size=16)
text(s, "Your Name  •  Guide  •  Dept  •  Nov 2026", 0.7, 5.9, 11.9, 0.4, 11, color=GRAY)

# 02 baseline
s = base(2, "Baseline still wins.", "Everything below is measured, not hoped.",
         "V2 pipeline: ingest → store → features → learn → decide. No future peek.")
table(s, [
    ["MEASURE", "V2 RESULT", "READING"],
    ["Accuracy", "47.14% vs 47.85%", "majority still ahead"],
    ["AUC / MCC", "0.554 / 0.037", "weak ranking"],
    ["ECE", "0.042", "calibrated"],
    ["Economics", "all buckets negative", "costs beat edge"],
], 0.7, 2.6, 11.9, 3.4, col_widths=[2.8, 3.6, 5.5], size=11)
band(s, "Keep the ledger. Add two lanes. Erase nothing.", 0.7, 6.2, 11.9, 0.45, fill=BLACK, color=WHITE, size=12)

# 03 metrics explained — placed right after the baseline numbers
s = base(3, "What the numbers mean.", "Four tests. Four different questions.",
         "Higher AUC and MCC are better. Lower ECE is better.")
table(s, [
    ["TEST", "QUESTION IT ASKS", "V2", "READING"],
    ["AUC", "Rank UP above not-UP?", "0.554", "barely above random"],
    ["MCC", "Prediction tied to truth?", "0.037", "almost none"],
    ["ECE", "Confidences honest?", "0.042", "about 4 pp gap"],
    ["Economics", "Money left after costs?", "all negative", "costs win"],
], 0.7, 2.6, 11.9, 3.4, col_widths=[2.2, 4.6, 2.2, 2.9], size=10.5)
band(s, "Accuracy can lie. These four cannot.", 0.7, 6.2, 11.9, 0.45, fill=BLACK, color=WHITE, size=12)

# 04 hypothesis
s = base(4, "Add two readers: text and image.", "Numbers alone left signal on the table.")
band(s, "TEXT   →  Fine-tuned LLM reads news and context.", 0.7, 2.8, 11.9, 1.0, fill=WHITE, color=BLACK, size=15)
band(s, "NUMBERS →  LightGBM keeps the tabular edge.", 0.7, 4.0, 11.9, 1.0, fill=LIGHT, color=BLACK, size=15)
band(s, "IMAGE  →  CV reads the candle chart.", 0.7, 5.2, 11.9, 1.0, fill=WHITE, color=BLACK, size=15)
text(s, "Three readers. One gate. One decision.", 0.7, 6.35, 11.9, 0.3, 10, color=GRAY, font=MONO)

# 05 whole architecture — diagram only
s = base(5, "Three inputs. One decision.", "Diagram below — ownership on the next slide.")
box(s, "OHLCV\nNEWS\nCALENDAR", 0.7, 2.7, 2.7, 1.0)
arrow(s, 3.45, 3.0)
box(s, "FEATURES\n136 columns", 3.9, 2.7, 2.4, 1.0)
arrow(s, 6.35, 3.0)
box(s, "LIGHTGBM", 6.8, 2.7, 2.3, 1.0)
arrow(s, 9.15, 3.0)
box(s, "PROBABILITIES", 9.6, 2.7, 3.0, 1.0)
box(s, "LLM LANE\nSTEPS 1–9", 0.7, 4.15, 2.7, 1.0)
arrow(s, 3.45, 4.45)
box(s, "VOTE", 3.9, 4.15, 2.4, 1.0)
box(s, "CV LANE", 6.8, 4.15, 2.3, 1.0)
arrow(s, 9.15, 4.45)
box(s, "PATTERN + DIRECTION", 9.6, 4.15, 3.0, 1.0)
text(s, "↓", 6.0, 5.25, 0.5, 0.4, 20, bold=True, align=PP_ALIGN.CENTER)
box(s, "GATE", 2.7, 5.7, 2.4, 0.8)
arrow(s, 5.15, 5.85)
box(s, "DECISION", 5.6, 5.7, 2.4, 0.8)
arrow(s, 8.05, 5.85)
box(s, "DASHBOARD", 8.5, 5.7, 2.4, 0.8)
text(s, "No future peek. Every row is point-in-time.", 0.7, 6.6, 11.9, 0.3, 10, color=GRAY, font=MONO)

# 06 ownership
s = base(6, "The diagram, explained.", "One decision. Three independent votes.")
table(s, [
    ["LANE", "INPUT", "MODEL", "OUTPUT", "STATE"],
    ["Numbers", "136 features", "LightGBM", "P(UP/FLAT/DOWN)", "Serving"],
    ["Text", "News + context", "Fine-tuned LLM", "Vote + reasoning", "Steps 1–9"],
    ["Image", "224×224 chart", "ResNet18 + heads", "Pattern + direction", "Isolated"],
], 0.7, 2.7, 11.9, 3.0, col_widths=[1.8, 2.4, 2.8, 3.2, 1.7], size=10.5)
band(s, "CV stays isolated. Its vote waits for the gate.", 0.7, 6.05, 11.9, 0.5, fill=BLACK, color=WHITE, size=12)

# 07 roadmap
s = base(7, "Nine steps. 1,000–1,500 iterations each.", "Step 1 is done. The dashboard tracks 2 through 9.",
         "Steps 7–9 are named Validate / Test / Predict — swap in your labels if they differ.")
table(s, [
    ["STEP", "PHASE", "WORK", "ITERATIONS", "STATE"],
    ["1", "Fine-tune", "Base adaptation", "1,000–1,500", "Done"],
    ["2–5", "Fine-tune", "Format · context · corpus · reasoning", "1,000–1,500 each", "Queued"],
    ["6", "Train", "Probe → train on custom dataset", "1,000–1,500", "Next"],
    ["7", "Validate", "Check against holdout", "1,000–1,500", "Planned"],
    ["8", "Test", "Sealed test set", "1,000–1,500", "Planned"],
    ["9", "Predict", "Serve the vote", "1,000–1,500", "Planned"],
], 0.7, 2.6, 11.9, 3.8, col_widths=[1.1, 1.9, 4.7, 2.4, 1.8], size=10)
text(s, "One command runs the stack. Every step resumes.", 0.7, 6.55, 11.9, 0.3, 10, color=GRAY, font=MONO)

# 08 fine-tune steps 2-5
s = base(8, "Four steps. One goal: fit our domain.", "Each step runs 1,000–1,500 iterations.")
table(s, [
    ["STEP", "CHANGE", "EXIT GATE"],
    ["2 · Format", "Prompt structure", "Parses cleanly"],
    ["3 · Context", "Pack news + date", "No truncation"],
    ["4 · Corpus", "NSE domain language", "Matches our events"],
    ["5 · Reasoning", "Vote shape", "Stable votes"],
], 0.7, 2.75, 11.9, 3.3, col_widths=[2.8, 4.6, 4.5], size=11)
band(s, "Iterations are logged. Gates decide promotion.", 0.7, 6.2, 11.9, 0.45, fill=BLACK, color=WHITE, size=12)

# 09 corpus and the four knobs in detail
s = base(9, "Corpus. Format. Context. Reasoning.", "Four knobs. One gate. 1,000–1,500 iterations each.",
         "Corpus = the body of text we read before the exam.")
table(s, [
    ["KNOB", "WHAT IT MEANS", "ITERATIONS", "EXIT GATE"],
    ["Format", "Exact JSON vote contract", "1,000–1,500", "Parses cleanly"],
    ["Context", "News + date + rules packed in", "1,000–1,500", "No truncation"],
    ["Corpus", "~190k NSE stories teach domain words", "1,000–1,500", "Matches our events"],
    ["Reasoning", "Short evidence trail before the vote", "1,000–1,500", "Stable votes"],
], 0.7, 2.6, 11.9, 3.4, col_widths=[2.0, 4.9, 2.4, 2.6], size=10)
band(s, "Corpus = announcements + GDELT + BigQuery + news.", 0.7, 6.25, 11.9, 0.45, fill=BLACK, color=WHITE, size=11)

# 10 training and probe
s = base(10, "Probe first. Train second. Ship last.", "Custom dataset. Target ≈55% accuracy after the gate.")
for i, label in enumerate(["PROBE LLM FORMATS / VERSIONS", "VALIDATE", "TEST", "PREDICT"]):
    left = 0.7 + i * 3.05
    box(s, label, left, 2.9, 2.75, 1.1, size=10)
    if i < 3:
        arrow(s, left + 2.78, 3.15)
card(s, "≈55%", "TARGET AFTER FINE-TUNING — NOT MEASURED", 0.7, 4.5, 5.8, 1.6, value_size=44)
band(s, "Step 6 probes formats first. Then it trains. Then it predicts.", 6.8, 4.5, 5.8, 1.6, fill=BLACK, color=WHITE, size=13)
text(s, "Target is a gate, not a promise.", 0.7, 6.35, 11.9, 0.3, 10, color=GRAY, font=MONO)

# 11 step 6 in detail
s = base(11, "Step 6 in detail.", "Probe. Train. Validate. Test. Predict.", "Target ≈55% after fine-tuning — not measured")
for i, label in enumerate(["PROBE FORMATS / VERSIONS", "TRAIN ON CUSTOM DATA", "VALIDATE", "TEST", "PREDICT"]):
    left = 0.7 + i * 2.46
    box(s, label, left, 2.9, 2.2, 1.1, size=9.5)
    if i < 4:
        arrow(s, left + 2.21, 3.15, width=0.25)
card(s, "≈55%", "TARGET AFTER FINE-TUNING — NOT MEASURED", 0.7, 4.5, 5.8, 1.6, value_size=44)
band(s, "Probe first. Train second. Ship last.", 6.8, 4.5, 5.8, 1.6, fill=BLACK, color=WHITE, size=14)
band(s, "Step 6 is the bridge from fine-tuning to a serving vote.", 0.7, 6.35, 11.9, 0.4, fill=WHITE, color=BLACK, size=11)

# 12 dashboard steps
s = base(12, "Eight steps. One status surface.", "The dashboard shows 2–9 because step 1 is complete.")
table(s, [
    ["DASHBOARD STEPS", "PHASE", "WHY IT IS SHOWN"],
    ["2 · Format", "Fine-tune", "Work in progress"],
    ["3 · Context", "Fine-tune", "Work in progress"],
    ["4 · Corpus", "Fine-tune", "Work in progress"],
    ["5 · Reasoning", "Fine-tune", "Work in progress"],
    ["6 · Train", "Training + probe", "Probe → validate → test → predict"],
    ["7 · Validate", "Gate", "Readiness check"],
    ["8 · Test", "Integrate", "Routes and registration"],
    ["9 · Predict", "Serve", "Drift and ledger"],
], 0.7, 2.5, 11.9, 4.0, col_widths=[3.0, 2.8, 6.1], size=9.5)
text(s, "Progress is visible. No black box.", 0.7, 6.6, 11.9, 0.3, 10, color=GRAY, font=MONO)

# 13 CV why
s = base(13, "The chart is the first signal.", "A trader reads shape before numbers.")
image_fit(s, ASSETS / "chart_input.png", 7.0, 2.5, 5.4, 3.8)
band(s, "Read the shape.", 0.7, 2.9, 5.8, 1.0, fill=WHITE, color=BLACK, size=16)
band(s, "Then read the table.", 0.7, 4.2, 5.8, 1.0, fill=LIGHT, color=BLACK, size=16)
band(s, "Attention makes the read inspectable.", 0.7, 5.4, 5.8, 1.0, fill=BLACK, color=WHITE, size=14)

# 14 CV image pipeline
s = base(14, "60 candles → 224 × 224 pixels.", "Drawn from our own OHLCV parquet. No network at train time.",
         "50,176 pixels per image · grayscale rendering · label uses sessions T+1 to T+5")
table(s, [
    ["STAGE", "DETAIL"],
    ["Source", "data/raw/*.parquet · 50 NSE symbols"],
    ["Window", "60 candles ending at T"],
    ["Render", "mplfinance candles + volume"],
    ["Size", "224 × 224 RGB · 50,176 pixels"],
    ["Labels", "triple barrier · 5 sessions · flat band 1.0"],
    ["Count", "3,100 real + 120 synthetic"],
], 0.7, 2.55, 11.9, 3.8, col_widths=[2.8, 9.1], size=10.5)
band(s, "mplfinance draws candlesticks from OHLCV rows — a chart library for Python.", 0.7, 6.2, 11.9, 0.4, fill=BLACK, color=WHITE, size=11)

# 15 CNN scan diagram only
s = base(15, "How a CNN scans an image.", "Diagram only — explanation on the next slide.")
box(s, "224 × 224 × 3\nPIXELS", 0.7, 2.8, 2.5, 1.0)
arrow(s, 3.25, 3.05)
box(s, "SLIDING\nFILTER", 3.7, 2.8, 2.2, 1.0)
arrow(s, 5.95, 3.05)
box(s, "FEATURE\nMAPS", 6.4, 2.8, 2.2, 1.0)
arrow(s, 8.65, 3.05)
box(s, "POOL + RELU", 9.1, 2.8, 3.5, 1.0)
box(s, "7 × 7 × 512\nMAP", 2.0, 4.5, 3.0, 0.9)
arrow(s, 5.05, 4.75)
box(s, "512-d\nVECTOR", 5.5, 4.5, 3.0, 0.9)
arrow(s, 8.55, 4.75)
box(s, "PATTERN + DIRECTION\nHEADS", 9.0, 4.5, 3.6, 0.9)
text(s, "A filter slides like a window. Each stop becomes one number.", 0.7, 6.35, 11.9, 0.3, 10, color=GRAY, font=MONO)

# 16 scan explained with short bullets
s = base(16, "The scan, explained.", "Short lines. Same voice.")
for i, line in enumerate([
    "Read pixels. Find edges. Find shapes.",
    "Slide the filter. Keep the strongest signals.",
    "Shrink the map. Average into 512 numbers.",
    "Vote on pattern. Vote on direction.",
    "Show the heatmap. Trust the evidence.",
]):
    band(s, line, 0.7, 2.6 + i * 0.5, 11.9, 0.42, fill=WHITE if i % 2 == 0 else LIGHT, color=BLACK, size=12)
table(s, [
    ["PROPERTY", "VALUE"],
    ["Backbone", "ResNet18 · ImageNet · frozen"],
    ["Parameters", "≈11.7M · not updated"],
    ["Feature map", "7 × 7 × 512 → 512-d"],
    ["Context", "60 candles in 224 × 224"],
    ["Explain", "GradCAM on layer4"],
], 0.7, 5.25, 11.9, 1.5, col_widths=[3.0, 8.9], size=9)

# 17 CV architecture — diagram only
s = base(17, "One backbone. Two heads.", "Diagram below — spec on the next slide.")
box(s, "CHART PNG\n224 × 224", 0.7, 2.9, 2.3, 1.0)
arrow(s, 3.05, 3.15)
box(s, "RESNET18\nFROZEN", 3.5, 2.9, 2.4, 1.0)
arrow(s, 5.95, 3.15)
box(s, "512-d\nVECTOR", 6.4, 2.9, 2.0, 1.0)
arrow(s, 8.45, 3.15)
box(s, "PATTERN HEAD\n6 classes", 8.9, 2.45, 3.4, 0.85)
box(s, "DIRECTION HEAD\n3 classes", 8.9, 3.5, 3.4, 0.85)
box(s, "LAYER4 GRADIENTS", 3.5, 4.7, 2.4, 0.9)
arrow(s, 5.95, 4.95)
box(s, "GRADCAM HEATMAP", 6.4, 4.7, 3.2, 0.9)
text(s, "Frozen backbone. Two small heads. One attention map.", 0.7, 6.35, 11.9, 0.3, 10, color=GRAY, font=MONO)

# 18 CV spec
s = base(18, "No tokens. A 60-session window.", "The image is the context window.")
table(s, [
    ["PROPERTY", "VALUE"],
    ["Backbone", "ResNet18 · ImageNet pretrained · frozen"],
    ["Parameters", "≈11.7M · backbone never updated"],
    ["Features", "512-d vector after removing final FC"],
    ["Heads", "6 patterns · 3 directions"],
    ["Context", "60 candles inside 224 × 224 pixels"],
    ["How it sees", "resize → normalize → conv maps → vector → heads"],
    ["Explain", "GradCAM on layer4"],
    ["Fine-tune", "direction head only · class-weighted"],
    ["Chart library", "mplfinance — draws candles from price rows"],
    ["Image helpers", "Pillow + OpenCV — resize and overlay heatmap"],
], 0.7, 2.55, 11.9, 3.9, col_widths=[3.0, 8.9], size=9.5)
band(s, "Easy words: mplfinance turns OHLCV numbers into a candlestick picture.", 0.7, 6.55, 11.9, 0.35, fill=BLACK, color=WHITE, size=10)

# 19 CV results
s = base(19, "Shape is learned. Direction is not.", "Chronological holdout · n = 676",
         "Holdout is optimistic — checkpoint trained before the split fix")
table(s, [
    ["METRIC", "VALUE"],
    ["Pattern accuracy", "95.8%"],
    ["Direction accuracy", "47.2%"],
    ["AUC", "0.564"],
    ["Macro F1", "0.356"],
], 0.7, 2.9, 5.4, 3.0, col_widths=[3.4, 2.0], size=11)
image_fit(s, ASSETS / "gradcam_gray.png", 6.4, 2.7, 3.0, 3.4)
image_fit(s, ASSETS / "confusion_gray.png", 9.6, 2.7, 2.9, 3.4)
text(s, "GRADCAM", 6.4, 6.2, 3.0, 0.25, 9, color=GRAY, font=MONO)
text(s, "CONFUSION MATRIX", 9.6, 6.2, 2.9, 0.25, 9, color=GRAY, font=MONO)

# 20 CV vote after gate
s = base(20, "CV votes after fine-tuning completes.", "Held out until the gate passes.",
         "Isolation holds: CV never enters training features.")
box(s, "LIGHTGBM", 0.7, 3.0, 2.5, 1.0)
arrow(s, 3.25, 3.25)
box(s, "LLM VOTE", 3.7, 3.0, 2.5, 1.0)
arrow(s, 6.25, 3.25)
box(s, "CV VOTE [PENDING]", 6.7, 3.0, 3.2, 1.0, fill=LIGHT)
arrow(s, 9.95, 3.25)
box(s, "GATE", 10.4, 3.0, 2.2, 1.0)
text(s, "↓", 11.2, 4.15, 0.5, 0.4, 20, bold=True, align=PP_ALIGN.CENTER)
box(s, "FINAL DECISION", 8.5, 4.7, 4.1, 1.0)
band(s, "V2 baseline stays the reference. CV never enters training features.", 0.7, 6.2, 11.9, 0.45, fill=BLACK, color=WHITE, size=11)

# 21 status and outcome
s = base(21, "Done. In progress. Next.", "Paper. Poster. Repo.")
table(s, [
    ["STATE", "ITEMS"],
    ["Done", "V2 baseline · CV lane · 9-step plan"],
    ["In progress", "Steps 1–6 · LLM fine-tune"],
    ["Next", "Gate · integrate · monitor · CV vote"],
], 0.7, 2.6, 11.9, 2.7, col_widths=[2.6, 9.3], size=11)
band(s, "Thank you — Questions?", 0.7, 5.7, 11.9, 0.9, fill=BLACK, color=WHITE, size=20)

prs.save(OUT)
print("wrote", OUT, "slides", len(prs.slides))
