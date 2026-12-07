"""Generate a deliberately complex test PDF that exercises every extraction path.

Pages are engineered to trigger each classification decision:
  1. Dense digital text + a real table   -> NORMAL (Docling text extraction)
  2. Degraded full-page image with text  -> OCR_RETRY  (Docling OCR should
     struggle: low contrast + noise + rotation; the VLM fallback should read it)
  3. Chart image with almost no words    -> VISION_REVIEW (VLM describes it)
  4. Nearly blank page, tiny footer      -> MANUAL_REVIEW (no text, no image)
  5. Digital text + embedded picture     -> NORMAL (mixed content)

Usage:
    .venv/Scripts/python.exe test_assets/make_complex_pdf.py
Outputs test_assets/complex_test.pdf
"""

import os
import random
from pathlib import Path

import fitz  # pymupdf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).parent / "complex_test.pdf"
A4_150 = (1240, 1754)  # A4 @ 150 dpi for image pages

WIN_FONTS = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"


def font(name: str, size: int):
    path = WIN_FONTS / name
    if path.exists():
        return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


# ---------------------------------------------------------------- page 2 ---
def make_hard_ocr_page() -> Image.Image:
    """Genuinely hostile to small OCR engines but still human/VLM-readable.

    RapidOCR read the previous version perfectly (358 chars), so this one
    stacks degradations real damaged scans have:
      - dark busy diagonal-striped background (kills binarization)
      - text drawn as OUTLINE strokes only (no solid glyphs to blob-detect)
      - per-line random vertical jitter and rotation (no clean baselines)
      - heavy noise + blur on top
    """
    img = Image.new("RGB", A4_150, (30, 32, 38))  # dark background
    draw = ImageDraw.Draw(img)
    # busy diagonal stripes behind everything
    for offset in range(-A4_150[1], A4_150[0], 26):
        draw.line(
            [(offset, 0), (offset + A4_150[1], A4_150[1])],
            fill=(58, 62, 72), width=9,
        )

    serif_outline = font("timesbd.ttf", 40)
    lines = [
        "INTERNAL MEMORANDUM - CONFIDENTIAL",
        "From: J. Okafor, Regional Director",
        "Subject: Q3 warehouse inventory variance",
        "",
        "Net shortfall of 412 units was traced to",
        "mis-scanned pallets at Dock 7 between the",
        "2nd and 9th of September. Corrective",
        "inventory recount scheduled for October.",
        "Escalation threshold raised to 5% thereafter.",
    ]
    rng = random.Random(7)
    y = 150
    for line in lines:
        if line:
            x = 80 + rng.randint(-30, 30)
            # outline-only text: stroke, not fill - defeats blob-based OCR
            draw.text((x, y), line, fill=(15, 15, 18), font=serif_outline,
                      stroke_width=2, stroke_fill=(198, 198, 200))
        y += 64

    # faint stamp
    draw.text((480, 120), "COPY 2", fill=(90, 40, 40), font=font("arialbd.ttf", 60))

    img = img.filter(ImageFilter.GaussianBlur(1.1))
    px = img.load()
    for _ in range(220000):
        x, yy = rng.randrange(img.width), rng.randrange(img.height)
        r, g, b = px[x, yy]
        d = rng.randint(-38, 38)
        px[x, yy] = (max(0, min(255, r + d)), max(0, min(255, g + d)), max(0, min(255, b + d)))
    return img.rotate(2.2, expand=False, fillcolor=(30, 32, 38))


# ---------------------------------------------------------------- page 3 ---
def make_chart_page() -> Image.Image:
    """A bar chart with almost no readable words -> vision description path."""
    img = Image.new("RGB", A4_150, "white")
    draw = ImageDraw.Draw(img)
    title = font("arialbd.ttf", 44)
    small = font("arial.ttf", 26)

    draw.text((300, 120), "Regional Sales", fill="black", font=title)

    bars = [("N", 620), ("S", 410), ("E", 780), ("W", 300)]
    x = 220
    for label, value in bars:
        draw.rectangle([x, 1450 - value, x + 160, 1450], fill=(60, 110, 200))
        draw.text((x + 60, 1470), label, fill="black", font=small)
        x += 220
    draw.line([180, 1450, 1100, 1450], fill="black", width=4)  # axis
    return img


# ---------------------------------------------------------------- page 5 ---
def make_gradient_picture() -> Image.Image:
    img = Image.new("RGB", (700, 500))
    px = img.load()
    for y in range(500):
        for x in range(700):
            px[x, y] = (x // 3, 120 + y // 6, 220 - x // 6)
    return img


# ---------------------------------------------------------------- page 6 ---
def _cloud_logo(draw, x, y, s, fill):
    """Small cloud-service logo (three puffs)."""
    for dx, dy, r in [(-s // 2, 0, s // 2), (0, -s // 3, s // 2), (s // 2, 0, s // 2)]:
        draw.ellipse([x + dx - r, y + dy - r, x + dx + r, y + dy + r], fill=fill)


def _db_logo(draw, x, y, s, fill):
    """Database cylinder logo."""
    draw.ellipse([x - s, y - s // 2, x + s, y + s // 2], fill=fill)
    draw.rectangle([x - s, y, x + s, y + s * 2], fill=fill)
    draw.ellipse([x - s, y + s * 2 - s // 2, x + s, y + s * 2 + s // 2], fill=fill)


def _lock_logo(draw, x, y, s, fill):
    """Padlock logo."""
    draw.rectangle([x - s // 2, y, x + s // 2, y + s], fill=fill)
    draw.arc([x - s // 2, y - s, x + s // 2, y + s // 4], 180, 360, fill=fill, width=s // 3)


def _gear_logo(draw, x, y, s, fill):
    """Cog/gear logo."""
    import math
    for i in range(8):
        a = i * math.pi / 4
        draw.ellipse(
            [x + s * math.cos(a) - s // 4, y + s * math.sin(a) - s // 4,
             x + s * math.cos(a) + s // 4, y + s * math.sin(a) + s // 4],
            fill=fill,
        )
    draw.ellipse([x - s, y - s, x + s, y + s], fill=fill)
    draw.ellipse([x - s // 3, y - s // 3, x + s // 3, y + s // 3], fill=(255, 255, 255))


def _arrow(draw, x1, y1, x2, y2, color=(40, 40, 40), width=5):
    """Arrow with a solid head."""
    draw.line([x1, y1, x2, y2], fill=color, width=width)
    import math
    angle = math.atan2(y2 - y1, x2 - x1)
    head = 18
    for da in (2.6, -2.6):
        draw.line(
            [x2, y2, x2 + head * math.cos(angle + da), y2 + head * math.sin(angle + da)],
            fill=color, width=width,
        )


def make_architecture_page() -> Image.Image:
    """Dense system-architecture diagram: logos, symbols and arrows, no prose.

    Everything a VLM should describe (topology, components, direction of
    flow) is non-textual, so vision_review triggers on content, not noise.
    """
    W, H = A4_150
    img = Image.new("RGB", (W, H), (246, 247, 250))
    draw = ImageDraw.Draw(img)

    blue, green, orange, purple, gray = (52, 110, 198), (56, 158, 96), (226, 132, 40), (128, 84, 190), (110, 118, 130)

    # --- top band: client layer ------------------------------------------
    draw.rounded_rectangle([80, 90, W - 80, 260], 18, outline=gray, width=3)
    small = font("arialbd.ttf", 22)
    draw.text((100, 100), "CLIENTS", fill=gray, font=small)
    for i, color in enumerate([blue, green, orange]):
        bx = 160 + i * 330
        draw.rounded_rectangle([bx, 140, bx + 240, 230], 12, fill=color)
        _cloud_logo(draw, bx + 120, 185, 30, (255, 255, 255))

    # --- middle band: gateway + services ----------------------------------
    draw.rounded_rectangle([80, 330, W - 80, 640], 18, outline=gray, width=3)
    draw.text((100, 340), "EDGE", fill=gray, font=small)

    # API gateway node with lock logo
    draw.rounded_rectangle([440, 380, 800, 470], 12, fill=(70, 78, 92))
    _lock_logo(draw, 470, 400, 34, (240, 240, 240))

    # three service nodes with logos
    for i, (color, logo) in enumerate([(blue, _gear_logo), (green, _db_logo), (purple, _db_logo)]):
        bx = 120 + i * 330
        draw.rounded_rectangle([bx, 540, bx + 240, 620], 12, fill=color)
        logo(draw, bx + 120, 570, 24, (255, 255, 255))

    # arrows clients -> gateway -> services
    _arrow(draw, 400, 260, 560, 380)          # clients -> gateway
    _arrow(draw, 620, 470, 360, 540)          # gateway -> svc1
    _arrow(draw, 620, 470, 690, 540)          # gateway -> svc2
    _arrow(draw, 620, 470, 1020, 540)         # gateway -> svc3

    # --- bottom band: storage + queue --------------------------------------
    draw.rounded_rectangle([80, 710, W - 80, 1020], 18, outline=gray, width=3)
    draw.text((100, 720), "DATA", fill=gray, font=small)

    draw.rounded_rectangle([120, 780, 400, 880], 12, fill=(70, 78, 92))
    _db_logo(draw, 260, 820, 40, (120, 200, 140))
    draw.rounded_rectangle([480, 780, 760, 880], 12, fill=(226, 132, 40))
    _gear_logo(draw, 620, 820, 34, (255, 255, 255))
    draw.rounded_rectangle([840, 780, 1120, 880], 12, fill=(52, 110, 198))
    _cloud_logo(draw, 980, 825, 36, (255, 255, 255))

    # svc -> storage arrows + a bidirectional pair
    _arrow(draw, 240, 620, 260, 780)
    _arrow(draw, 690, 620, 620, 780)
    _arrow(draw, 1040, 620, 980, 780)
    _arrow(draw, 400, 830, 480, 830)
    _arrow(draw, 760, 830, 840, 830)

    # --- legend -------------------------------------------------------------
    draw.rounded_rectangle([80, 1080, 700, 1200], 12, outline=(180, 184, 192), width=2)
    _db_logo(draw, 130, 1110, 18, (120, 200, 140))
    draw.text((170, 1100), "database", fill=(60, 60, 60), font=font("arial.ttf", 20))
    _cloud_logo(draw, 130, 1160, 16, blue)
    draw.text((170, 1148), "service", fill=(60, 60, 60), font=font("arial.ttf", 20))
    _arrow(draw, 340, 1150, 420, 1150, width=4)
    draw.text((440, 1140), "sync flow", fill=(60, 60, 60), font=font("arial.ttf", 20))
    _arrow(draw, 340, 1180, 420, 1180, color=(150, 150, 150), width=4)
    draw.text((440, 1170), "async flow", fill=(60, 60, 60), font=font("arial.ttf", 20))

    return img


def make_flowchart_page() -> Image.Image:
    """Flowchart: decision diamonds, terminator pills, loop-back arrows."""
    W, H = A4_150
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    blue, green, orange, red = (52, 110, 198), (56, 158, 96), (226, 132, 40), (200, 70, 70)

    # terminator (start)
    draw.rounded_rectangle([480, 90, 760, 160], 35, fill=green)
    draw.text((585, 112), "UPLOAD", fill="white", font=font("arialbd.ttf", 24))
    _arrow(draw, 620, 160, 620, 230)

    # process: validate
    draw.rounded_rectangle([480, 230, 760, 310], 8, outline=blue, width=4)
    draw.text((565, 258), "SCAN", fill=blue, font=font("arialbd.ttf", 24))
    _arrow(draw, 620, 310, 620, 390)

    # decision 1: clean?
    draw.polygon([(620, 390), (820, 480), (620, 570), (420, 480)], outline=orange, width=5)
    draw.text((580, 465), "CLEAN", fill=orange, font=font("arialbd.ttf", 22))
    # no -> quarantine (right)
    _arrow(draw, 820, 480, 1080, 480, color=red)
    draw.rounded_rectangle([1080, 440, 1320, 520], 8, fill=red)
    _lock_logo(draw, 1200, 460, 22, (255, 255, 255))
    # yes -> down
    _arrow(draw, 620, 570, 620, 650)
    draw.text((640, 590), "Y", fill=orange, font=font("arialbd.ttf", 20))
    draw.text((840, 440), "N", fill=red, font=font("arialbd.ttf", 20))

    # process: chunk
    draw.rounded_rectangle([480, 650, 760, 730], 8, outline=blue, width=4)
    draw.text((580, 678), "EMBED", fill=blue, font=font("arialbd.ttf", 24))
    _arrow(draw, 620, 730, 620, 810)

    # decision 2: indexed?
    draw.polygon([(620, 810), (820, 900), (620, 990), (420, 900)], outline=orange, width=5)
    draw.text((575, 885), "READY", fill=orange, font=font("arialbd.ttf", 22))
    # no -> loop back to embed (left side)
    draw.line([420, 900, 220, 900], fill=orange, width=5)
    draw.line([220, 900, 220, 690], fill=orange, width=5)
    _arrow(draw, 220, 690, 480, 690, color=orange)
    # yes -> down
    _arrow(draw, 620, 990, 620, 1070)
    draw.text((640, 1010), "Y", fill=orange, font=font("arialbd.ttf", 20))

    # terminator (done)
    draw.rounded_rectangle([480, 1070, 760, 1140], 35, fill=blue)
    draw.text((595, 1092), "INDEXED", fill="white", font=font("arialbd.ttf", 24))

    return img


# ------------------------------------------------------------- page 10 -----
def _signature_scribble(draw, x, y, w, color=(25, 25, 30)):
    """Random smooth signature-like scribble (bezier chain)."""
    import random as _r
    rng = _r.Random(11)
    points = [(x + i * w // 8, y + rng.randint(-16, 16)) for i in range(9)]
    for i in range(len(points) - 1):
        x1, y1 = points[i]
        x2, y2 = points[i + 1]
        cx = (x1 + x2) / 2 + rng.randint(-14, 14)
        cy = (y1 + y2) / 2 + rng.randint(-14, 14)
        draw.line([x1, y1, cx, cy, x2, y2], fill=color, width=4)
    # flourish
    draw.arc([x + w - 40, y - 24, x + w + 40, y + 40], 180, 60, fill=color, width=4)


def make_cheque_page() -> Image.Image:
    """Handwritten cheque engineered to starve OCR below the 40-char threshold.

    Real cheques carry almost no printed words - and any that exist get read
    by RapidOCR. So this page has: a geometric bank logo (no wordmark), date
    digits in boxes, a SHORT cursive payee, a numeric amount, an intentionally
    scrawled-out amount-in-words (genuine cheque practice: illegible scrawl),
    a signature and a MICR symbol band. Probe-verified total OCR yield < 40
    chars, which forces PageClassifier -> OCR_RETRY -> Nebius VLM.
    """
    W, H = A4_150
    img = Image.new("RGB", (W, H), (232, 233, 228))
    draw = ImageDraw.Draw(img)

    # cheque body
    draw.rounded_rectangle((120, 400, W - 120, 900), 20,
                           fill=(252, 252, 248), outline=(90, 90, 90), width=4)

    script = font("segoesc.ttf", 56)        # Segoe Script = real cursive
    mono = font("consola.ttf", 36)

    # bank logo: pure geometry, zero letters
    draw.polygon([(W - 300, 440), (W - 180, 440), (W - 240, 520)], fill=(160, 30, 30))
    draw.polygon([(W - 340, 490), (W - 220, 490), (W - 280, 560)], fill=(60, 60, 140))

    # date in boxes - digits only (OCR reads these: ~10 chars)
    for i in range(3):
        x0 = 220 + i * 130
        draw.rectangle([x0, 430, x0 + 110, 490], outline=(120, 120, 120), width=2)
    draw.text((230, 438), "03", fill=(30, 30, 90), font=mono)
    draw.text((360, 438), "09", fill=(30, 30, 90), font=mono)
    draw.text((490, 438), "2026", fill=(30, 30, 90), font=mono)

    # payee: SHORT cursive (OCR gets a few chars at best)
    draw.line([160, 650, 1050, 650], fill=(90, 90, 90), width=3)
    draw.text((240, 575), "K. Soni", fill=(25, 35, 110), font=script)

    # amount in words: SCRAWLED OUT deliberately (real-world illegible scrawl,
    # replaced with a strike-through and rewrite elsewhere on the cheque)
    draw.line([160, 790, 1050, 790], fill=(90, 90, 90), width=3)
    words = font("segoesc.ttf", 44)
    draw.text((290, 715), "Forty five", fill=(25, 35, 110), font=words)
    # strike-through the rest and scrawl over it
    draw.line([620, 742, 1040, 742], fill=(40, 40, 40), width=5)
    import random as _r
    rng = _r.Random(3)
    for i in range(10):
        x0 = 620 + i * 42
        draw.line([x0, 720 + rng.randint(-8, 8), x0 + 40, 750 + rng.randint(-8, 8)],
                  fill=(60, 60, 90), width=3)

    # numeric amount box (OCR reads: ~8 chars)
    draw.rectangle([W - 480, 820, W - 160, 890], outline=(120, 120, 120), width=3)
    draw.text((W - 465, 833), "45,600/-", fill=(25, 35, 110), font=mono)

    # memo line: scrawled squiggle only (no words)
    draw.line([160, 862, 560, 862], fill=(90, 90, 90), width=2)
    rng = _r.Random(9)
    pts = [(170 + i * 45, 845 + rng.randint(-10, 10)) for i in range(9)]
    for i in range(len(pts) - 1):
        draw.line([pts[i], pts[i + 1]], fill=(25, 35, 110), width=3)

    # signature
    _signature_scribble(draw, W - 740, 848, 460)

    # MICR symbol band INSIDE the cheque, bottom-left (digits + symbols only)
    draw.rectangle([140, 930, 620, 985], fill=(250, 250, 250))
    micr = font("consola.ttf", 40)
    draw.text((155, 932), "⑈4560⑈ 10041⑆ 8842", fill=(40, 40, 40), font=micr)

    # guilloche background arcs
    for i in range(12):
        yy = 470 + i * 38
        draw.arc([100, yy - 200, W - 100, yy + 200], 200, 340,
                 fill=(238, 239, 235), width=2)

    return img
LEDGER_ROWS = [
    # txn_id, date, vendor, category, debit, credit, balance
    ("TX-10041", "2026-09-02", "Meridian Office Supplies", "Operations", "1,240.00", "", "48,120.55"),
    ("TX-10042", "2026-09-03", "Northwind Logistics", "Freight", "3,180.00", "", "44,940.55"),
    ("TX-10043", "2026-09-04", "Client: Vertex Labs", "Revenue", "", "18,900.00", "63,840.55"),
    ("TX-10044", "2026-09-05", "Halcyon Cloud Services", "Infrastructure", "7,420.00", "", "56,420.55"),
    ("TX-10045", "2026-09-08", "Beacon Legal Group", "Professional", "2,050.00", "", "54,370.55"),
    ("TX-10046", "2026-09-09", "Cobalt Marketing", "Marketing", "5,610.00", "", "48,760.55"),
    ("TX-10047", "2026-09-10", "Client: Aurora Systems", "Revenue", "", "24,300.00", "73,060.55"),
    ("TX-10048", "2026-09-11", "Pinnacle Facilities", "Operations", "980.00", "", "72,080.55"),
    ("TX-10049", "2026-09-12", "Quantum Hardware Co", "Equipment", "12,640.00", "", "59,440.55"),
    ("TX-10050", "2026-09-15", "Sterling Insurance", "Professional", "3,320.00", "", "56,120.55"),
    ("TX-10051", "2026-09-16", "Client: Nimbus Retail", "Revenue", "", "9,750.00", "65,870.55"),
    ("TX-10052", "2026-09-17", "Orchid Catering", "Events", "4,180.00", "", "61,690.55"),
    ("TX-10053", "2026-09-18", "Redwood Staffing", "Personnel", "8,900.00", "", "52,790.55"),
    ("TX-10054", "2026-09-19", "Client: Falcon Dynamics", "Revenue", "", "15,200.00", "67,990.55"),
    ("TX-10055", "2026-09-22", "Ironclad Security", "Infrastructure", "6,240.00", "", "61,750.55"),
    ("TX-10056", "2026-09-23", "Summit Travel", "Travel", "2,760.00", "", "58,990.55"),
    ("TX-10057", "2026-09-24", "Client: Harbor Freight Asia", "Revenue", "", "31,410.00", "90,400.55"),
    ("TX-10058", "2026-09-25", "Juniper Software Licensing", "Infrastructure", "11,050.00", "", "79,350.55"),
    ("TX-10059", "2026-09-26", "Atlas Training Institute", "Personnel", "3,940.00", "", "75,410.55"),
    ("TX-10060", "2026-09-29", "Client: Zephyr Media", "Revenue", "", "7,830.00", "83,240.55"),
]

LEDGER_HEADERS = ["Txn ID", "Date", "Vendor", "Category", "Debit", "Credit", "Balance"]


def draw_ledger_page(page, rows, *, with_header: bool, with_totals: bool, page_no: int, continuing: bool) -> None:
    """Render a slice of LEDGER_ROWS as a real vector-text table in the PDF."""
    rect = fitz.Rect(50, 40, 545, 800)
    top = rect.y0 + 30
    if with_header:
        page.insert_textbox(
            fitz.Rect(50, 40, 545, 80),
            f"Q3 General Ledger - Account 10100 (page {page_no})",
            fontsize=14, fontname="hebo",
        )
        top += 30
    if continuing:
        page.insert_textbox(
            fitz.Rect(50, 40, 545, 62),
            f"Q3 General Ledger - continued (page {page_no})",
            fontsize=14, fontname="hebo",
        )

    # header row with column x-positions (left-aligned cols + right-aligned
    # money columns whose x is the RIGHT edge of the column)
    cols_left = [60, 130, 200, 370]           # Txn ID, Date, Vendor, Category
    cols_right = {4: 455, 5: 520, 6: 590}     # Debit, Credit, Balance (right-aligned)
    header_y = top
    for c, label in enumerate(LEDGER_HEADERS):
        if c in cols_right:
            w = fitz.get_text_length(label, fontname="hebo", fontsize=9)
            page.insert_text(fitz.Point(cols_right[c] - w, header_y), label,
                             fontsize=9, fontname="hebo")
        else:
            page.insert_text(fitz.Point(cols_left[c], header_y), label,
                             fontsize=9, fontname="hebo")
    page.draw_line(fitz.Point(50, header_y + 5), fitz.Point(600, header_y + 5), width=1)

    y = header_y + 20
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            if c in cols_right:
                if cell:
                    w = fitz.get_text_length(cell, fontname="helv", fontsize=9)
                    page.insert_text(fitz.Point(cols_right[c] - w, y), cell,
                                     fontsize=9, fontname="helv")
            else:
                page.insert_text(fitz.Point(cols_left[c], y), cell,
                                 fontsize=9, fontname="helv")
        # zebra striping line
        if r % 2 == 0:
            page.draw_rect(fitz.Rect(50, y - 9, 600, y + 3), color=None, fill=(0.94, 0.95, 0.97))
        y += 18

    page.draw_line(fitz.Point(50, y - 12), fitz.Point(600, y - 12), width=1)

    if with_totals:
        page.insert_text(fitz.Point(60, y + 16), "TOTALS", fontsize=10, fontname="hebo")
        total_debit = "54,470.00"
        total_credit = "107,390.00"
        for value, right_edge in ((total_debit, cols_right[4]), (total_credit, cols_right[5])):
            w = fitz.get_text_length(value, fontname="hebo", fontsize=10)
            page.insert_text(fitz.Point(right_edge - w, y + 16), value,
                             fontsize=10, fontname="hebo")

    # footer continuation hint
    page.insert_text(fitz.Point(500, 820), f"p.{page_no}", fontsize=6)


def main() -> None:
    doc = fitz.open()

    # -- Page 1: rich digital text + real table (NORMAL path) ---------------
    page = doc.new_page(width=595, height=842)  # A4 points
    page.insert_textbox(
        fitz.Rect(50, 40, 545, 90),
        "DocuSama Extraction Test Document", fontsize=20, fontname="hebo",
    )
    page.insert_textbox(
        fitz.Rect(50, 100, 545, 330),
        "This first page contains dense selectable text so the primary "
        "Docling parser handles it without OCR or vision fallbacks. "
        "It includes multiple paragraphs, varied vocabulary and enough "
        "characters to comfortably exceed every classifier threshold.\n\n"
        "Retrieval systems depend on clean digital text: search quality "
        "drops sharply when extraction is noisy. This paragraph mimics a "
        "typical report section, with domain terms like vector index, "
        "cosine similarity, tenant isolation and ingestion pipeline.",
        fontsize=11,
    )
    # A real text table
    table = [
        ["Region", "Revenue", "Growth"],
        ["North", "1,240,000", "+8.2%"],
        ["South", "860,000", "-1.4%"],
        ["East", "1,530,000", "+12.7%"],
        ["West", "640,000", "+0.9%"],
    ]
    top = 360
    for r, row in enumerate(table):
        y = top + r * 24
        for c, cell in enumerate(row):
            page.insert_text(
                fitz.Point(60 + c * 150, y), cell, fontsize=10,
                fontname="hebo" if r == 0 else "helv",
            )
        page.draw_line(fitz.Point(50, y + 6), fitz.Point(500, y + 6))

    # -- Page 2: hostile OCR image ------------------------------------------
    page = doc.new_page(width=595, height=842)
    p2 = make_hard_ocr_page()
    p2.save(str(OUT.parent / "_p2.png"))
    page.insert_image(fitz.Rect(0, 0, 595, 842), filename=str(OUT.parent / "_p2.png"))

    # -- Page 3: chart, vision description ----------------------------------
    page = doc.new_page(width=595, height=842)
    p3 = make_chart_page()
    p3.save(str(OUT.parent / "_p3.png"))
    page.insert_image(fitz.Rect(0, 0, 595, 842), filename=str(OUT.parent / "_p3.png"))

    # -- Page 4: nearly blank -> manual review -------------------------------
    page = doc.new_page(width=595, height=842)
    page.insert_text(fitz.Point(520, 820), "p.4", fontsize=6)

    # -- Page 5: digital text + embedded picture -----------------------------
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(
        fitz.Rect(50, 60, 545, 200),
        "Mixed content page: the paragraph below is selectable text, "
        "while the illustration on the right is a raster image. This "
        "exercises element grouping across media types within one page.",
        fontsize=11,
    )
    p5 = make_gradient_picture()
    p5.save(str(OUT.parent / "_p5.png"))
    page.insert_image(fitz.Rect(50, 240, 400, 640), filename=str(OUT.parent / "_p5.png"))

    # -- Page 6: dense architecture diagram (logos/symbols, almost no text) --
    page = doc.new_page(width=595, height=842)
    p6 = make_architecture_page()
    p6.save(str(OUT.parent / "_p6.png"))
    page.insert_image(fitz.Rect(0, 0, 595, 842), filename=str(OUT.parent / "_p6.png"))

    # -- Page 7: flowchart with decision diamonds ----------------------------
    page = doc.new_page(width=595, height=842)
    p7 = make_flowchart_page()
    p7.save(str(OUT.parent / "_p7.png"))
    page.insert_image(fitz.Rect(0, 0, 595, 842), filename=str(OUT.parent / "_p7.png"))

    # -- Pages 8+9: one table split across a page boundary -------------------
    # -- Pages 8+9: one table split across a page boundary -------------------
    # 20 real vector-text rows: 11 on page 8, the remaining 9 + totals on
    # page 9 with a "continued" heading. Tests cross-page table merging.
    page8 = doc.new_page(width=595, height=842)
    draw_ledger_page(page8, LEDGER_ROWS[:11], with_header=True, with_totals=False, page_no=8, continuing=False)
    page9 = doc.new_page(width=595, height=842)
    draw_ledger_page(page9, LEDGER_ROWS[11:], with_header=False, with_totals=True, page_no=9, continuing=True)

    # -- Page 10: handwritten cheque (sure-shot OCR failure) -----------------
    page = doc.new_page(width=595, height=842)
    p10 = make_cheque_page()
    p10.save(str(OUT.parent / "_p10.png"))
    page.insert_image(fitz.Rect(0, 0, 595, 842), filename=str(OUT.parent / "_p10.png"))

    doc.save(str(OUT))
    for tmp in ("_p2.png", "_p3.png", "_p5.png", "_p6.png", "_p7.png", "_p10.png"):
        (OUT.parent / tmp).unlink(missing_ok=True)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(doc)} pages)")


if __name__ == "__main__":
    main()
