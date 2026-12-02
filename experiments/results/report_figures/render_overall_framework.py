"""Render the EndoXAI report figure (requires reportlab, pypdfium2 and Pillow)."""

from math import atan2, cos, sin
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
import pypdfium2 as pdfium


OUTPUT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 516, 572  # PDF points, sized for an IEEE two-column figure.
DPI = 400

INK = "#1E2935"
MUTED = "#4C5D6D"
LINE = "#536A7A"
BORDER = "#B4C1CC"
WHITE = "#FFFFFF"
BLUE = "#244C68"
BLUE_BG = "#EEF4F8"
TEAL = "#205A58"
TEAL_BG = "#EEF6F4"
PLUM = "#534969"
PLUM_BG = "#F4F1F7"
NEUTRAL = "#F5F7F9"

FONT_LOCATIONS = (
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/System/Library/Fonts/Supplemental/Arial.ttf",
     "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
)


def register_fonts():
    for regular, bold in FONT_LOCATIONS:
        if Path(regular).is_file() and Path(bold).is_file():
            pdfmetrics.registerFont(TTFont("Framework", regular))
            pdfmetrics.registerFont(TTFont("FrameworkBold", bold))
            return
    raise RuntimeError("Install Arial or DejaVu Sans to reproduce the figure.")


class Figure:
    def __init__(self, path):
        self.pdf = canvas.Canvas(str(path), pagesize=(WIDTH, HEIGHT), pageCompression=1)
        self.pdf.setTitle("EndoXAI overall framework")
        self.pdf.setSubject("Cross-cohort class-level supervision, controlled evaluation and image-only inference")
        self.pdf.setLineJoin(1)
        self.pdf.setLineCap(1)

    def box(self, x, y, w, h, fill=WHITE, border=BORDER, radius=4):
        self.pdf.setFillColor(HexColor(fill))
        self.pdf.setStrokeColor(HexColor(border or fill))
        self.pdf.setLineWidth(0.65)
        self.pdf.roundRect(x, HEIGHT - y - h, w, h, radius, fill=1, stroke=bool(border))

    def rule(self, x1, y1, x2, y2, color=LINE, weight=0.85):
        self.pdf.setStrokeColor(HexColor(color))
        self.pdf.setLineWidth(weight)
        self.pdf.line(x1, HEIGHT - y1, x2, HEIGHT - y2)

    def arrow(self, *points):
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            self.rule(x1, y1, x2, y2)
        x, y = points[-1]
        px, py = points[-2]
        angle = atan2(y - py, x - px)
        side_a = (x - 5.3 * cos(angle - 0.51), y - 5.3 * sin(angle - 0.51))
        side_b = (x - 5.3 * cos(angle + 0.51), y - 5.3 * sin(angle + 0.51))
        head = self.pdf.beginPath()
        head.moveTo(x, HEIGHT - y)
        head.lineTo(side_a[0], HEIGHT - side_a[1])
        head.lineTo(side_b[0], HEIGHT - side_b[1])
        head.close()
        self.pdf.setFillColor(HexColor(LINE))
        self.pdf.drawPath(head, fill=1, stroke=0)

    def text(self, x, y, value, *, size=9.2, bold=False, color=INK, align="left", limit=None):
        font = "FrameworkBold" if bold else "Framework"
        if limit is not None and pdfmetrics.stringWidth(value, font, size) > limit:
            raise ValueError(f"Label exceeds its allotted width: {value}")
        self.pdf.setFont(font, size)
        self.pdf.setFillColor(HexColor(color))
        write = {"left": self.pdf.drawString, "right": self.pdf.drawRightString,
                 "center": self.pdf.drawCentredString}[align]
        write(x, HEIGHT - y, value)

    def card(self, x, y, w, h, title, *, color=BLUE, fill=BLUE_BG):
        self.box(x, y, w, h)
        self.box(x + 1, y + 1, w - 2, 24, fill, border=None, radius=3)
        self.text(x + 10, y + 16, title, size=10.1, bold=True, color=color, limit=w - 20)

    def save(self):
        self.pdf.showPage()
        self.pdf.save()


def draw_cohorts(f):
    f.card(8, 33, 181, 152, "Imaging cohort · GLENDA v1.5", color=TEAL, fill=TEAL_BG)
    f.text(19, 74, "575 annotated lesion crops", limit=160)
    f.text(19, 87, "15 multilabel crops excluded", limit=160)
    f.text(19, 102, "560 retained crops · 98 case groups", size=9, bold=True, limit=160)
    f.rule(19, 109, 178, 109, color=BORDER, weight=0.55)
    f.text(19, 124, "Peritoneal 455 · Ovarian 54 · DIE 51", size=9, limit=160)
    f.text(19, 144, "RGB crop preprocessing", limit=160)
    f.text(19, 159, "Five case-grouped folds", bold=True, limit=160)

    f.card(201, 33, 307, 152, "Transcriptomic cohort · GSE141549", color=PLUM, fill=PLUM_BG)
    f.rule(339, 66, 339, 174, color=BORDER, weight=0.55)
    f.text(211, 74, "Transcriptomic analysis", size=9.4, bold=True, color=PLUM, limit=120)
    f.text(211, 91, "Participant-matched", limit=120)
    f.text(211, 103, "differential expression analysis", size=8.5, limit=124)
    f.text(211, 121, "Same-platform sensitivity", limit=120)
    f.text(211, 133, "analysis", limit=120)
    f.text(211, 151, "Functional enrichment", limit=120)

    f.text(349, 74, "Pathway target construction", size=9.4, bold=True, color=PLUM, limit=150)
    f.text(349, 88, "Selection of five representative", size=8.7, limit=150)
    f.text(349, 99, "Reactome pathways", size=8.7, limit=150)
    f.text(349, 113, "Rank-based pathway scoring", bold=True, limit=150)
    f.text(349, 124, "191 lesion samples · 18,393 Ensembl genes", size=7.5, limit=150)
    f.text(349, 139, "Participant-level aggregation", limit=150)
    f.text(349, 152, "Class-balanced standardization", limit=150)
    f.text(349, 169, "Class-level biological targets", bold=True, limit=150)


def draw_integration(f):
    f.card(8, 207, 500, 73, "Class-level integration")
    f.text(19, 245, "Independent cohorts · No patient-level matching", bold=True, limit=245)
    f.text(19, 261, "Peritoneal and ovarian correspond by class. DIE maps to Deep.", size=8.5, limit=243)
    f.rule(265, 235, 265, 271, color=BORDER, weight=0.55)
    f.text(276, 245, "3 × 5 target matrix per auxiliary configuration", bold=True, limit=222)
    f.text(276, 258, "Rows: Peritoneal, Ovarian, Deep", limit=222)
    f.text(276, 271, "Columns for C: five Reactome pathways", limit=222)


def draw_configurations(f):
    f.card(8, 302, 167, 132, "Experimental configurations")
    f.text(19, 339, "Variant", size=8.4, bold=True, color=MUTED)
    f.text(164, 339, "Runs", size=8.4, bold=True, color=MUTED, align="right")
    for idx, (label, runs) in enumerate((
        ("A_gpu · Image-only baseline", 3),
        ("C · True targets", 3),
        ("D1 · Class permutation", 3),
        ("D2 · Class permutation", 3),
        ("Random Class · Synthetic targets", 9),
        ("Random Membership", 9),
    )):
        y = 353 + 13 * idx
        if idx % 2 == 0:
            f.box(16, y - 9.1, 151, 12, NEUTRAL, border=None, radius=0)
        f.text(19, y, label, size=8.7, limit=134)
        f.text(164, y, str(runs), size=8.7, bold=True, align="right")


def draw_training(f):
    f.card(196, 302, 312, 132, "Model architecture and training")
    f.box(215, 333, 274, 25, BLUE_BG)
    f.text(352, 344, "ImageNet-pretrained ResNet-18", bold=True, align="center", limit=260)
    f.text(352, 355, "Shared 512-dimensional feature representation", size=8.5, align="center", limit=260)

    f.box(205, 367, 140, 20)
    f.box(359, 367, 140, 20)
    f.text(275, 375.5, "Classification head", size=8.7, bold=True, align="center", limit=132)
    f.text(275, 384.5, "512 → 3", size=8.3, align="center", limit=132)
    f.text(429, 375.5, "Auxiliary regression head", size=8.7, bold=True, align="center", limit=132)
    f.text(429, 384.5, "512 → 5", size=8.3, align="center", limit=132)
    f.rule(352, 358, 352, 362)
    f.rule(275, 362, 429, 362)
    f.arrow((275, 362), (275, 367))
    f.arrow((429, 362), (429, 367))

    f.box(205, 396, 294, 31, BLUE_BG)
    f.arrow((275, 387), (275, 396))
    f.arrow((429, 387), (429, 396))
    f.text(352, 406, "Weighted CE + λ × MSE", bold=True, align="center", limit=282)
    f.text(352, 415, "λ = 0 for A_gpu (skips MSE) · λ = 0.1 for auxiliary variants",
           size=8.1, align="center", limit=282)
    f.text(352, 424, "A_gpu and C use the same two-head architecture.", size=7.75, align="center", limit=282)


def draw_outputs(f):
    f.card(8, 459, 244, 104, "Experimental evaluation", color=BLUE, fill=BLUE_BG)
    f.text(19, 499, "30 runs · 150 fold evaluations · 3,000 fold-epochs", size=9, bold=True, limit=222)
    f.text(19, 514, "Training seeds: 42, 43, 44 · Control seeds: 11, 22, 33", size=8.6, limit=222)
    f.text(19, 529, "Out-of-fold metrics · Paired case-cluster bootstrap", size=8.8, limit=222)
    f.text(19, 544, "Primary endpoints: Macro AUROC and DIE AP", bold=True, limit=222)

    f.card(264, 459, 244, 104, "Image-only inference and research prototype", color=TEAL, fill=TEAL_BG)
    f.text(275, 496, "A_gpu and C · Lesion classification", bold=True, limit=222)
    f.text(275, 508, "Comparative Grad-CAM", limit=222)
    f.text(275, 519, "Class-level biological reference profiles", limit=222)
    f.text(275, 530, "C only: exploratory auxiliary regression outputs", limit=222)
    f.text(275, 541, "No patient-specific pathway activity validation", size=8.4, color=MUTED, limit=222)
    f.text(275, 553, "Research results dashboard (frozen evaluation)", limit=222)


def main():
    register_fonts()
    pdf_path = OUTPUT / "overall_framework.pdf"
    f = Figure(pdf_path)
    f.pdf.setFillColor(HexColor(WHITE))
    f.pdf.rect(0, 0, WIDTH, HEIGHT, fill=1, stroke=0)
    f.text(8, 20, "EndoXAI overall framework", size=16, bold=True, color=BLUE)

    draw_cohorts(f)
    draw_integration(f)
    draw_configurations(f)
    draw_training(f)
    draw_outputs(f)

    f.arrow((99, 185), (99, 207))
    f.arrow((425, 185), (425, 207))
    f.arrow((352, 280), (352, 302))
    f.text(344, 294, "Images and class labels", size=8.2, align="right", color=MUTED)
    f.text(360, 294, "Auxiliary targets · Training only", size=8.2, color=MUTED, limit=148)
    f.arrow((175, 370), (196, 370))

    f.arrow((240, 434), (240, 444), (130, 444), (130, 459))
    f.text(122, 448, "Held-out predictions", size=8.2, color=MUTED, align="right")
    f.arrow((386, 434), (386, 459))
    f.text(394, 449, "A_gpu and C checkpoints", size=8.2, color=MUTED, limit=114)
    f.save()

    document = pdfium.PdfDocument(pdf_path)
    page = document[0]
    bitmap = page.render(scale=DPI / 72)
    bitmap.to_pil().convert("RGB").save(OUTPUT / "overall_framework.png", dpi=(DPI, DPI))
    bitmap.close()
    page.close()
    document.close()


if __name__ == "__main__":
    main()
