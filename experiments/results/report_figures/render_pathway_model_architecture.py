"""Render the standalone architecture figure with ReportLab and PDFium."""

from pathlib import Path

import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas

from render_overall_framework import (
    BLUE, BLUE_BG, BORDER, INK, LINE, PLUM, PLUM_BG, TEAL, TEAL_BG, WHITE,
    register_fonts,
)


OUTPUT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 260, 449  # Native width is approximately one IEEE column.
DPI = 400


class Diagram:
    def __init__(self, pdf_path):
        self.pdf = canvas.Canvas(str(pdf_path), pagesize=(WIDTH, HEIGHT), pageCompression=1)
        self.pdf.setTitle("EndoXAI pathway-guided model architecture")
        self.pdf.setSubject("Parallel image prediction heads and class-level auxiliary training")
        self.pdf.setLineJoin(1)
        self.pdf.setLineCap(1)
        self.pdf.setFillColor(HexColor(WHITE))
        self.pdf.rect(0, 0, WIDTH, HEIGHT, fill=1, stroke=0)

    def box(self, x, y, w, h, fill=WHITE, stroke=BORDER, radius=3):
        self.pdf.setFillColor(HexColor(fill))
        self.pdf.setStrokeColor(HexColor(stroke))
        self.pdf.setLineWidth(0.6)
        self.pdf.roundRect(x, HEIGHT - y - h, w, h, radius, fill=1, stroke=1)

    def text(self, x, y, label, *, size=8.5, bold=False, color=INK, left=False, limit=None):
        font = "FrameworkBold" if bold else "Framework"
        if limit is not None and pdfmetrics.stringWidth(label, font, size) > limit:
            raise ValueError(f"Label exceeds its allotted width: {label}")
        self.pdf.setFont(font, size)
        self.pdf.setFillColor(HexColor(color))
        write = self.pdf.drawString if left else self.pdf.drawCentredString
        write(x, HEIGHT - y, label)

    def route(self, points, color=LINE, arrow=True):
        self.pdf.setStrokeColor(HexColor(color))
        self.pdf.setLineWidth(0.8)
        line = self.pdf.beginPath()
        line.moveTo(points[0][0], HEIGHT - points[0][1])
        for x, y in points[1:]:
            line.lineTo(x, HEIGHT - y)
        self.pdf.drawPath(line)
        if arrow:
            x, y = points[-1]
            px, py = points[-2]
            dx, dy = x - px, y - py
            length = abs(dx) + abs(dy)
            if (dx and dy) or not length:
                raise ValueError("The arrow must end in a horizontal or vertical segment.")
            ux, uy = dx / length, dy / length
            head = self.pdf.beginPath()
            head.moveTo(x, HEIGHT - y)
            head.lineTo(x - 4.1 * ux + 2 * uy, HEIGHT - (y - 4.1 * uy - 2 * ux))
            head.lineTo(x - 4.1 * ux - 2 * uy, HEIGHT - (y - 4.1 * uy + 2 * ux))
            head.close()
            self.pdf.setFillColor(HexColor(color))
            self.pdf.drawPath(head, fill=1, stroke=0)

    def finish(self):
        self.pdf.showPage()
        self.pdf.save()


def draw_shared_model(d):
    d.box(32, 6, 196, 26, TEAL_BG)
    d.text(130, 17, "RGB laparoscopic lesion crop", size=9.2, bold=True, color=TEAL, limit=186)
    d.text(130, 27, "224 × 224 pixels", limit=186)

    d.box(32, 43, 196, 27, BLUE_BG)
    d.text(130, 55, "ResNet-18 shared backbone", size=9.2, bold=True, color=BLUE, limit=186)
    d.text(130, 65, "ImageNet-pretrained", limit=186)

    d.box(62, 80, 136, 18, BLUE_BG)
    d.text(130, 92, "Global average pooling", bold=True, color=BLUE, limit=126)
    d.box(42, 108, 176, 21, BLUE_BG)
    d.text(130, 122, "Shared 512-dimensional image features", bold=True, color=BLUE, limit=166)

    d.route(((130, 32), (130, 43)))
    d.route(((130, 70), (130, 80)))
    d.route(((130, 98), (130, 108)))
    d.route(((130, 129), (130, 137)), arrow=False)
    d.route(((130, 137), (66, 137), (66, 146)))
    d.route(((130, 137), (194, 137), (194, 146)))


def draw_heads_and_inference(d):
    d.box(20, 146, 92, 36, BLUE_BG)
    d.text(66, 159, "Classification head", bold=True, color=BLUE, limit=84)
    d.text(66, 171, "Linear · 512 → 3 logits", size=8.2, limit=84)

    d.box(134, 146, 120, 36, BLUE_BG)
    d.text(194, 157, "Auxiliary regression head", bold=True, color=BLUE, limit=111)
    d.text(194, 167, "Linear · 512 → 5", size=8.2, limit=111)
    d.text(194, 177, "Continuous · No activation", size=8, limit=111)

    d.box(20, 203, 127, 43, TEAL_BG, stroke=TEAL)
    d.text(83.5, 215, "Image-only inference", size=9, bold=True, color=TEAL, limit=119)
    d.text(83.5, 227, "Softmax → predicted class", size=8.1, limit=119)
    d.text(83.5, 239, "Peritoneal · Ovarian · DIE", size=8.45, bold=True, limit=119)
    d.route(((66, 182), (66, 203)), color=TEAL)


def draw_training(d):
    d.box(6, 258, 248, 184, fill=WHITE, stroke=PLUM)
    d.box(14, 264, 232, 18, PLUM_BG, stroke=PLUM_BG)
    d.text(23, 276.5, "Training-only supervision", size=9.1, bold=True, color=PLUM, left=True)

    d.box(24, 294, 104, 23, PLUM_BG)
    d.text(76, 303.5, "Ground-truth label", size=8.4, bold=True, color=PLUM, limit=97)
    d.text(76, 313, "Image class y", size=8.15, limit=97)
    d.box(145, 289, 89, 28, PLUM_BG)
    d.text(189.5, 301, "Class-level targets T", size=8.2, bold=True, color=PLUM, limit=83)
    d.text(189.5, 312, "Fixed 3 × 5 matrix", size=8.15, limit=83)

    d.box(145, 326, 89, 23, PLUM_BG)
    d.text(189.5, 336, "Select row T[y]", size=8.4, bold=True, color=PLUM, limit=83)
    d.text(189.5, 345, "Fixed 5-value target", size=7.55, limit=83)
    d.route(((189.5, 317), (189.5, 326)), color=PLUM)
    d.route(((128, 306), (136, 306), (136, 337), (145, 337)), color=PLUM)

    d.box(24, 359, 104, 20, PLUM_BG)
    d.text(76, 372, "Weighted cross-entropy", size=8.35, bold=True, color=PLUM, limit=97)
    d.box(145, 359, 89, 20, PLUM_BG)
    d.text(189.5, 372, "MSE", size=8.6, bold=True, color=PLUM)
    d.route(((76, 317), (76, 359)), color=PLUM)
    d.route(((189.5, 349), (189.5, 359)), color=PLUM)

    d.box(24, 391, 210, 33, PLUM_BG, stroke=PLUM)
    d.text(129, 402, "Joint loss · Weighted CE + λ × MSE", size=9.2, bold=True, color=PLUM, limit=201)
    d.text(129, 412, "A_gpu: λ = 0, MSE skipped", size=8, limit=201)
    d.text(129, 421, "C and all auxiliary controls: λ = 0.1", size=8, limit=201)
    d.route(((76, 379), (76, 391)), color=PLUM)
    d.route(((189.5, 379), (189.5, 391)), color=PLUM)
    d.text(130, 436, "For λ > 0, MSE gradients update the shared backbone.",
           size=8.3, bold=True, color=PLUM, limit=232)

    # Each head sends its own prediction to its loss. Neither head receives the other head's output.
    d.route(((66, 191), (13, 191), (13, 369), (24, 369)), color=PLUM)
    d.route(((194, 182), (194, 191), (246, 191), (246, 369), (234, 369)), color=PLUM)


def main():
    register_fonts()
    pdf_path = OUTPUT / "pathway_model_architecture.pdf"
    d = Diagram(pdf_path)
    draw_shared_model(d)
    draw_heads_and_inference(d)
    draw_training(d)
    d.finish()

    with pdfium.PdfDocument(pdf_path) as document:
        page = document[0]
        bitmap = page.render(scale=DPI / 72)
        bitmap.to_pil().convert("RGB").save(OUTPUT / "pathway_model_architecture.png", dpi=(DPI, DPI))
        bitmap.close()
        page.close()


if __name__ == "__main__":
    main()
