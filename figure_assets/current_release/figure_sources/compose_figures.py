"""Compose research figures from original vector PDF panels (no data redrawing).

The original files are retained in ``original_figure_archive`` in the bundle.
Coordinates are in points and were checked against raster previews of originals.
"""

from pathlib import Path
import fitz


ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "original_figure_archive/Figure_1.pdf").exists():
    SOURCE = ROOT / "original_figure_archive"
    DEST = ROOT
    source_file = lambda name, _: SOURCE / name
else:
    SOURCE = ROOT / "tmp/paper_review/English"
    DEST = ROOT / "deliverables/PerturbContextAlign_Figures_Reorganized_20261111"
    source_file = lambda name, folder: SOURCE / folder / name
MAIN1 = fitz.open(source_file("Figure_1.pdf", "main/figures"))
MAIN2 = fitz.open(source_file("Figure_2.pdf", "main/figures"))
SUPP = {i: fitz.open(source_file(f"Figure_S{i}.pdf", "supplement/figures")) for i in range(1, 7)}


def remove_original_panel_letters(document):
    """Blank only original panel letters before re-lettering the composites."""
    page = document[0]
    for word in page.get_text("words"):
        x0, y0, x1, y1, txt = word[:5]
        if txt in set("abcdefg") and y1 - y0 > 14 and x1 - x0 < 17:
            page.draw_rect(fitz.Rect(x0 - 1.2, max(0, y0 - 1), x1 + 1.2, y1 + 1),
                           fill=(1, 1, 1), color=None, overlay=True)


for _document in [MAIN1, MAIN2, *SUPP.values()]:
    remove_original_panel_letters(_document)


def panel(page, document, clip, slot, label, font=16):
    """Place a PDF clip preserving its PDF vectors and original aspect ratio."""
    dest = fitz.Rect(slot)
    clipping = fitz.Rect(clip)
    content = fitz.Rect(dest.x0 + 3, dest.y0 + 18, dest.x1 - 2, dest.y1 - 2)
    xscale = content.width / clipping.width
    yscale = content.height / clipping.height
    scale = min(xscale, yscale)
    w, h = clipping.width * scale, clipping.height * scale
    ox, oy = (content.width - w) / 2, (content.height - h) / 2
    fitting = fitz.Rect(content.x0 + ox, content.y0 + oy, content.x0 + ox + w, content.y0 + oy + h)
    page.show_pdf_page(fitting, document, 0, clip=clipping, keep_proportion=True)
    page.insert_text((dest.x0 + 2, dest.y0 + font + 0.5), label, fontname="hebo", fontsize=font, color=(0, 0, 0))


def output(pdf, name):
    path = DEST / "English" / ("main/figures" if name.startswith("Figure_") and not name.startswith("Figure_S") else "supplement/figures") / f"{name}.pdf"
    if path.exists():
        path.unlink()  # Our previously generated composite, not an original input.
    pdf.save(path, garbage=4, deflate=True)
    pdf.close()
    print(f"saved {path}: {fitz.open(path).page_count} pages")


def figure2():
    pdf = fitz.open()
    p = pdf.new_page(width=540, height=565)
    panel(p, MAIN1, (30, 286, 524, 427), (7, 4, 535, 177), "a")
    panel(p, MAIN1, (0, 427, 525, 553), (7, 181, 535, 328), "b")
    panel(p, MAIN2, (251, 3, 521, 202), (7, 338, 270, 564), "c")
    panel(p, MAIN2, (0, 204, 283, 406), (281, 338, 538, 564), "d")
    output(pdf, "Figure_2")


def figure_s1():
    pdf = fitz.open()
    p = pdf.new_page(width=540, height=558)
    panel(p, MAIN1, (15, 124, 265, 283), (5, 3, 260, 184), "a")
    panel(p, MAIN1, (264, 124, 381, 283), (264, 3, 390, 184), "b")
    panel(p, MAIN1, (380, 124, 526, 283), (394, 3, 538, 184), "c")
    panel(p, SUPP[1], (0, 158, 539, 300), (7, 191, 535, 370), "d")
    panel(p, SUPP[1], (0, 490, 539, 624), (7, 376, 535, 557), "e")
    output(pdf, "Figure_S1")


def figure_s3():
    pdf = fitz.open()
    p = pdf.new_page(width=620, height=720)
    panel(p, MAIN1, (0, 556, 525, 710), (4, 4, 615, 203), "a")
    panel(p, SUPP[3], (0, 4, 528, 239), (4, 206, 615, 482), "b")
    panel(p, MAIN2, (0, 4, 250, 202), (8, 491, 305, 720), "c")
    panel(p, SUPP[3], (269, 234, 527, 408), (315, 491, 616, 720), "d")
    output(pdf, "Figure_S3")


def figure_s5():
    pdf = fitz.open()
    p = pdf.new_page(width=565, height=840)
    panel(p, MAIN2, (280, 202, 521, 406), (5, 4, 559, 330), "a")
    panel(p, SUPP[5], (0, 3, 539, 161), (5, 333, 559, 540), "b")
    panel(p, SUPP[5], (0, 172, 538, 460), (5, 544, 559, 840), "c")

    # Same numbered supplementary figure, continuation page with the old S6
    # methods/holdout results. Panel letters are changed from a,b,c to d,e,f.
    q = pdf.new_page(width=533, height=664)
    q.show_pdf_page(fitz.Rect(0, 2, 533, 664), SUPP[6], 0)
    for new_label, y in (("d", 8), ("e", 243), ("f", 457)):
        q.insert_text((15, y + 21), new_label, fontname="hebo", fontsize=16, color=(0, 0, 0), overlay=True)
    output(pdf, "Figure_S5")


if __name__ == "__main__":
    figure2()
    figure_s1()
    figure_s3()
    # S5 uses frozen summary tables so typography stays legible on one page.
    from plot_s5_onepage import build
    build()
    # The bilingual editions use exactly the same vector data panels.
    from shutil import copy2
    if (DEST / "Chinese/main/figures").exists():
        for name in ("Figure_2.pdf",):
            copy2(DEST / "English/main/figures" / name, DEST / "Chinese/main/figures" / name)
        for name in ("Figure_S1.pdf", "Figure_S3.pdf", "Figure_S5.pdf"):
            copy2(DEST / "English/supplement/figures" / name, DEST / "Chinese/supplement/figures" / name)
    from normalize_panel_labels import FIGURES, normalize
    qa_dir = DEST / "figure_sources/qa/panel_labels"
    qa_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in FIGURES.items():
        normalize(name, spec, qa_dir, 10.0)
    from blacken_s4_axes import blacken_s4_axes
    blacken_s4_axes()
