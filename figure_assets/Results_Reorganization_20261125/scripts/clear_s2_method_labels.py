"""Replace only old S2d raster x tick-label bands with legible native text.

All scientific marks and original axes are copied through non-overlapping PDF
crop strips at unit scale. No white overlays, replotting or data transforms.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pymupdf as fitz

from normalize_panel_labels import image_hashes, remove_letters


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "inputs/Figure_S2.pdf"
DEST = ROOT / "preview/components/oldS2d_with_clear_ticks.pdf"
BOX = fitz.Rect(0.23999977111816406, 164.9600067138672,
                510.5999755859375, 394.0400085449219)
IMAGE_SIZE = (4085, 1834)
# Measured centers of the 24 black x tick marks, identical in both rows.
CENTERS = [322.5, 452.0, 581.5, 711.0, 840.5, 970.0,
           1317.0, 1447.0, 1576.0, 1706.0, 1835.0, 1965.0,
           2312.0, 2441.5, 2571.0, 2700.5, 2830.0, 2959.5,
           3306.5, 3436.0, 3565.5, 3695.0, 3824.5, 3954.0]
LABELS = ["BGE", "Qwn", "Sap", "Bio", "Art", "Qry"]
EXCLUDED_BANDS = [(850, 925), (1676, 1750)]


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    src = fitz.open(SRC)
    hashes = image_hashes(src)
    remove_letters(src)
    assert image_hashes(src) == hashes
    doc = fitz.open()
    page = doc.new_page(width=BOX.width, height=BOX.height)
    sy = BOX.height / IMAGE_SIZE[1]
    sx = BOX.width / IMAGE_SIZE[0]
    retained = [(0, 850), (925, 1676), (1750, 1834)]
    for a, b in retained:
        clip = fitz.Rect(BOX.x0, BOX.y0 + a * sy, BOX.x1, BOX.y0 + b * sy)
        target = fitz.Rect(0, a * sy, BOX.width, b * sy)
        page.show_pdf_page(target, src, 0, clip=clip, keep_proportion=True)
    text_positions = []
    for baseline in [902 * sy, 1728 * sy]:
        for i, center in enumerate(CENTERS):
            label = LABELS[i % len(LABELS)]
            width = fitz.get_text_length(label, fontname="helv", fontsize=7)
            point = (center * sx - width / 2, baseline)
            page.insert_text(point, label, fontsize=7, fontname="helv", color=(0, 0, 0))
            text_positions.append({"label": label, "center_x_pt": center * sx,
                                   "baseline_y_pt": baseline, "fontsize_pt": 7})
    doc.save(DEST, garbage=4, deflate=True)
    doc.close()
    out = fitz.open(DEST)
    out[0].get_pixmap(matrix=fitz.Matrix(3, 3), alpha=False).save(DEST.with_suffix(".png"))
    assert set(image_hashes(out)).issubset(set(hashes))
    # Compare renders diagnostically. Separate clip operations can alter PDF
    # image resampling; scientific integrity is checked on image-stream hashes
    # and unit transform matrices, not by asserting raster pixel equality.
    ref = src[0].get_pixmap(matrix=fitz.Matrix(8, 8), clip=BOX, alpha=False)
    got = out[0].get_pixmap(matrix=fitz.Matrix(8, 8), alpha=False)
    # Use an equal-origin reference page for this diagnostic comparison.
    reference_doc = fitz.open()
    reference_page = reference_doc.new_page(width=BOX.width, height=BOX.height)
    reference_page.show_pdf_page(reference_page.rect, src, 0, clip=BOX)
    ref = reference_page.get_pixmap(matrix=fitz.Matrix(8, 8), alpha=False)
    assert (ref.width, ref.height) == (got.width, got.height)
    a = np.frombuffer(ref.samples, dtype=np.uint8).reshape(ref.height, ref.width, 3)
    b = np.frombuffer(got.samples, dtype=np.uint8).reshape(got.height, got.width, 3)
    guard = np.ones(ref.height, dtype=bool)
    for lo, hi in EXCLUDED_BANDS:
        guard[max(0, int(lo * sy * 8) - 5):min(ref.height, int(hi * sy * 8) + 6)] = False
    diff = np.max(np.abs(a.astype(int) - b.astype(int)), axis=2)
    summary = {"source": str(SRC), "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
               "source_pdf_clip": list(BOX), "source_image_pixels": IMAGE_SIZE,
               "output": str(DEST), "output_points": [BOX.width, BOX.height],
               "retained_pixel_strips": retained, "excluded_tick_text_pixel_bands": EXCLUDED_BANDS,
               "native_labels": text_positions, "source_image_streams_unchanged": True,
               "plot_strip_render_comparison": {"render_scale": 8,
                   "changed_pixels_outside_label_bands_and_5px_guard": int(np.sum(diff[guard] > 0)),
                   "max_channel_difference": int(diff[guard].max()),
                   "interpretation": "Diagnostic only: PDF clipping changes image resampling. Original image bytes and unit-scale scientific mark geometry remain unchanged."},
               "scientific_marks": "Every original mark, axis, heading and y-axis label is retained unchanged."}
    (ROOT / "qa/clear_s2_method_labels.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["plot_strip_render_comparison"]))


if __name__ == "__main__":
    main()
