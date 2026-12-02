"""Reflow frozen S2 raster panels without changing scientific marks.

The existing PDF/image streams are copied at unit scale. Only panel geometry
changes: two stacked metric axes become two adjacent axes. The original shared
legend is retained once, and the bottom x tick labels/title are copied to the
formerly upper axis so both adjacent axes are self-contained. No plotting data
are loaded, filtered, transformed or redrawn.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pymupdf as fitz

from normalize_panel_labels import image_hashes, remove_letters


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "inputs/Figure_S2.pdf"
DEST = ROOT / "preview/components"
QA = ROOT / "qa"


def imgclip(box, pixels, full_size):
    """Map known image-pixel crop coordinates to frozen source PDF points."""
    x0, y0, x1, y1 = box
    px0, py0, px1, py1 = pixels
    width, height = full_size
    return fitz.Rect(
        x0 + px0 / width * (x1 - x0),
        y0 + py0 / height * (y1 - y0),
        x0 + px1 / width * (x1 - x0),
        y0 + py1 / height * (y1 - y0),
    )


def compose(source, name, size, image_box, image_size, patches):
    doc = fitz.open()
    page = doc.new_page(width=size[0], height=size[1])
    provenance = []
    for role, pixels, anchor in patches:
        clip = imgclip(image_box, pixels, image_size)
        rect = fitz.Rect(anchor[0], anchor[1], anchor[0] + clip.width, anchor[1] + clip.height)
        page.show_pdf_page(rect, source, 0, clip=clip, keep_proportion=True)
        provenance.append({"role": role, "source_pixel_clip": list(pixels),
                           "source_pdf_clip": list(clip), "destination": list(rect),
                           "isotropic_scale": 1.0})
    path = DEST / f"{name}.pdf"
    doc.save(path, garbage=4, deflate=True)
    doc.close()
    checked = fitz.open(path)
    checked[0].get_pixmap(matrix=fitz.Matrix(3, 3), alpha=False).save(DEST / f"{name}.png")
    assert set(image_hashes(checked)).issubset(set(image_hashes(source)))
    checked.close()
    return {"output": str(path), "page_points": size, "patches": provenance,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "image_stream_integrity": "All embedded image streams match frozen source hashes."}


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    source = fitz.open(SOURCE)
    original_images = image_hashes(source)
    removed = remove_letters(source)
    assert image_hashes(source) == original_images
    # Bounding boxes match get_image_info() for the current frozen S2.
    ranking_box = (261.0, 394.03997802734375, 514.4400024414062, 569.239990234375)
    ranking_size = (2098, 1450)
    ranking = compose(source, "ranking_panel", (514, 113), ranking_box, ranking_size, [
        ("shared original legend", (380, 68, 1925, 243), (163.7, 0.3)),
        ("Global RSA title, six model names and all marks", (0, 253, 2098, 705), (0.5, 30.267)),
        ("Global RSA duplicated bottom x ticks and title", (0, 1203, 2098, 1410), (0.5, 81.5)),
        ("NDCG gain title, six model names, all marks and x labels", (0, 765, 2098, 1410), (260.0, 29.3)),
    ])
    repeat_box = (11.520000457763672, 397.4000244140625, 252.72000122070312, 568.760009765625)
    repeat_size = (1459, 1037)
    repeat = compose(source, "repeat_panel", (514, 110), repeat_box, repeat_size, [
        ("shared original cell-line legend", (430, 48, 1145, 125), (197.8, 0.2)),
        ("Response geometry title, y labels and all marks", (0, 138, 1459, 540), (4.0, 23.0)),
        ("Response geometry duplicated bottom x ticks and title", (150, 881, 1459, 1020), (28.798, 80.7)),
        ("Neighbor consistency title, y labels, all marks and x labels", (0, 537, 1459, 1020), (268.0, 23.0)),
    ])
    report = {"source": str(SOURCE), "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "removed_letter_objects": len(removed), "source_image_hashes": original_images,
              "method": "Native PDF clipping and isotropic unit-scale translation only.",
              "observations": "All six model rows per ranking metric and all three cell-line curves across four doses per repeat metric retained.",
              "duplicate_content": "Shared bottom x tick labels and axis title copied once to the former upper axis; no scientific observations duplicated.",
              "components": [ranking, repeat]}
    (QA / "supplement_component_reflow.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"outputs": [r["output"] for r in report["components"]], "source_image_streams_unchanged": True}))


if __name__ == "__main__":
    main()
