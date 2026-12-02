#!/usr/bin/env python3
"""Assemble unchanged vector panels as compact S4 and S6 supplementary pages.

Usage:
    python compact_update/code/assemble_legacy.py \
      --input-root compact_update/input --output-root compact_update

Inputs are the seven legacy panel PDFs copied under input/legacy_panels/.
No data analysis, source-panel recreation, or source-panel text scaling occurs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

import fitz
from matplotlib import font_manager

PT_PER_MM = 72 / 25.4
SOURCE_FILES = {
    "Fig2a": "main/panels/Fig2a/Fig2a.pdf",
    "Fig2b": "main/panels/Fig2b/Fig2b.pdf",
    "FigS4a": "supplement/panels/FigS4a/FigS4a.pdf",
    "FigS4b": "supplement/panels/FigS4b/FigS4b.pdf",
    "FigS5c": "supplement/panels/FigS5c/FigS5c.pdf",
    "FigS6a": "supplement/panels/FigS6a/FigS6a.pdf",
    "FigS6b": "supplement/panels/FigS6b/FigS6b.pdf",
}

# x, y, width, height, letter baseline x/y, all in mm. Original panels preserve
# their nominal physical size. show_pdf_page's keep_proportion correction is
# bounded by source PDF coordinate serialization (below 1e-6 relative error).
LAYOUTS = {
    "Figure_S4": {
        "size_mm": (183, 158),
        "panels": [
            ("a", "Fig2a", 0, 3.5, 183, 48, 0.5, 3.0),
            ("b", "Fig2b", 0, 54.5, 183, 48, 0.5, 54.0),
            ("c", "FigS4a", 0, 105.5, 84.5, 52, 0.5, 105.0),
            ("d", "FigS4b", 98.5, 105.5, 84.5, 52 + 0.5 / PT_PER_MM, 99.0, 105.0),
        ],
    },
    "Figure_S6": {
        "size_mm": (183, 166),
        "panels": [
            ("a", "FigS5c", 4.5, 2, 174, 54, 0.5, 5),
            ("b", "FigS6a", 4.5, 59, 174, 50, 0.5, 62),
            ("c", "FigS6b", 4.5, 111, 174, 54 + 2 / PT_PER_MM, 0.5, 114),
        ],
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mm_rect(x, y, w, h):
    return fitz.Rect(*(v * PT_PER_MM for v in (x, y, x + w, y + h)))


def get_spans(page):
    return [s for b in page.get_text("dict")["blocks"] if "lines" in b
            for line in b["lines"] for s in line["spans"]]


def repair_legacy_crop(source, name):
    """Release legacy clip edges in memory; retain vector drawing streams.

    Legacy centering clipped the final 7 of Fig2b's 0.0057 tick, and the bottom
    descenders of FigS6b's second xlabel line. FigS4b's xlabel also extended
    fractionally beyond its MediaBox. This adjusts only BBox/MediaBox limits;
    font sizes, text positions, drawing streams and input file bytes stay fixed.
    """
    page = source[0]
    streams_before = {xref: sha256_bytes(source.xref_stream(xref))
                      for xref in range(1, source.xref_length())
                      if source.xref_is_stream(xref)}
    fixes = []
    if name in {"Fig2b", "FigS6b"}:
        for xref, form_name, _, _ in page.get_xobjects():
            if form_name not in {"fzFrm0", "fullpage"}:
                continue
            kind, raw = source.xref_get_key(xref, "BBox")
            if kind != "array":
                raise ValueError(f"Unexpected source Form /BBox for {name}")
            bounds = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", raw)]
            changed = bounds.copy()
            if name == "Fig2b":
                changed[2] += 4
            else:
                changed[1] -= 2
            source.xref_set_key(xref, "BBox", "[" + " ".join(map(str, changed)) + "]")
            fixes.append({"field": "Form/BBox", "form_name": form_name,
                          "original_pt": bounds, "repaired_pt": changed})
    padding = 2 if name == "FigS6b" else 0.5 if name == "FigS4b" else 0
    if padding:
        original = page.mediabox
        changed = fitz.Rect(original.x0, original.y0 - padding, original.x1, original.y1)
        page.set_mediabox(changed)
        fixes.append({"field": "MediaBox", "original_pt": list(original),
                      "repaired_pt": list(changed), "added_bottom_mm": padding / PT_PER_MM})
    streams_after = {xref: sha256_bytes(source.xref_stream(xref))
                     for xref in range(1, source.xref_length())
                     if source.xref_is_stream(xref)}
    if streams_before != streams_after:
        raise ValueError(f"Crop repair changed a vector drawing stream: {name}")
    return fixes


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-root", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    args = ap.parse_args()
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    figures = output_root / "figures"
    qa_root = output_root / "qa"
    figures.mkdir(parents=True, exist_ok=True)
    qa_root.mkdir(parents=True, exist_ok=True)
    # The distribution does not contain font binaries. Resolve a user-installed font.
    font = Path(font_manager.findfont(
        font_manager.FontProperties(family="Liberation Sans", weight="bold"),
        fallback_to_default=False))
    source_manifest = []
    for name, rel in SOURCE_FILES.items():
        path = input_root / "legacy_panels" / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        with fitz.open(path) as doc:
            if len(doc) != 1:
                raise ValueError(f"Expected a single source page: {path}")
            if doc[0].get_images():
                raise ValueError(f"Source panel is not purely vector: {path}")
            source_manifest.append({
                "source_panel": name, "relative_path": str(path.relative_to(input_root)),
                "sha256": sha256(path), "size_mm": [doc[0].rect.width / PT_PER_MM,
                                                          doc[0].rect.height / PT_PER_MM],
                "source_text": doc[0].get_text(),
            })
    (qa_root / "LEGACY_INPUT_MANIFEST.json").write_text(
        json.dumps(source_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    panel_map = []
    output_checks = []
    crop_repairs = []
    for figure, layout in LAYOUTS.items():
        width, height = layout["size_mm"]
        doc = fitz.open()
        page = doc.new_page(width=width * PT_PER_MM, height=height * PT_PER_MM)
        page.insert_font(fontname="AssemblyBold", fontfile=str(font))
        source_text = []
        for letter, name, x, y, w, h, letter_x, letter_y in layout["panels"]:
            source_path = input_root / "legacy_panels" / SOURCE_FILES[name]
            with fitz.open(source_path) as source:
                fixes = repair_legacy_crop(source, name)
                if fixes:
                    crop_repairs.append({"source_panel": name, "fixes": fixes,
                                         "all_drawing_streams_unchanged": True,
                                         "input_sha256": sha256(source_path)})
                src = source[0]
                scale_x, scale_y = w * PT_PER_MM / src.rect.width, h * PT_PER_MM / src.rect.height
                if abs(scale_x - 1) > 1e-6 or abs(scale_y - 1) > 1e-6:
                    raise ValueError(f"Physical scale would change source panel: {name}")
                page.show_pdf_page(mm_rect(x, y, w, h), source, 0,
                                   keep_proportion=True, overlay=False)
                source_text.append(src.get_text())
            page.insert_text((letter_x * PT_PER_MM, letter_y * PT_PER_MM), letter,
                             fontname="AssemblyBold", fontsize=9, color=(0, 0, 0))
            panel_map.append({
                "figure": figure, "panel_letter": letter, "source_panel": name,
                "source_relative_path": "legacy_panels/" + SOURCE_FILES[name],
                "x_mm": x, "y_mm": y, "width_mm": w, "height_mm": h,
                "letter_x_mm": letter_x, "letter_baseline_y_mm": letter_y,
                "letter_font_size_pt": 9,
                "physical_scale_x": scale_x, "physical_scale_y": scale_y,
            })
        pdf = figures / (figure + ".pdf")
        doc.subset_fonts()
        doc.set_metadata({"title": figure.replace("_", " "),
                          "author": "PerturbContextAlign",
                          "subject": "Unchanged vector legacy panel assembly"})
        doc.save(pdf, garbage=4, deflate=True)
        doc.close()
        with fitz.open(pdf) as check:
            page = check[0]
            spans = get_spans(page)
            labels = [s for s in spans if "LiberationSans-Bold" in s["font"]]
            other = [s for s in spans if "LiberationSans-Bold" not in s["font"]]
            outside = [s["text"] for s in spans
                       if not page.rect.contains(fitz.Rect(s["bbox"]))]
            if outside:
                raise ValueError(f"Text exceeds assembled page boundary in {figure}: {outside}")
            collisions = [{"letter": s["text"], "source_text": t["text"]}
                          for s in labels for t in other
                          if fitz.Rect(s["bbox"]).intersects(fitz.Rect(t["bbox"]))]
            if collisions:
                raise ValueError(f"Panel-letter collision in {figure}: {collisions}")
            if len(labels) != len(layout["panels"]):
                raise ValueError(f"Panel letter count failed for {figure}: {labels}")
            if page.get_images():
                raise ValueError("Assembly unexpectedly contains raster images")
            text = page.get_text()
            for src_text in source_text:
                # Content sequence is retained within each imported source PDF.
                if src_text.strip() not in text:
                    raise ValueError(f"Imported source text sequence changed in {figure}")
            svg_path = figures / (figure + ".svg")
            svg_path.write_text(page.get_svg_image(text_as_path=True), encoding="utf-8")
            svg_xml = ET.parse(svg_path)
            if any(node.tag.endswith("}image") for node in svg_xml.iter()):
                raise ValueError("SVG unexpectedly contains raster images")
            pixmap = page.get_pixmap(dpi=600, alpha=False)
            png = figures / (figure + ".png")
            pixmap.save(png)
            # Smaller QA preview, separate from 600 dpi deliverable.
            preview = qa_root / (figure + "_preview.png")
            page.get_pixmap(dpi=160, alpha=False).save(preview)
            output_checks.append({
                "figure": figure, "size_mm": [width, height], "pages": len(check),
                "pdf_sha256": sha256(pdf), "png_size_pixels": [pixmap.width, pixmap.height],
                "png_dpi": 600, "svg_contains_raster": False,
                "source_text_preserved": True, "panel_letters": [s["text"] for s in labels],
                "text_exceeds_page_boundary": outside,
                "panel_letter_source_text_collisions": collisions,
                "fonts": [{"font_name": f[3], "font_type": f[2],
                           "embedded_bytes": len(check.extract_font(f[0])[3])}
                          for f in page.get_fonts()],
            })
    with (qa_root / "LEGACY_PANEL_MAP.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(panel_map[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(panel_map)
    checks = {"status": "PASS_AUTOMATED", "assembly": "unchanged legacy source PDFs",
              "source_panel_count": len(source_manifest),
              "font_path": "system-installed Liberation Sans Bold",
              "font_sha256": sha256(font), "outputs": output_checks,
              "legacy_crop_repairs": crop_repairs,
              "visual_review": "Required separately after rendering; not inferred from automated checks."}
    (qa_root / "LEGACY_ASSEMBLY_QA.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Called with the manuscript's compact_update directory: keep the paper
    # figure copies synchronized. A standalone export elsewhere omits this.
    supplement = output_root.parent / "supplement/figures"
    if supplement.is_dir():
        for figure in LAYOUTS:
            shutil.copy2(figures / (figure + ".pdf"), supplement / (figure + ".pdf"))
    print("PASS: two single-page vector assemblies; seven source panels unchanged.")


if __name__ == "__main__":
    main()
