#!/usr/bin/env python3
"""Rebuild the v13 framework overview and six frozen quantitative figures.

The complete font stage runs in an isolated copy with bundled relative inputs.
All accepted assets remain read-only. Every rebuilt PDF is compared with the
approved current page at 144 dpi. No scientific model or experiment is rerun.
"""
from pathlib import Path
import argparse, hashlib, json, re, shutil, subprocess, sys
import numpy as np
import pymupdf as fitz

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    assets = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', '--output-root', dest='outdir', type=Path,
                        default=assets / 'rebuilt_current')
    out = parser.parse_args().outdir.resolve()
    if out.exists():
        raise SystemExit('Choose a new output directory; existing output is never replaced.')
    out.mkdir(parents=True)
    stage = out / 'build'
    frozen = assets / 'frozen'
    frozen_before = {p.name: sha(p) for p in frozen.iterdir() if p.is_file()}
    shutil.copytree(assets / 'font_unification_v11', stage,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    # The quantitative figure inputs keep their approved bytes. Figure 1 is
    # regenerated from the current vector schematic before font-stage replay.
    q = stage / 'audit/arial_unification_v11'
    # ZIP archives omit empty directories required by the inherited output stage.
    (q / 'heatmap_font_recovery').mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(assets / 'framework_v13/draw_framework_overview.py'),
                    '--outdir', str(q / 'baseline_figures/main')], check=True)
    font_root = stage / 'editable_sources/figure_sources/Font_Unification_20261127'
    subprocess.run([sys.executable, str(font_root / 'rebuild_final_fonts.py')],
                   check=True, cwd=stage)
    shutil.copy2(q / 'native_rebuild_audit/figure_font_changes.json',
                 q / 'native_stage_font_changes.json')
    subprocess.run([sys.executable, str(font_root / 'validate_final_figure_fonts.py')],
                   check=True, cwd=stage)
    expected_labels = {'Figure_1': '', 'Figure_2': 'abcde', 'Figure_S1': 'abcde',
                       'Figure_S2': 'abcdef', 'Figure_S3': 'abcd',
                       'Figure_S4': 'abc', 'Figure_S5': 'abcdef'}
    report = []
    for name, labels_expected in expected_labels.items():
        category = 'main' if name in ['Figure_1', 'Figure_2'] else 'supplement'
        rebuilt = stage / 'editable_sources/figures' / category / (name + '.pdf')
        accepted = frozen / (name + '.pdf')
        with fitz.open(rebuilt) as a, fitz.open(accepted) as b:
            assert len(a) == len(b) == 1, name
            assert np.allclose(tuple(a[0].rect), tuple(b[0].rect), atol=1e-5), name
            labels = ''.join(s.strip() for s in a[0].get_text().splitlines()
                             if re.fullmatch('[a-f]', s.strip()))
            assert labels == labels_expected, (name, labels)
            pa = a[0].get_pixmap(dpi=144, alpha=False)
            pb = b[0].get_pixmap(dpi=144, alpha=False)
            assert (pa.width, pa.height) == (pb.width, pb.height), name
            aa = np.frombuffer(pa.samples, np.uint8).astype(np.int16)
            bb = np.frombuffer(pb.samples, np.uint8).astype(np.int16)
            delta = np.abs(aa - bb)
            assert not np.any(delta), (name, 'Rendered pixels differ; use the tested Python stack and matching Arial fonts.')
            report.append({'figure': name, 'pages': 1,
                           'width_pt': a[0].rect.width, 'height_pt': a[0].rect.height,
                           'lettered_panels': len(labels_expected),
                           'mean_abs_pixel_difference': float(delta.mean()),
                           'fraction_changed_channels': float(np.mean(delta > 0)),
                           'max_pixel_difference': int(delta.max())})
        for extension in ['pdf', 'png', 'svg']:
            shutil.copy2(rebuilt.with_suffix('.' + extension), out / (name + '.' + extension))
    assert sum(v['lettered_panels'] for v in report) == 29
    assert frozen_before == {p.name: sha(p) for p in frozen.iterdir() if p.is_file()}
    payload = {'status': 'PASS_REBUILT_APPROVED_V13_FIGURES',
               'release': '2026.11.29-v13-framework',
               'scope': 'Framework schematic regeneration and frozen quantitative font replay; no model/raw-array experiment',
               'comparison_dpi': 144, 'frozen_figures_unchanged': True,
               'complete_figures': 7, 'lettered_panels': 29, 'figures': report}
    (out / 'render_comparison.json').write_text(json.dumps(payload, indent=2) + chr(10))
    print(json.dumps({k: v for k, v in payload.items() if k != 'figures'}, indent=2))

if __name__ == '__main__':
    main()
