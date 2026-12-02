#!/usr/bin/env python3
"""Rebuild the confirmed Fig. 1c dumbbell layout from the original vector marks.

The plotted values below are recovered through the original PDF's affine axes.
They reproduce the existing plotted points; they are not a substitute for the
full-precision experimental source tables. No experiment or metric is rerun.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import fitz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
import numpy as np

MODELS = ['BGE-M3', 'Qwen3-0.6B', 'SapBERT', 'BiomedBERT',
          'MedCPT Article', 'MedCPT Query']
GROUPS = ['P1 → P3', 'P2 → P4']
METRICS = ['dose_accuracy_pp', 'excess_ndcg10', 'global_rsa']
KINDS = ['A549', 'K562', 'MCF7', 'Mean']
BOUNDS = [(119, 215), (252, 348), (386, 482)]
CROP = fitz.Rect(0, 243, 518.7401733398438, 412)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recover_marks(page):
    drawings = page.get_drawings()
    grids, zeros = [], []
    for lo, hi in BOUNDS:
        grid, zero = [], []
        for d in drawings:
            r = d['rect']
            if (lo < r.x0 < hi and abs(r.width) < 1e-6
                    and 274 < r.y0 < 277 and 391 < r.y1 < 394):
                width = d.get('width') or 0
                if abs(width - .35) < 1e-5:
                    grid.append(r.x0)
                if abs(width - .8) < 1e-5:
                    zero.append(r.x0)
        grids.append(sorted(grid))
        assert len(zero) == 1, zero
        zeros.append(zero[0])
    assert [len(g) for g in grids] == [3, 4, 4]
    steps = [30, .008, .05]
    scales = [(g[1] - g[0]) / step for g, step in zip(grids, steps)]

    marks = []
    for d in drawings:
        r = d['rect']
        if not (275 < r.y0 < 390 and r.y1 < 392 and 119 < r.x0 < 481):
            continue
        w4 = abs(r.width - 4) < .01 and abs(r.height - 4) < .01
        w5 = abs(r.width - 5) < .01 and abs(r.height - 5) < .01
        if d['type'] != 'fs' or not (w4 or w5):
            continue
        if w5:
            kind = 'Mean'
        elif all(item[0] == 'c' for item in d['items']):
            kind = 'A549'
        elif len(d['items']) == 1 and d['items'][0][0] == 're':
            kind = 'K562'
        elif len(d['items']) == 3 and all(item[0] == 'l' for item in d['items']):
            kind = 'MCF7'
        else:
            raise ValueError(f'Unknown mark: {d}')
        x, y = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        panel = next(i for i, (lo, hi) in enumerate(BOUNDS) if lo < x < hi)
        marks.append({'metric_index': panel, 'kind': kind, 'pdf_x': x, 'pdf_y': y})
    assert len(marks) == 144, len(marks)
    assert {k: sum(m['kind'] == k for m in marks) for k in KINDS} == dict.fromkeys(KINDS, 36)

    ys = sorted({m['pdf_y'] for m in marks if m['metric_index'] == 0 and m['kind'] == 'A549'})
    assert len(ys) == 12
    values = np.empty((3, 12, 4))
    occupied = set()
    for m in marks:
        row = int(np.argmin([abs(y - m['pdf_y']) for y in ys]))
        assert abs(ys[row] - m['pdf_y']) < .001
        metric, kind = m['metric_index'], KINDS.index(m['kind'])
        assert (metric, row, kind) not in occupied
        occupied.add((metric, row, kind))
        value = (m['pdf_x'] - zeros[metric]) / scales[metric]
        values[metric, row, kind] = value
        m.update(comparison=GROUPS[row // 6], encoder=MODELS[row % 6],
                 metric=METRICS[metric], plotted_value=value, row=row)
    assert len(occupied) == 144
    mean_errors = np.max(np.abs(values[:, :, :3].mean(axis=2) - values[:, :, 3]), axis=1)
    assert np.all(mean_errors < [4e-5, 5e-8, 2e-7]), mean_errors
    assert int(np.sum(values[2, :, :3] > 0)) == 15
    assert np.all(values[:2, :, :3] > 0)
    return marks, values, zeros, scales, mean_errors


def make_panel(path: Path, values):
    width, height = CROP.width, CROP.height
    for font_file in sorted((path.parent / 'fonts').glob('LiberationSans-*.ttf')):
        font_manager.fontManager.addfont(str(font_file))
    font_manager.findfont('Liberation Sans', fallback_to_default=False)
    plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7.2,
                         'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.unicode_minus': True})
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor='white')
    rows = np.array([11, 10, 9, 8, 7, 6, 4, 3, 2, 1, 0, -1], dtype=float)
    colors = ['#357EAD', '#60B7C7', '#F47765']
    symbols = ['o', 's', '^']
    offsets = [.23, .07, -.07]
    titles = ['Δ dose accuracy (pp)', 'Δ excess NDCG@10', 'Δ global RSA']
    limits = [(-3, 84), (-.0005, .0215), (-.105, .075)]
    ticks = [[0, 30, 60], [0, .010, .020], [-.10, -.05, 0, .05]]
    axes = []
    for i, left in enumerate([.233, .504, .774]):
        ax = fig.add_axes([left, .139, .200, .663])
        axes.append(ax)
        ax.set_xlim(limits[i])
        ax.set_ylim(-1.7, 11.7)
        ax.set_xticks(ticks[i])
        if i == 1:
            ax.set_xticklabels(['0.00', '0.01', '0.02'])
        elif i == 2:
            ax.set_xticklabels(['−0.10', '−0.05', '0', '0.05'])
        ax.tick_params(axis='x', labelsize=7.0, length=2.4, width=.5, pad=3)
        ax.set_yticks(rows)
        ax.set_yticklabels(MODELS * 2 if i == 0 else [], fontsize=7.2)
        ax.tick_params(axis='y', length=0, pad=3)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#E4E4E4', linewidth=.4, linestyle=':')
        ax.axvline(0, color='#ABABAB', linewidth=.7, linestyle=(0, (3, 2)), zorder=1)
        ax.axhline(5, color='#BABABA', linewidth=.55, zorder=1)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_linewidth(.55)
        ax.spines['bottom'].set_color('#454545')
        for j, y in enumerate(rows):
            mean_y = y - .25
            mean = values[i, j, 3]
            ax.plot([0, mean], [mean_y, mean_y], color='#888888', linewidth=.65, zorder=2)
            ax.plot(0, mean_y, marker='o', markersize=2.6, markerfacecolor='white',
                    markeredgecolor='#888888', markeredgewidth=.55, zorder=3)
            for k in range(3):
                ax.plot(values[i, j, k], y + offsets[k], marker=symbols[k],
                        markersize=3.1 if k == 2 else 2.8, linestyle='none',
                        markerfacecolor=colors[k], markeredgecolor='white',
                        markeredgewidth=.3, zorder=4)
            ax.plot(mean, mean_y, marker='o', markersize=3.0, markerfacecolor='#454545',
                    markeredgecolor='white', markeredgewidth=.35, zorder=5)
        ax.set_title(titles[i], fontsize=8, fontweight='normal', pad=4.5)
    fig.text(.050, .643, GROUPS[0], rotation=90, ha='center', va='center',
             fontsize=7.8, color='black', fontweight='normal')
    fig.text(.050, .297, GROUPS[1], rotation=90, ha='center', va='center',
             fontsize=7.8, color='black', fontweight='normal')
    fig.text(.005, .935, 'c', fontsize=10, fontweight='bold', va='top')
    handles = [Line2D([], [], color='none', marker=symbols[i], markerfacecolor=colors[i],
                      markeredgecolor='white', markeredgewidth=.3, markersize=4)
               for i in range(3)]
    handles.append(Line2D([], [], color='#888888', linewidth=.6, marker='o',
                          markerfacecolor='#454545', markeredgecolor='white',
                          markeredgewidth=.3, markersize=3.9))
    fig.legend(handles, KINDS, loc='upper center', bbox_to_anchor=(.685, 1.015),
               ncol=4, frameon=False, fontsize=7.5, handletextpad=.45,
               columnspacing=1.45, handlelength=1.1, borderaxespad=.3)
    fig.savefig(path, format='pdf', metadata={'Title': 'Figure 1c: exposure addition',
                                            'Subject': 'Original plotted points; dumbbell layout'})
    fig.savefig(path.with_suffix('.png'), dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    root = args.project_root.resolve()
    update = root / 'figure_update'
    original = update / 'reference/Figure_1_input.pdf'
    output = root / 'main/figures/Figure_1.pdf'
    panel = update / 'Figure_1c.pdf'
    doc = fitz.open(original)
    page = doc[0]
    marks, values, zeros, scales, mean_errors = recover_marks(page)
    columns = ['comparison', 'encoder', 'metric', 'kind', 'plotted_value', 'pdf_x', 'pdf_y']
    with (update / 'Figure_1c_plot_coordinates.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(sorted(marks, key=lambda m: (m['metric_index'], m['row'], KINDS.index(m['kind']))))
    make_panel(panel, values)
    before = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
    before_array = np.frombuffer(before.samples, dtype=np.uint8).reshape(before.height, before.width, 3).copy()
    page.add_redact_annot(CROP, fill=(1, 1, 1))
    page.apply_redactions(images=0, graphics=2, text=0)
    replacement = fitz.open(panel)
    page.show_pdf_page(CROP, replacement, 0, keep_proportion=True)
    doc.save(output, garbage=4, deflate=True)
    after = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
    after_array = np.frombuffer(after.samples, dtype=np.uint8).reshape(after.height, after.width, 3)
    changed = np.any(before_array != after_array, axis=2)
    outside = changed.copy()
    outside[max(0, int(CROP.y0 * 2) - 2):int(CROP.y1 * 2) + 2, :] = False
    assert not outside.any(), f'{outside.sum()} pixels changed outside panel c'
    page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5), alpha=False).save(update / 'Figure_1_preview.png')
    report = {
        'original_figure_sha256': sha256(original),
        'updated_figure_sha256': sha256(output),
        'recovery_source': 'Original PDF vector marks and affine axis grid coordinates',
        'source_table_status': 'Full-precision experimental source table absent; CSV contains recovered plotting coordinates only',
        'individual_mark_count': 108,
        'mean_mark_count': 36,
        'comparison_definition': 'Both P1→P3 and P2→P4 add exposure',
        'axis_zero_pdf_x': dict(zip(METRICS, zeros)),
        'axis_points_per_unit': dict(zip(METRICS, scales)),
        'max_mean_recovery_error': dict(zip(METRICS, map(float, mean_errors))),
        'individual_accuracy_delta_pp_macro_mean': [float(values[0, :6, :3].mean()), float(values[0, 6:, :3].mean())],
        'individual_excess_ndcg10_delta_macro_mean': [float(values[1, :6, :3].mean()), float(values[1, 6:, :3].mean())],
        'positive_global_rsa_individual_count': int(np.sum(values[2, :, :3] > 0)),
        'negative_global_rsa_individual_count': int(np.sum(values[2, :, :3] < 0)),
        'outside_panel_changed_pixel_count_at_144dpi': int(outside.sum()),
        'experiment_or_metric_rerun': False,
        'note': 'Zero-to-mean connectors show delta, not uncertainty or absolute before/after scores.'
    }
    (update / 'FIGURE1C_QC.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
