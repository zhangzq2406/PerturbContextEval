"""Replay the final font-only stage after the approved v10 figure composition.

Run from any directory. All figure/data/native-panel inputs are inside the
package. Only installed Arial/Arial Bold is used; font fallback is forbidden.
No frozen analysis or statistical result is recomputed.
"""
from pathlib import Path
import hashlib,json,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT.parents[2]
Q=PACKAGE/'audit/arial_unification_v11'

def run(*args):subprocess.run([sys.executable,*map(str,args)],check=True)

def main():
    run(ROOT/'unify_fonts.py','--input-dir',Q/'baseline_figures',
        '--output-dir',Q/'native_stage_figures','--audit-dir',Q/'native_rebuild_audit')
    run(ROOT/'recover_strong_raster_fonts.py','--figure-dir',Q/'native_stage_figures','--audit-dir',Q)
    run(ROOT/'recover_text_only_raster_words.py','--package-root',PACKAGE,'--audit-dir',Q)
    run(ROOT/'heatmap_font_recovery/recover_three_heatmap_fonts.py')
    heat=ROOT/'heatmap_font_recovery';expected=json.loads((ROOT/'approved_heatmap_output_hashes.json').read_text())
    for name,sha in expected.items():
        actual=hashlib.sha256((heat/name).read_bytes()).hexdigest()
        assert actual==sha,(name,'rebuild differs from visually approved Arial glyphs')
        shutil.copy2(heat/name,Q/'heatmap_font_recovery'/name)
    report=json.loads((heat/'heatmap_font_recovery.json').read_text())
    report['status']='PASS'
    report['visual_review_basis']='Rebuilt PNG and masks have exactly the approved, visually reviewed file SHA256 values.'
    (Q/'heatmap_font_recovery/heatmap_font_recovery.json').write_text(json.dumps(report,indent=2)+'\n')
    run(ROOT/'install_recovered_raster_fonts.py','--native-stage-dir',Q/'native_stage_figures',
        '--output-dir',PACKAGE/'editable_sources/figures','--audit-dir',Q)

if __name__=='__main__':main()
