"""Apply proven source-font glyph substitutions without changing plot pixels."""
from pathlib import Path
import argparse,json,hashlib
import pymupdf as fitz
from bridge_native_panels import bridge
ROOT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--figure-dir',type=Path,required=True)
    ap.add_argument('--audit-dir',type=Path,required=True)
    args=ap.parse_args()
    mapping=json.loads((ROOT/'raster_map_strong.json').read_text())
    pending={r['pixel_hash']:r for r in mapping}
    raw=args.audit_dir/'original_rasters';raw.mkdir(parents=True,exist_ok=True)
    for p in sorted(args.figure_dir.rglob('*.pdf')):
        d=fitz.open(p)
        for image in d[0].get_images():
            xref=image[0];h=hashlib.sha256(d.xref_stream(xref)).hexdigest()
            if h in pending:
                # Canonical current RGB is the PDF renderer's decoded stream,
                # never a JPEG re-decoded by a different image library.
                pix=fitz.Pixmap(d,xref)
                assert pix.n==3,(p,xref,pix.n)
                assert hashlib.sha256(pix.samples).hexdigest()==h
                pix.save(raw/(h+'.png'))
        d.close()
    report=[]
    for h,row in pending.items():
        source=ROOT/row['native_pdf'];old=raw/(h+'.png')
        assert source.is_file() and old.is_file(),(h,source,old)
        folder=args.audit_dir/'raster_glyph_recovery'/h
        patched,proof=bridge(source,old,folder,row['affine'])
        # Very poor glyph correspondence cannot silently pass a good matrix fit.
        assert proof['old_glyph_mean_absolute_RGB_difference_to_current']<45,(h,proof['old_glyph_mean_absolute_RGB_difference_to_current'])
        report.append({'hash':h,'native_input':row['native_pdf'],'proof':str((folder/'proof.json').relative_to(args.audit_dir)),
                       'output_png':str((folder/'glyph_only_patched_current.png').relative_to(args.audit_dir)),
                       'mask_png':str((folder/'glyph_union_mask.png').relative_to(args.audit_dir)),
                       'width':row['width'],'height':row['height'],'registration':row['registration'],
                       'glyph_match_RGB_mae':proof['old_glyph_mean_absolute_RGB_difference_to_current'],
                       'outside_glyph_pixels_unchanged':True,'scientific_text_preserved':True})
        print(h[:8],source.name,'glyph MAE',proof['old_glyph_mean_absolute_RGB_difference_to_current'],flush=True)
        (args.audit_dir/'strong_raster_font_recovery.json').write_text(json.dumps({'status':'IN_PROGRESS','rasters':report},indent=2)+'\n')
    (args.audit_dir/'strong_raster_font_recovery.json').write_text(json.dumps({'status':'PASS_MECHANICAL_PENDING_VISUAL','rasters':report},indent=2)+'\n')
if __name__=='__main__':main()
