"""Install reviewed glyph-only Arial bitmap patches into approved figure PDFs.

The native-stage PDFs preserve every final v10 clip/transform/overlay. Images
are replaced at their existing xrefs with same-sized PNGs. No image position,
scientific path, native text or page box is modified. Figure 1 is byte-copied.
"""
from pathlib import Path
from collections import Counter
import argparse,hashlib,json,shutil
import numpy as np
import pymupdf as fitz
from PIL import Image
from unify_fonts import spans,drawing_manifest,sha

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--native-stage-dir',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--audit-dir',type=Path,required=True)
    a=ap.parse_args();q=a.audit_dir
    mapping={}
    for report in ['strong_raster_font_recovery.json','word_raster_recovery.json']:
        for row in json.loads((q/report).read_text())['rasters']:
            mapping[row['hash']]=dict(row,method_report=report)
    heat=json.loads((q/'heatmap_font_recovery/heatmap_font_recovery.json').read_text())
    assert heat['status']=='PASS'
    for row in heat['figures']:
        h=row['raw_pixel_sha256']
        mapping[h]={'hash':h,'output_png':f'heatmap_font_recovery/{h}.png',
                    'mask_png':f'heatmap_font_recovery/{h}.mask.png',
                    'method_report':'heatmap_font_recovery/heatmap_font_recovery.json'}
    active=json.loads((q/'active_rasters.json').read_text())
    assert set(mapping)=={r['hash'] for r in active},(len(mapping),len(active),set(mapping)^{r['hash'] for r in active})
    files=[];installed=[]
    for source in sorted(a.native_stage_dir.rglob('*.pdf')):
        rel=source.relative_to(a.native_stage_dir);out=a.output_dir/rel
        out.parent.mkdir(parents=True,exist_ok=True)
        before=fitz.open(source);d=fitz.open(source);p=d[0]
        orig_spans=spans(before[0]);orig_draw=drawing_manifest(before[0]);n=0
        for xref in range(1,d.xref_length()):
            if d.xref_get_key(xref,'Subtype')[1]!='/Image':continue
            h=hashlib.sha256(d.xref_stream(xref)).hexdigest()
            if h not in mapping:continue
            row=mapping[h];png=q/row['output_png'];mask_path=q/row['mask_png']
            oldpix=fitz.Pixmap(before,xref)
            old=np.frombuffer(oldpix.samples,np.uint8).reshape(oldpix.height,oldpix.width,oldpix.n)[:,:,:3]
            candidate=np.array(Image.open(png).convert('RGB'));mask=np.array(Image.open(mask_path).convert('L'))>0
            assert old.shape==candidate.shape and mask.shape==old.shape[:2],h
            # Enforce the renderer's canonical current pixels as the scientific
            # base, irrespective of any source JPEG library decoding boundary.
            outside_candidate_diff=int(np.any(old[~mask]!=candidate[~mask],axis=1).sum())
            new=old.copy();new[mask]=candidate[mask]
            assert np.array_equal(old[~mask],new[~mask])
            applied=q/'canonical_applied_rasters'/(h+'.png');applied.parent.mkdir(exist_ok=True)
            Image.fromarray(new).save(applied)
            encoded_sha=hashlib.sha256(before.xref_stream_raw(xref)).hexdigest()
            p.replace_image(xref,stream=applied.read_bytes());n+=1
            installed.append({'figure':source.stem,'original_raw_pixel_sha256':h,
                'new_raw_pixel_sha256':hashlib.sha256(new.tobytes()).hexdigest(),
                'original_encoded_stream_sha256':encoded_sha,
                'size':[oldpix.width,oldpix.height],'output_png':row['output_png'],
                'mask_png':row['mask_png'],'method_report':row['method_report'],
                'outside_glyph_mask_pixels_bit_identical':True,
                'candidate_outside_mask_decode_boundary_difference_pixels':outside_candidate_diff,
                'changed_pixels':int(np.any(old!=new,axis=2).sum())})
        if n:
            d.save(out,garbage=4,deflate=True)
            final=fitz.open(out)
            assert orig_spans==spans(final[0]),(source,'native spans changed')
            assert orig_draw==drawing_manifest(final[0]),(source,'nontext geometry changed')
            assert tuple(before[0].rect)==tuple(final[0].rect)
            png=source.with_suffix('.png');size=Image.open(png).size
            pix=final[0].get_pixmap(matrix=fitz.Matrix(size[0]/final[0].rect.width,size[1]/final[0].rect.height),alpha=False)
            im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            if im.size!=size:im=im.resize(size,Image.Resampling.LANCZOS)
            im.save(out.with_suffix('.png'))
            out.with_suffix('.svg').write_text(final[0].get_svg_image(text_as_path=True))
            final.close()
        else:
            for ext in ['.pdf','.svg','.png']:shutil.copy2(source.with_suffix(ext),out.with_suffix(ext))
        files.append({'figure':source.stem,'raster_resources_replaced':n,
                      'native_spans_identical_to_native_stage':True,
                      'scientific_paths_identical_to_native_stage':True,
                      'page_dimensions_pt':list(before[0].rect)[2:],
                      'png_dimensions_px':list(Image.open(out.with_suffix('.png')).size),
                      'pdf_sha256':sha(out)})
        before.close();d.close()
    assert len({r['original_raw_pixel_sha256'] for r in installed})==28
    (q/'raster_installation.json').write_text(json.dumps({'status':'PASS_MECHANICAL_PENDING_VISUAL',
        'visible_unique_rasters':28,'identical_resource_occurrences_replaced':len(installed),
        'files':files,'installed':installed,
        'excluded_failed_global_repeat':'repeat_font_recovery.json'},indent=2)+'\n')
    print(json.dumps({'files':len(files),'installed':len(installed)}))

if __name__=='__main__':main()
