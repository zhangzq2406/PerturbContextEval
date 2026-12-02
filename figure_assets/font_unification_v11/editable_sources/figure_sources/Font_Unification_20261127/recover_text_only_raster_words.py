"""Final Arial font stage for independently verified, text-only raster ROIs.

No OCR and no scientific redraw: each literal is checked against its packaged
native PDF span. Current glyph ink is removed only inside its verified white
text ROI, then Arial is rendered at the same ink height (width for vertical
labels), using its natural aspect ratio. Current and new glyph masks define
the only pixels that may change. Legend marks, plot lines, grids and values
outside these masks remain bit-identical.
"""
from pathlib import Path
import argparse, hashlib, json, math, shutil
import cv2
import numpy as np
import pymupdf as fitz
from PIL import Image
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parent

def font_path():
    path=Path(font_manager.findfont('Arial', fallback_to_default=False))
    assert 'arial' in fitz.Font(fontfile=str(path)).name.lower(), path
    return path

def native_span(source, word):
    d=fitz.open(source)
    matches=[]
    for block in d[0].get_text('dict')['blocks']:
        for line in block.get('lines',[]):
            for s in line['spans']:
                if s['text']==word['text'] and max(abs(a-b) for a,b in zip(s['origin'],word['native_baseline_pt']))<.02:
                    matches.append(dict(s,direction=line['dir']))
    d.close()
    assert len(matches)==1,(source,word['text'],matches)
    return matches[0]

def arial_ink(text, size, direction, font):
    # A temporary independent PDF ensures only this exact known span is drawn.
    d=fitz.open();p=d.new_page(width=1500,height=1500)
    origin=fitz.Point(400,1000)
    p.insert_font(fontname='ArialFinal',fontfile=str(font))
    kw=dict(fontname='ArialFinal',fontsize=size,color=(0,0,0))
    angle=-math.degrees(math.atan2(direction[1],direction[0]))
    if abs(angle)>1e-6:kw['morph']=(origin,fitz.Matrix(angle))
    p.insert_text(origin,text,**kw)
    lines=p.get_text('dict')['blocks'][0]['lines']
    span=lines[0]['spans'][0]
    rect=fitz.Rect(span['bbox'])+(-2,-2,2,2)
    pix=p.get_pixmap(dpi=600,clip=rect,alpha=False)
    a=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,pix.n)[:,:,:3]
    ys,xs=np.where(np.min(a,axis=2)<255)
    assert len(xs),text
    out=a[ys.min():ys.max()+1,xs.min():xs.max()+1].copy();d.close()
    return out

def recover(record, package, output_dir):
    source=package/record['source_input_relative_to_package']
    target=package/record['target_input_relative_to_package']
    current=np.array(Image.open(target).convert('RGB'));patched=current.copy()
    h,w=current.shape[:2];mask=np.zeros((h,w),bool);proof=[]
    font=font_path();af=fitz.Font(fontfile=str(font))
    for word in record['words']:
        span_source=package/word.get('native_input_relative_to_package',record['source_input_relative_to_package'])
        span=native_span(span_source,word)
        assert all(af.has_glyph(ord(c)) for c in word['text']),word['text']
        bbox=word.get('current_full_glyph_bbox_px',word['target_ink_bbox_px'])
        x0,y0,x1,y1=map(int,bbox)
        assert 0<=x0<x1<=w and 0<=y0<y1<=h,(word['text'],bbox,current.shape)
        # Reviewer-verified ROIs consist exclusively of neutral glyph ink on
        # white. This test also rejects accidental inclusion of coloured marks.
        # Template ink boxes used a dark-ink threshold; include the 3-pixel
        # antialias fringe as well. All verified ROIs have white separation
        # from their neighbouring scientific marks.
        margin=3 if 'colorbar' in word.get('roi_refinement','') else (10 if 'current_full_glyph_bbox_px' in word else 12)
        rx0=max(0,x0-margin);ry0=max(0,y0-margin);rx1=min(w,x1+margin);ry1=min(h,y1+margin)
        roi=current[ry0:ry1,rx0:rx1]
        # Some legend line endpoints touch the outside of the Arial-compatible
        # letter box. They are coloured and excluded from the neutral ink mask.
        old_mask=(np.min(roi,axis=2)<255)&(roi.max(2).astype(int)-roi.min(2).astype(int)<=2)
        vertical=abs(span['direction'][1])>.9
        ink=arial_ink(word['text'],span['size'],span['direction'],font)
        scale=(x1-x0)/ink.shape[1] if vertical else (y1-y0)/ink.shape[0]
        nw=max(1,round(ink.shape[1]*scale));nh=max(1,round(ink.shape[0]*scale))
        ink=cv2.resize(ink,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
        # Preserve the centre of the current label and natural Arial proportions.
        nx=round((x0+x1-nw)/2);ny=round((y0+y1-nh)/2)
        assert nx>=0 and ny>=0 and nx+nw<=w and ny+nh<=h,(word['text'],[nx,ny,nw,nh])
        nm=np.min(ink,axis=2)<255
        # No pre-existing non-text mark may be erased or overwritten by expanded
        # Arial glyphs. Any expansion is into white background only.
        extended=current[ny:ny+nh,nx:nx+nw].copy()
        old_global=np.zeros((h,w),bool);old_global[ry0:ry1,rx0:rx1]=old_mask
        assert not np.any(nm & (np.min(extended,2)<255) & ~old_global[ny:ny+nh,nx:nx+nw]),(word['text'],'new ink meets an unrelated existing mark')
        patched[ry0:ry1,rx0:rx1][old_mask]=255
        patched[ny:ny+nh,nx:nx+nw][nm]=ink[nm]
        mask|=old_global;mask[ny:ny+nh,nx:nx+nw]|=nm
        proof.append({'text':word['text'],'native_font':span['font'],'new_font':'Arial',
                      'native_size_pt':span['size'],'current_ink_bbox_px':bbox,
                      'new_ink_bbox_px':[nx,ny,nx+nw,ny+nh],
                      'natural_aspect_ratio_preserved':True,'old_glyph_pixels':int(old_mask.sum()),
                      'new_glyph_pixels':int(nm.sum()),'source_literal_verified':True})
    assert np.array_equal(current[~mask],patched[~mask])
    raw_hash=hashlib.sha256(current.tobytes()).hexdigest()
    output_dir.mkdir(parents=True,exist_ok=True)
    png=output_dir/(raw_hash+'.png');mp=output_dir/(raw_hash+'.mask.png')
    Image.fromarray(patched).save(png);Image.fromarray(mask.astype(np.uint8)*255).save(mp)
    row={'hash':raw_hash,'output_png':str(png),'mask_png':str(mp),'size':[w,h],
         'method':'independently verified current text-only ink ROI; native literal; natural Arial glyphs',
         'outside_glyph_pixels_unchanged':True,'words':proof,
         'retired_annotation_not_reintroduced':record.get('source_annotation_not_in_current')}
    return row

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--package-root',type=Path,default=ROOT.parents[2])
    ap.add_argument('--audit-dir',type=Path,required=True)
    a=ap.parse_args();q=a.audit_dir
    strip=json.loads((ROOT/'word_recovery_inputs/strip_manifest.json').read_text())
    repeat=json.loads((ROOT/'word_recovery_inputs/repeat_manifest.json').read_text())
    rows=[recover(r,a.package_root,q/'word_raster_recovery') for r in [*strip,repeat]]
    for row in rows:
        row['output_png']=str(Path(row['output_png']).relative_to(q))
        row['mask_png']=str(Path(row['mask_png']).relative_to(q))
    (q/'word_raster_recovery.json').write_text(json.dumps({'status':'PASS_MECHANICAL_PENDING_VISUAL','rasters':rows},indent=2)+'\n')
    print(json.dumps({'rasters':len(rows),'words':sum(len(x['words']) for x in rows)}))

if __name__=='__main__':main()
