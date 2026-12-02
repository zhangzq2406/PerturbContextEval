"""Render proven native-panel font substitutions onto their old raster canvas.

The native source scientific paths and image arrays are retained. Only text is
changed to Arial, then the same measured crop/pad/affine canvas is exported.
"""
from pathlib import Path
from collections import Counter
import math,json,sys
import numpy as np
import cv2
import pymupdf as fitz
from PIL import Image
from unify_fonts import ARIAL,BOLD,spans,images,drawing_manifest,text_free_pixels,color,exact_unicode_maps
def within_panel(page,s):
    if not page.rect.contains(fitz.Point(s['origin'])):
        return False
    if s['text'] in 'abcdefg' and len(s['text'])==1 and 'Bold' in s['font'] and not page.rect.contains(fitz.Rect(s['bbox'])):
        return False
    return True

def convert_native(source,out,exclude_text=()):
    before=fitz.open(source);all_items=spans(before[0])
    items=[s for s in all_items if within_panel(before[0],s)]
    clipped_context=[s for s in all_items if s not in items]
    retired=[s for s in items if s['text']==source.stem[-1] and 'Bold' in s['font']
             and s['bbox'][0]<10 and s['bbox'][1]<15 and len(s['text'])==1]
    assert len(retired)==1,(source,'standalone old panel label',retired)
    retired.extend(s for s in items if s['text'] in exclude_text and s not in retired)
    scientific=[s for s in items if s not in retired]
    old_without_letter=fitz.open(stream=before.tobytes(),filetype='pdf')
    for s in retired:old_without_letter[0].add_redact_annot(fitz.Rect(s['bbox']),fill=None,cross_out=False)
    old_without_letter[0].apply_redactions(images=0,graphics=0,text=0)
    old_without_letter.save(out.with_name(source.stem+'_source_without_old_letter.pdf'),garbage=4,deflate=True)
    target=fitz.open(stream=before.tobytes(),filetype='pdf');p=target[0]
    p.add_redact_annot(p.rect,fill=None,cross_out=False);p.apply_redactions(images=0,graphics=0,text=0)
    p.insert_font(fontname='FinalArial',fontfile=str(ARIAL))
    p.insert_font(fontname='FinalArialBold',fontfile=str(BOLD))
    regular=fitz.Font(fontfile=str(ARIAL));bold=fitz.Font(fontfile=str(BOLD))
    normalized=[]
    for s in scientific:
        item=dict(s);isbold='Bold' in s['font'];item['font']='Source-Bold' if isbold else 'Source-Regular'
        normalized.append(item)
        font=bold if isbold else regular
        assert all(font.has_glyph(ord(c)) for c in s['text']),s
        dx,dy=s['direction'];angle=-math.degrees(math.atan2(dy,dx))
        origin=fitz.Point(s['origin'])
        kwargs={'fontname':'FinalArialBold' if isbold else 'FinalArial','fontsize':s['size'],'color':color(s['color'])}
        if abs(angle)>1e-4:kwargs['morph']=(origin,fitz.Matrix(angle))
        p.insert_text(origin,s['text'],**kwargs)
    target.subset_fonts();exact_unicode_maps(target,p,normalized,regular,bold)
    target.save(out,garbage=4,deflate=True)
    after=fitz.open(out)
    final_scientific=[s for s in spans(after[0]) if within_panel(after[0],s)]
    assert Counter(''.join(s['text'] for s in scientific))==Counter(''.join(s['text'] for s in final_scientific))
    assert images(before)==images(after)
    assert drawing_manifest(before[0])==drawing_manifest(after[0])
    assert text_free_pixels(before)==text_free_pixels(after)
    result={'native_source':str(source),'native_font_changed':str(out),'text_before':scientific,
            'retired_standalone_panel_letter':retired,
            'offpage_clipped_context_not_reinserted':clipped_context,
            'text_characters_preserved':True,'image_streams_preserved':True,
            'path_geometry_preserved':True,'native_text_free_pixels_identical':True,
            'fonts_after':dict(Counter(s['font'] for s in spans(after[0])))}
    before.close();after.close();old_without_letter.close()
    return result

def raster(docpath,dpi=600):
    d=fitz.open(docpath);pix=d[0].get_pixmap(dpi=dpi,alpha=False)
    return np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,pix.n).copy()

def bridge(source,old_image,out_dir,affine,exclude_text=()):
    out_dir.mkdir(parents=True,exist_ok=True)
    converted=out_dir/(source.stem+'_Arial.pdf')
    proof=convert_native(source,converted,exclude_text=exclude_text)
    before=raster(out_dir/(source.stem+'_source_without_old_letter.pdf'));after=raster(converted)
    free_doc=fitz.open(source);free_doc[0].add_redact_annot(free_doc[0].rect,fill=None,cross_out=False)
    free_doc[0].apply_redactions(images=0,graphics=0,text=0)
    free_path=out_dir/(source.stem+'_without_text.pdf')
    free_doc.save(free_path,garbage=4,deflate=True);free_doc.close()
    free=raster(free_path)
    current=np.array(Image.open(old_image).convert('RGB'));h,w=current.shape[:2]
    matrix=np.array(affine,dtype=float)
    a=cv2.warpAffine(before,matrix,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
    b=cv2.warpAffine(after,matrix,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
    f=cv2.warpAffine(free,matrix,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
    old_glyph=(np.max(np.abs(a.astype(np.int16)-f.astype(np.int16)),axis=2)>0)
    new_glyph=(np.max(np.abs(b.astype(np.int16)-f.astype(np.int16)),axis=2)>0)
    # Retired source annotations may have been deliberately removed from the
    # current artwork. Recover only spans whose glyph ink is actually present.
    included_scope=np.zeros((h,w),np.uint8)
    span_matches=[]
    old_strong=np.max(np.abs(a.astype(np.int16)-f.astype(np.int16)),axis=2)>25
    old_contrast=np.mean(np.abs(a.astype(float)-f.astype(float)),axis=2)
    current_contrast=np.mean(np.abs(current.astype(float)-f.astype(float)),axis=2)
    for span in proof['text_before']:
        direction=span['direction'];quad=fitz.recover_quad(direction,span)
        points=np.array([[pt.x*600/72,pt.y*600/72,1] for pt in [quad.ul,quad.ur,quad.lr,quad.ll]])
        warped=points@matrix.T
        region=np.zeros((h,w),np.uint8)
        cv2.fillConvexPoly(region,np.rint(warped).astype(np.int32),1)
        ink=old_strong&(region.astype(bool))
        count=int(ink.sum())
        ratio=float(current_contrast[ink].mean()/max(old_contrast[ink].mean(),1e-8)) if count else 0
        # An absent/retired phrase has zero current ink at the expected glyphs.
        include=count>0 and ratio>.25
        span_matches.append({'text':span['text'],'old_glyph_pixels':count,'current_to_source_ink_ratio':ratio,'included':include})
        if include:included_scope|=region
    included_scope=cv2.dilate(included_scope,np.ones((5,5),np.uint8)).astype(bool)
    glyph_mask=cv2.dilate((old_glyph|new_glyph).astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)&included_scope
    patched=current.copy();patched[glyph_mask]=b[glyph_mask]
    assert np.array_equal(current[~glyph_mask],patched[~glyph_mask])
    Image.fromarray(a).save(out_dir/'native_before_on_current_canvas.png')
    Image.fromarray(b).save(out_dir/'native_Arial_on_current_canvas.png')
    Image.fromarray(patched).save(out_dir/'glyph_only_patched_current.png')
    Image.fromarray(glyph_mask.astype(np.uint8)*255).save(out_dir/'glyph_union_mask.png')
    diff=np.abs(a.astype(float)-current.astype(float))
    proof.update({'affine':matrix.tolist(),'current_canvas_pixels':[w,h],
                  'registered_original_mean_absolute_RGB_difference':float(diff.mean()),
                  'registered_original_fraction_pixels_any_channel_diff_gt10':float((diff.max(axis=2)>10).mean()),
                  'font_change_only_native_raster':True,
                  'glyph_union_mask_pixels':int(glyph_mask.sum()),
                  'current_pixels_outside_glyph_mask_identical':True,
                  'span_presence_checks':span_matches,
                  'source_text_not_present_and_not_reintroduced':[s['text'] for s in span_matches if not s['included']],
                  'old_glyph_mean_absolute_RGB_difference_to_current':float(diff[old_glyph].mean())})
    (out_dir/'proof.json').write_text(json.dumps(proof,indent=2)+'\n')
    return patched,proof

if __name__=='__main__':
    source=Path(sys.argv[1]);old_image=Path(sys.argv[2]);out_dir=Path(sys.argv[3])
    affine=json.loads(Path(sys.argv[4]).read_text())['source_to_current_pixel_affine']
    _,proof=bridge(source,old_image,out_dir,affine)
    print(json.dumps({k:v for k,v in proof.items() if k!='text_before'},indent=2))
