"""Final font-only stage for the approved seven-figure composition.

Read preserved PDFs; replace native DejaVu text with Arial at its original
baseline, size, direction and color. No image processing or data plotting occurs.
Inherited raster scientific panels retain their exact original pixel streams.
"""
from pathlib import Path
from collections import Counter
import argparse,hashlib,json,math,shutil
import pymupdf as fitz
from PIL import Image
from matplotlib import font_manager

def installed_arial(weight):
    path=Path(font_manager.findfont(font_manager.FontProperties(family='Arial',weight=weight),fallback_to_default=False))
    actual=fitz.Font(fontfile=str(path)).name
    assert actual.lower().startswith('arial'),(path,actual,'Arial required; fallback forbidden')
    return path

ARIAL=installed_arial('normal')
BOLD=installed_arial('bold')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def spans(page):
    return [dict(s, direction=line['dir']) for block in page.get_text('dict')['blocks']
            for line in block.get('lines',[]) for s in line['spans'] if s['text'].strip()]
def images(doc):
    return sorted(hashlib.sha256(doc.xref_stream(i)).hexdigest()
                  for i in range(1,doc.xref_length())
                  if doc.xref_get_key(i,'Subtype')[1]=='/Image')
def drawing_manifest(page):
    out=[]
    for d in page.get_drawings():
        out.append({k:v for k,v in d.items() if k not in ['seqno']})
    return repr(out)
def text_free_pixels(doc):
    clone=fitz.open(stream=doc.tobytes(),filetype='pdf')
    p=clone[0]
    p.add_redact_annot(p.rect,fill=None,cross_out=False)
    p.apply_redactions(images=0,graphics=0,text=0)
    pix=p.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False)
    result=(pix.width,pix.height,pix.samples)
    clone.close()
    return result
def color(c):
    return ((c>>16&255)/255,(c>>8&255)/255,(c&255)/255)
def inventory(items):
    return dict(Counter(s['font'] for s in items))
def pixelsize(path):return Image.open(path).size
def exact_unicode_maps(doc,page,selected,regular,bold):
    """Keep input Unicode despite Arial's space/hyphen duplicate glyph aliases."""
    for ft in page.get_fonts(full=True):
        if ft[4] not in ['FinalArial','FinalArialBold']:
            continue
        isbold=ft[4]=='FinalArialBold';font=bold if isbold else regular
        chars={c for s in selected if ('Bold' in s['font'])==isbold for c in s['text']}
        by_gid={}
        for c in sorted(chars):
            gid=font.has_glyph(ord(c))
            assert gid not in by_gid or by_gid[gid]==c,('ambiguous input Unicode',by_gid.get(gid),c)
            by_gid[gid]=c
        pairs=[f'<{gid:04X}> <{ord(c):04X}>' for gid,c in sorted(by_gid.items())]
        cmap=['/CIDInit /ProcSet findresource begin','12 dict begin','begincmap',
              '/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def',
              '/CMapName /FinalFigureUnicode def','/CMapType 2 def',
              '1 begincodespacerange','<0000> <FFFF>','endcodespacerange']
        for i in range(0,len(pairs),100):
            chunk=pairs[i:i+100]
            cmap.extend([f'{len(chunk)} beginbfchar',*chunk,'endbfchar'])
        cmap.extend(['endcmap','CMapName currentdict /CMap defineresource pop','end','end'])
        x=doc.get_new_xref();doc.update_object(x,'<<>>');doc.update_stream(x,('\n'.join(cmap)+'\n').encode())
        doc.xref_set_key(ft[0],'ToUnicode',f'{x} 0 R')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--audit-dir',type=Path,required=True)
    args=ap.parse_args();args.audit_dir.mkdir(parents=True,exist_ok=True)
    renderdir=args.audit_dir/'figure_renders';renderdir.mkdir(exist_ok=True)
    report=[]
    for source in sorted(args.input_dir.rglob('*.pdf')):
        rel=source.relative_to(args.input_dir)
        out=args.output_dir/rel;out.parent.mkdir(parents=True,exist_ok=True)
        before=fitz.open(source);page=before[0]
        original=spans(page)
        selected=[s for s in original if s['font'].startswith('DejaVuSans')]
        original_images=images(before)
        original_drawings=drawing_manifest(page)
        free_before=text_free_pixels(before)
        if not selected:
            # Preserve Fig1's PDF, SVG and PNG byte-for-byte.
            for ext in ['.pdf','.svg','.png']:
                shutil.copy2(source.with_suffix(ext),out.with_suffix(ext))
            after=fitz.open(out)
        else:
            target=fitz.open(stream=before.tobytes(),filetype='pdf')
            p=target[0]
            if len(selected)==len(original):
                p.add_redact_annot(p.rect,fill=None,cross_out=False)
            else:
                for s in selected:
                    p.add_redact_annot(fitz.Rect(s['bbox']),fill=None,cross_out=False)
            p.apply_redactions(images=0,graphics=0,text=0)
            # No white masks or altered graphics are introduced.
            assert images(target)==original_images,(source,'image streams changed')
            assert drawing_manifest(p)==original_drawings,(source,'nontext path change')
            p.insert_font(fontname='FinalArial',fontfile=str(ARIAL))
            p.insert_font(fontname='FinalArialBold',fontfile=str(BOLD))
            regular=fitz.Font(fontfile=str(ARIAL));bold=fitz.Font(fontfile=str(BOLD))
            for s in selected:
                isbold='Bold' in s['font'];font=bold if isbold else regular
                assert all(font.has_glyph(ord(c)) for c in s['text']),s
                dx,dy=s['direction'];angle=-math.degrees(math.atan2(dy,dx))
                origin=fitz.Point(s['origin'])
                kwargs={'fontname':'FinalArialBold' if isbold else 'FinalArial',
                        'fontsize':s['size'],'color':color(s['color'])}
                if abs(angle)>1e-4:
                    kwargs['morph']=(origin,fitz.Matrix(angle))
                p.insert_text(origin,s['text'],**kwargs)
            target.subset_fonts()
            exact_unicode_maps(target,p,selected,regular,bold)
            target.save(out,garbage=4,deflate=True)
            target.close()
            after=fitz.open(out)
            a=after[0]
            (out.with_suffix('.svg')).write_text(a.get_svg_image(),encoding='utf8')
            # Match the existing preview pixel dimensions exactly.
            w,h=pixelsize(source.with_suffix('.png'))
            pix=a.get_pixmap(matrix=fitz.Matrix(w/a.rect.width,h/a.rect.height),alpha=False)
            im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            if im.size!=(w,h):
                im=im.crop((0,0,w,h))
            im.save(out.with_suffix('.png'))
        final=spans(after[0])
        assert all('Arial' in s['font'] or 'Helvetica' in s['font'] for s in final),(source,inventory(final))
        assert Counter(''.join(s['text'] for s in original))==Counter(''.join(s['text'] for s in final)),(source,'character inventory changed')
        assert images(after)==original_images,(source,'image stream hash changed')
        assert drawing_manifest(after[0])==original_drawings,(source,'path geometry changed')
        assert text_free_pixels(after)==free_before,(source,'text-free rendering changed')
        assert after[0].rect==before[0].rect
        assert pixelsize(source.with_suffix('.png'))==pixelsize(out.with_suffix('.png'))
        # Record both directions and baselines; every inserted string is unchanged.
        after[0].get_pixmap(matrix=fitz.Matrix(2,2),alpha=False).save(renderdir/(source.stem+'.png'))
        record={'figure':source.stem,'input_sha256':sha(source),'output_sha256':sha(out),
                'native_fonts_before':inventory(original),'native_fonts_after':inventory(final),
                'replaced_spans':len(selected),'text_inventory_characters_preserved':True,
                'nontext_drawing_manifest_unchanged':True,'text_free_render_pixels_identical':True,
                'image_stream_hashes_unchanged':original_images,
                'native_text_before':original,
                'figure_dimensions_pt':list(before[0].rect),'preview_pixels':pixelsize(out.with_suffix('.png')),
                'raster_scope':'Inherited raster text is unchanged; its font cannot be inferred from the PDF font table.' if original_images else 'No raster content.'}
        report.append(record)
        before.close();after.close()
    (args.audit_dir/'figure_font_changes.json').write_text(json.dumps({'status':'PASS_MECHANICAL_PENDING_VISUAL','figures':report},indent=2)+'\n')
    print(json.dumps([{'figure':r['figure'],'replaced_spans':r['replaced_spans'],'fonts_after':r['native_fonts_after']} for r in report],indent=2))

if __name__=='__main__':main()
