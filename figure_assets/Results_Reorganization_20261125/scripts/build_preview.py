"""Reorganize frozen figure panels for the approved Results sequence.

Python/PyMuPDF composition preserves the original scientific image streams.
Only isolated panel-letter text objects are removed. Crops do not filter data.
Native Matplotlib components reflow frozen observations where layout requires it.
All sources are copied; the formal submission package is read-only.
"""
from pathlib import Path
import sys,json,hashlib,shutil
import numpy as np
import pymupdf as fitz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'font.size':7,'svg.fonttype':'none','pdf.fonttype':42})
SKILL=Path(__file__).resolve().parent
sys.path.insert(0,str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment
from normalize_panel_labels import remove_letters
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'preview'; QA=ROOT/'qa'; OUT.mkdir(exist_ok=True)
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
DOCS={}
for f in (ROOT/'inputs').glob('*.pdf'):
 d=fitz.open(f); remove_letters(d); DOCS[f.stem]=d
RAW={}
for f in (ROOT/'inputs/original').glob('*.pdf'):
 d=fitz.open(f); remove_letters(d); RAW[f.stem]=d
RECORD=[]


def tight(doc,region,pad=1.2):
 """Remove white margins only, using the visible composite (not xobject bboxes)."""
 r=fitz.Rect(region); pix=doc[0].get_pixmap(matrix=fitz.Matrix(3,3),clip=r,alpha=False)
 a=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,pix.n)
 mask=np.any(a[:,:,:3]<245,axis=2)
 yy,xx=np.where(mask)
 if not len(xx): raise ValueError(('Empty scientific crop',region))
 return fitz.Rect(max(r.x0,r.x0+xx.min()/3-pad),max(r.y0,r.y0+yy.min()/3-pad),min(r.x1,r.x0+(xx.max()+1)/3+pad),min(r.y1,r.y0+(yy.max()+1)/3+pad))


def paste(page,doc,region,slot,letter=None,source_id=None,align='center'):
 r=tight(doc,region); s=fitz.Rect(slot)
 if letter:
  page.insert_font(fontname='Panel',fontfile=FONT)
  page.insert_text((s.x0,s.y0+10),letter,fontname='Panel',fontsize=10,color=(0,0,0))
  target=fitz.Rect(s.x0+2,s.y0+17,s.x1-2,s.y1-2)
 else: target=s
 scale=min(target.width/r.width,target.height/r.height)
 width,height=r.width*scale,r.height*scale
 x=target.x0+(target.width-width)/2
 y=target.y0+(target.height-height)/2 if align=='center' else target.y0
 fitted=fitz.Rect(x,y,x+width,y+height)
 # Remove objects wholly outside this component before embedding. This
 # avoids invisible text/path objects from other source panels confusing PDF
 # search and collision checks. Raster images remain byte-identical.
 source=doc
 if source_id and source_id.startswith('old FigureS4'):
  source=fitz.open(stream=doc.tobytes(),filetype='pdf')
  sp=source[0]; full=sp.rect
  outside=[fitz.Rect(0,0,full.width,r.y0),fitz.Rect(0,r.y1,full.width,full.height),fitz.Rect(0,r.y0,r.x0,r.y1),fitz.Rect(r.x1,r.y0,full.width,r.y1)]
  for strip in outside:
   if not strip.is_empty:sp.add_redact_annot(strip,fill=None,cross_out=False)
  sp.apply_redactions(images=0,graphics=1,text=0)
 page.show_pdf_page(fitted,source,0,clip=r,keep_proportion=True)
 RECORD.append({'figure':CURRENT,'panel':letter,'source_id':source_id,'source_crop_pt':list(r),'slot_pt':list(s),'fitted_rect_pt':list(fitted),'isotropic_scale':scale})


def alignment(name,size,slots,rows=(),cols=(),exemptions=()):
 """Measure composed panel frames in Matplotlib physical coordinates.
 This audits outer panel alignment. Inherited raster plot internals are visually
 checked separately; no claim of fresh automated internal-axis alignment is made.
 """
 w,h=size; fig=plt.figure(figsize=(w/72,h/72),dpi=300)
 for k,r in slots.items():
  x0,y0,x1,y1=r
  ax=fig.add_axes([x0/w,(h-y1)/h,(x1-x0)/w,(y1-y0)/h],label=k)
  ax.set_axis_off(); ax.text(0,1,k,transform=ax.transAxes,fontsize=10,fontweight='bold',va='top')
 require_matplotlib_panel_alignment(fig,json_out=QA/(name+'.alignment.json'),overlay_svg=QA/(name+'.alignment.svg'),tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=True,strict=True,panel_ids=list(slots),row_groups=list(rows),column_groups=list(cols),exemptions=list(exemptions))
 plt.close(fig)


def finish(doc,name,size,slots,rows=(),cols=(),exemptions=()):
 alignment(name,size,slots,rows,cols,exemptions)
 path=OUT/(name+'.pdf');doc.save(path,garbage=4,deflate=True)
 p=doc[0];p.get_pixmap(matrix=fitz.Matrix(300/72,300/72),alpha=False).save(OUT/(name+'.png'))
 # Existing scientific panels contain high-resolution raster content; SVG is a
 # mixed vector/raster preview, not a claim of newly editable plot text.
 (OUT/(name+'.svg')).write_text(p.get_svg_image(),encoding='utf-8')
 doc.close()


CURRENT='Figure_2'
size=(522,676)
slots={'a':(5,3,517,143),'b':(5,148,517,310),'c':(5,315,254,493),'d':(268,315,517,672),'e':(5,498,254,672)}
d=fitz.open();p=d.new_page(width=size[0],height=size[1])
paste(p,DOCS['Figure_2'],(0,197,540,337),slots['a'],'a','old Figure2b')
paste(p,DOCS['Figure_2'],(0,22,540,180),slots['b'],'b','old Figure2a')
paste(p,DOCS['Figure_2'],(0,358,270,564),slots['c'],'c','old Figure2c')
m=fitz.open(OUT/'components/mechanism_panel.pdf')
paste(p,m,m[0].rect,slots['d'],'d','old FigureS4a; native frozen-data reflow')
paste(p,DOCS['Figure_2'],(280,358,540,564),slots['e'],'e','old Figure2d')
finish(d,CURRENT,size,slots,cols=[['a','b'],['c','e']])

CURRENT='Figure_S1'
size=(522,503)
slots={'a':(5,3,253,183),'b':(263,3,387,183),'c':(397,3,517,183),'d':(5,188,517,368),'e':(5,373,517,499)}
d=fitz.open();p=d.new_page(width=size[0],height=size[1])
for letter,region in [('a',(0,20,263,190)),('b',(264,20,394,190)),('c',(395,20,540,190))]:paste(p,DOCS['Figure_S1'],region,slots[letter],letter,'old FigureS1'+letter)
paste(p,DOCS['Figure_S1'],(0,208,540,375),slots['d'],'d','old FigureS1d')
m=fitz.open(OUT/'components/ranking_panel.pdf');paste(p,m,m[0].rect,slots['e'],'e','old FigureS2f; axes reflowed horizontally')
finish(d,CURRENT,size,slots,rows=[['a','b','c']],cols=[['d','e']],exemptions=[{'panels':['a','b','c'],'checks':['panel-width'],'reason':'Field-readout heatmap has six fields; the two companion readouts have three and two columns.'}])

CURRENT='Figure_S2'
size=(522,711)
slots={'a':(5,3,517,180),'b':(5,185,218,365),'c':(228,185,378,365),'d':(388,185,517,365),'e':(5,370,517,587),'f':(5,592,517,707)}
d=fitz.open();p=d.new_page(width=size[0],height=size[1])
# Restore the four metric headers cropped from the old composed S1e. The
# complete frozen image in the original archive supplies the identical data.
paste(p,RAW['Figure_S1'],(0,465,540,626),slots['a'],'a','old FigureS1e; full original header restored')
for letter,region,old in [('b',(0,0,220,165),'a'),('c',(221,0,382,165),'b'),('d',(383,0,515,165),'c')]:paste(p,DOCS['Figure_S2'],region,slots[letter],letter,'old FigureS2'+old)
m=fitz.open(OUT/'components/oldS2d_with_clear_ticks.pdf');paste(p,m,m[0].rect,slots['e'],'e','old FigureS2d; method labels clarified')
m=fitz.open(OUT/'components/repeat_panel.pdf');paste(p,m,m[0].rect,slots['f'],'f','old FigureS2e; axes reflowed horizontally')
finish(d,CURRENT,size,slots,rows=[['b','c','d']],cols=[['a','e'],['e','f']],exemptions=[{'panels':['b','c','d'],'checks':['panel-width'],'reason':'The fixed-context comparison lists nine references; baseline heatmaps have different source widths and preserved readable aspect ratios.'}])

CURRENT='Figure_S4'
size=(522,327)
slots={'a':(5,3,254,155),'b':(268,3,517,155),'c':(5,160,517,323)}
d=fitz.open();p=d.new_page(width=size[0],height=size[1])
paste(p,DOCS['Figure_S4'],(0,312,248,458),slots['a'],'a','old FigureS4c; black axis text retained')
paste(p,DOCS['Figure_S4'],(249,312,511,458),slots['b'],'b','old FigureS4d; black axis text retained')
paste(p,DOCS['Figure_S4'],(0,164,511,312),slots['c'],'c','old FigureS4b')
finish(d,CURRENT,size,slots,rows=[['a','b']])

for name in ['Figure_1','Figure_S3','Figure_S5']:
 shutil.copy2(ROOT/'inputs'/(name+'.pdf'),OUT/(name+'.pdf'))
 d=fitz.open(OUT/(name+'.pdf'));d[0].get_pixmap(matrix=fitz.Matrix(300/72,300/72),alpha=False).save(OUT/(name+'.png'))
 (OUT/(name+'.svg')).write_text(d[0].get_svg_image(),encoding='utf-8');d.close()

(QA/'composition_provenance.json').write_text(json.dumps(RECORD,indent=2)+'\n')
print('Saved seven figure previews; formal submission untouched.')
