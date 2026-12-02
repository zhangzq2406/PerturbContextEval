from pathlib import Path
from collections import Counter
import hashlib,json,re
import cv2
import numpy as np
import pymupdf as fitz
from PIL import Image,ImageDraw,ImageFont
from matplotlib import font_manager

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'source_Figure_1b.pdf'
ARIAL=Path(font_manager.findfont(font_manager.FontProperties(family='Arial'),fallback_to_default=False))
assert font_manager.FontProperties(fname=str(ARIAL)).get_name()=='Arial'
doc=fitz.open(SOURCE)
spans=[s for b in doc[0].get_text('dict')['blocks'] for l in b.get('lines',[]) for s in l['spans']]
nums=[s for s in spans if re.fullmatch(r'\d\.\d{2,3}',s['text'])]
def values(lo,hi,rows,cols):
    out=sorted((s for s in nums if lo<s['origin'][0]<hi),key=lambda s:(round(s['origin'][1],1),s['origin'][0]))
    assert len(out)==rows*cols
    return np.array([s['text'] for s in out]).reshape(rows,cols).tolist()
methods=['BGE-M3','Qwen3-0.6B','SapBERT','BiomedBERT','MedCPT Article','MedCPT Query','TF-IDF + SVD','Metadata one-hot','Random']
for name in methods:assert sum(s['text']==name for s in spans)==1
SPECS=[
 dict(name='S1a',file='image_26.png',hash='ccef625d89d7a2ff625f1c15db7e5654cc5c2a139b8fd83348a8961e9d985eee',
      xs=[(573,800),(803,1031),(1034,1260),(1264,1490),(1494,1720),(1723,1949)],
      ys=[(308,407),(412,510),(515,613),(619,717),(722,821),(826,924),(930,1027),(1032,1130),(1137,1234)],
      data=values(0,280,9,6),headers=[['Cell','line'],['Cell','type'],['Dose'],['Time'],['Combo','size'],['Batch']],
      title='P4 field readout · Macro-F1',methods=methods),
 dict(name='S1b',file='image_25.png',hash='e1fab351d2b6e67268fb7dcf28fd6d98b56ae260c8a1414ea9f0edffc5ba1b69',
      xs=[(48,295),(297,544),(546,793)],
      ys=[(307,406),(412,510),(514,613),(619,717),(722,821),(827,924),(930,1027),(1032,1131),(1137,1233)],
      data=values(280,410,9,3),headers=[['P1'],['P2'],['P3']],title='Retrieval to P4 · MRR',methods=[]),
 dict(name='S1c',file='image_32.png',hash='74f0844d0254cd4e3ad504fb244edd98914583e7abfee5429a4444dba5224488',
      xs=[(47,321),(323,597)],ys=[(308,407),(412,509),(515,613),(619,717),(722,820),(826,923)],
      data=values(410,520,6,2),headers=[['Dose','acc.'],['Identity','Hit@1']],title='sci-Plex 3',methods=[]),
]
manual=json.loads((HERE.parent/'S1_manual_visual_numeric_reference.json').read_text())
manual_by_file={entry['image']+'.png':entry['rows_top_to_bottom'] for entry in manual['records']}
for spec in SPECS:
    assert spec['data']==manual_by_file[spec['file']],spec['name']

def bbox(mask):
    yy,xx=np.where(mask)
    assert len(xx)>0
    return [int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]

def text_bitmap(text,size):
    font=ImageFont.truetype(str(ARIAL),size)
    bb=font.getbbox(text)
    im=Image.new('L',(bb[2]-bb[0]+12,bb[3]-bb[1]+12),0)
    ImageDraw.Draw(im).text((6-bb[0],6-bb[1]),text,font=font,fill=255)
    ar=np.array(im);x0,y0,x1,y1=bbox(ar>25)
    return ar[y0:y1,x0:x1]

def fit_size(items):
    choices=[]
    for size in range(35,125):
        err=0
        for it in items:
            ar=text_bitmap(it['text'],size)
            err+=(ar.shape[0]-(it['ink_bbox'][3]-it['ink_bbox'][1]))**2
        choices.append((err,size))
    return min(choices)[1]

def black_item(a,roi,text,kind,align='center'):
    x0,y0,x1,y1=roi
    patch=a[y0:y1,x0:x1]
    mask=np.max(patch,axis=2)<150
    bb=bbox(mask)
    bb=[bb[0]+x0,bb[1]+y0,bb[2]+x0,bb[3]+y0]
    return dict(text=text,kind=kind,ink_bbox=bb,foreground=[0,0,0],background=[255,255,255],align=align)

def line_runs(mask):
    has=np.any(mask,axis=1)
    starts=np.flatnonzero(np.diff(np.r_[False,has,False].astype(int))==1)
    ends=np.flatnonzero(np.diff(np.r_[False,has,False].astype(int))==-1)
    rs=[]
    for s,e in zip(starts,ends):
        if rs and s-rs[-1][1]<=6:rs[-1][1]=int(e)
        else:rs.append([int(s),int(e)])
    return rs

reports=[]
for spec in SPECS:
    a=np.array(Image.open(HERE/(spec['hash']+'.before.png')).convert('RGB'))
    assert hashlib.sha256(a.tobytes()).hexdigest()==spec['hash']
    H,W=a.shape[:2];items=[]
    for i,(y0,y1) in enumerate(spec['ys']):
        for j,(x0,x1) in enumerate(spec['xs']):
            patch=a[y0+10:y1-10,x0+10:x1-10]
            colors,counts=np.unique(patch.reshape(-1,3),axis=0,return_counts=True)
            bg=colors[np.argmax(counts)]
            diff=patch.astype(float)-bg
            polar=[]
            for fg in [np.zeros(3),np.full(3,255)]:
                delta=fg-bg
                alpha=(diff@delta)/(delta@delta)
                residual=np.linalg.norm(diff-alpha[:,:,None]*delta,axis=2)
                mask=(alpha>.15)&(residual<45)
                polar.append((float(np.clip(alpha,0,1)[mask].sum()),mask,fg))
            _,mask,fg=max(polar,key=lambda t:t[0])
            bb=bbox(mask);bb=[bb[0]+x0+10,bb[1]+y0+10,bb[2]+x0+10,bb[3]+y0+10]
            assert 25<bb[3]-bb[1]<80,(spec['name'],i,j,bb)
            items.append(dict(text=spec['data'][i][j],kind='number',row=i,col=j,cell_bbox=[x0,y0,x1,y1],
                              ink_bbox=bb,foreground=fg.astype(int).tolist(),background=bg.tolist(),align='center'))
    for j,(x0,x1) in enumerate(spec['xs']):
        roi=[max(0,x0-10),120,min(W,x1+10),290]
        patch=a[roi[1]:roi[3],roi[0]:roi[2]]
        runs=line_runs(np.max(patch,axis=2)<150)
        assert len(runs)==len(spec['headers'][j]),(spec['name'],j,runs)
        for (y0,y1),text in zip(runs,spec['headers'][j]):
            items.append(black_item(a,[roi[0],roi[1]+y0-2,roi[2],roi[1]+y1+2],text,'header'))
    for i,text in enumerate(spec['methods']):
        y0,y1=spec['ys'][i]
        items.append(black_item(a,[0,y0,spec['xs'][0][0]-15,y1],text,'method',align='right'))
    items.append(black_item(a,[0,0,W,115],spec['title'],'title'))
    for kind in ['number','header','method','title']:
        same=[it for it in items if it['kind']==kind]
        if not same:continue
        size=fit_size(same)
        for it in same:it['Arial_pixel_size']=size
    out=a.copy();change_mask=np.zeros((H,W),bool);old_masks=np.zeros((H,W),bool);new_masks=np.zeros((H,W),bool)
    for it in items:
        x0,y0,x1,y1=it['ink_bbox']
        # The mask is confined to the identified old glyph bounds, with a
        # small anti-alias/JPEG-fringe allowance, and to the new Arial glyphs.
        pad=8
        xa,ya,xb,yb=max(0,x0-pad),max(0,y0-pad),min(W,x1+pad),min(H,y1+pad)
        erase=np.zeros((H,W),bool);erase[ya:yb,xa:xb]=True
        out[erase]=np.array(it['background'],np.uint8)
        old_masks|=erase
        glyph=text_bitmap(it['text'],it['Arial_pixel_size'])
        gh,gw=glyph.shape
        left=round(x1-gw) if it['align']=='right' else round((x0+x1-gw)/2)
        top=round((y0+y1-gh)/2)
        assert left>=0 and top>=0 and left+gw<=W and top+gh<=H,(spec['name'],it['text'])
        alpha=glyph.astype(float)/255
        region=out[top:top+gh,left:left+gw].astype(float)
        fg=np.array(it['foreground'])
        rendered=np.rint(region*(1-alpha[:,:,None])+fg*alpha[:,:,None]).astype(np.uint8)
        out[top:top+gh,left:left+gw]=rendered
        new_masks[top:top+gh,left:left+gw]|=glyph>0
        it['new_glyph_bbox']=[left,top,left+gw,top+gh]
    change_mask=old_masks|new_masks
    assert np.array_equal(a[~change_mask],out[~change_mask])
    Image.fromarray(out).save(HERE/(spec['hash']+'.png'))
    Image.fromarray((change_mask*255).astype(np.uint8)).save(HERE/(spec['hash']+'.mask.png'))
    Image.fromarray(a).save(HERE/(spec['hash']+'.before.png'))
    reports.append({'name':spec['name'],'raw_pixel_sha256':spec['hash'],'source_pdf':str(SOURCE),
                    'source_font':'LiberationSans','new_font':'Arial','Arial_path':str(ARIAL),'width':W,'height':H,
                    'numeric_cells':len(spec['xs'])*len(spec['ys']),'text_items':len(items),'items':items,
                    'outside_glyph_mask_pixels_identical':True,'unchanged_pixel_fraction':float(np.mean(np.all(a==out,axis=2))),
                    'mask_pixel_fraction':float(change_mask.mean()),'output_png':spec['hash']+'.png',
                    'mask_png':spec['hash']+'.mask.png','source_values':spec['data'],
                    'scope':'Text glyph replacement only; no data recomputation or grid/background geometry changes.'})
    print(spec['name'],len(items),'items',len(spec['xs'])*len(spec['ys']),'numbers',
          {kind:next(it['Arial_pixel_size'] for it in items if it['kind']==kind) for kind in ['number','header','method','title'] if any(it['kind']==kind for it in items)},flush=True)
assert sum(r['numeric_cells'] for r in reports)==93
assert sum(r['text_items'] for r in reports)==121
source_text=Counter(s['text'] for s in spans if s['text'] not in ['A549','K562','MCF7','Mean','b'])
new_text=Counter(it['text'] for r in reports for it in r['items'])
assert source_text==new_text
(HERE/'heatmap_font_recovery.json').write_text(json.dumps({'status':'PENDING_VISUAL','source_pdf':str(SOURCE),'manual_current_numeric_reference':'../S1_manual_visual_numeric_reference.json','all_93_cells_match_independent_current_pixel_transcription':True,'all_121_source_text_strings_preserved':True,'figures':reports},indent=2)+'\n')
