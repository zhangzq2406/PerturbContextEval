#!/usr/bin/env python3
"""Local overview preview with an Evaluation matrix heading.

SOURCE_FONT_PT is the editable 18-inch-canvas size. Exports preserve one
uniform scale to 184 mm. All illustrated shapes are schematic, not data.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Ellipse, Circle, FancyArrowPatch
import pymupdf as fitz

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "preview"
QA = ROOT / "audit"
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from audit_panel_alignment import require_matplotlib_panel_alignment

WIDTH_MM = 184
HEIGHT_MM = 138
SOURCE_FONT_PT = 18
SOURCE_WIDTH_IN = 18
SCALE = (WIDTH_MM / 25.4) / SOURCE_WIDTH_IN
PREVIEW_DPI = 300
W, H = 200, 150
P = dict(teal="#46788E", cyan="#78B7C9", gold="#F6E093", coral="#E58B7B",
         olive="#97B319", navy="#0E3E87", light="#DEEAEA", border="#BBC4C6")
for filename in ("Arial.ttf", "Arial_Bold.ttf", "Arial_Italic.ttf"):
    path = Path("/usr/share/fonts/truetype/msttcorefonts") / filename
    if path.exists():
        font_manager.fontManager.addfont(path)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": SOURCE_FONT_PT*SCALE,
                     "text.color": "black", "axes.labelcolor": "black",
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "svg.fonttype": "none", "savefig.facecolor": "white"})


def tint(color, white=0.82):
    c = matplotlib.colors.to_rgb(color)
    return tuple(white + (1-white)*v for v in c)


class Overview:
    def __init__(self):
        self.fig = plt.figure(figsize=(WIDTH_MM/25.4, HEIGHT_MM/25.4))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, W), ylim=(H, 0), aspect="equal")
        self.ax.axis("off")
        self.texts, self.rects = [], {}

    def text(self, x, y, label, pt=SOURCE_FONT_PT, bold=False,
             ha="left", max_width=None):
        obj = self.ax.text(x, y, label, fontsize=pt*SCALE,
                           fontweight="bold" if bold else "normal",
                           va="center", ha=ha, color="black", linespacing=1.2)
        self.texts.append((obj, max_width))
        return obj

    def box(self, x, y, w, h, fill="white", edge=None, radius=1.8, key=None):
        p = FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={radius}",
                          facecolor=fill, edgecolor=edge or P["border"], linewidth=0.55)
        self.ax.add_patch(p)
        if key:
            self.rects[key] = p
        return p

    def line(self, xy, color=None, lw=0.6, dashed=False):
        xs, ys = zip(*xy)
        self.ax.plot(xs, ys, color=color or P["teal"], linewidth=lw,
                     ls=(0, (3, 2)) if dashed else "-", solid_capstyle="round")

    def arrow(self, start, end, color=None, dashed=False):
        self.ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                         mutation_scale=7, linewidth=0.7,
                         color=color or P["teal"], shrinkA=0, shrinkB=0,
                         linestyle=(0, (3, 2)) if dashed else "-"))

    def header(self, x, w, label, color, key):
        self.box(x, 2, w, 10, tint(color, 0.28), color, key=key)
        self.text(x+w/2, 7, label, 22, bold=True, ha="center", max_width=w-4)

    def cell(self, x, y, r=3, color=None):
        color = color or P["teal"]
        self.ax.add_patch(Ellipse((x,y),r*2.1,r*1.75,angle=-18,
                                  fc=tint(color,0.72), ec=color, lw=0.65))
        self.ax.add_patch(Circle((x+0.3,y-0.2),r*0.34,fc=color,ec="none"))

    def dna(self, x, y):
        yy = np.linspace(y-3.4,y+3.4,80)
        dx = 2.1*np.sin((yy-y)*np.pi/4.5)
        self.line(list(zip(x+dx,yy)), P["teal"])
        self.line(list(zip(x-dx,yy)), P["teal"])
        for dy in (-2.6,-1.3,0,1.3,2.6):
            d = 2.1*np.sin(dy*np.pi/4.5)
            self.line([(x-d,y+dy),(x+d,y+dy)],P["cyan"],0.5)

    def clock(self, x, y):
        self.ax.add_patch(Circle((x,y),3.1,fc="white",ec=P["teal"],lw=0.65))
        self.line([(x,y-2),(x,y),(x+1.5,y+0.7)])

    def database(self, x, y):
        self.box(x-3.6,y-3,7.2,7,fill=tint(P["teal"],0.86),
                 edge=P["teal"],radius=0.1)
        for dy in (-3,0.3,3.9):
            self.ax.add_patch(Ellipse((x,y+dy),7.2,2.8,
                                     fc=tint(P["teal"],0.86),ec=P["teal"],lw=0.6))

    def chip(self, x, y):
        self.box(x-3,y-3,6,6,fill=tint(P["teal"],0.8),edge=P["teal"],radius=0.7)
        for d in (-1.7,0,1.7):
            for a,b in (((x+d,y-4),(x+d,y-3)),((x+d,y+3),(x+d,y+4)),
                        ((x-4,y+d),(x-3,y+d)),((x+3,y+d),(x+4,y+d))):
                self.line([a,b],P["teal"],0.55)
        for dx in (-1,1):
            for dy in (-1,1):
                self.ax.add_patch(Circle((x+dx,y+dy),0.42,fc=P["teal"],ec="none"))

    def baseline_icon(self, x, y):
        # Encoding-grid symbol, not a measured matrix or performance plot.
        for row in range(3):
            for col in range(3):
                fill = tint(P["cyan"],0.25) if row == col else "white"
                self.box(x-2.9+col*2.1,y-2.9+row*2.1,1.6,1.6,
                         fill=fill,edge=P["teal"],radius=0.15)
        self.line([(x-3.4,y-3.5),(x-4,y-3.5),(x-4,y+3.5),(x-3.4,y+3.5)],lw=0.6)
        self.line([(x+3.4,y-3.5),(x+4,y-3.5),(x+4,y+3.5),(x+3.4,y+3.5)],lw=0.6)

    def native_icon(self, x, y):
        # Generic relational/chemical motif; not a specific molecular structure.
        angles = np.arange(6)*np.pi/3
        vertices = [(x+1.9*np.cos(a),y+1.9*np.sin(a)) for a in angles]
        self.line(vertices+[vertices[0]],lw=0.6)
        for index,(dx,dy) in ((0,(3.7,0)),(2,(-2.1,3.2)),(4,(-2.1,-3.2))):
            end=(x+dx,y+dy)
            self.line([vertices[index],end],lw=0.6)
            self.ax.add_patch(Circle(end,0.68,fc=tint(P["olive"],0.55),ec=P["teal"],lw=0.55))

    def evaluation(self, number, y, title, metric, color, metric_y=25.8, metric_pt=18):
        self.box(130,y,68,30,fill=tint(color,0.9),edge=tint(color,0.2),key=f"eval{number}")
        self.ax.add_patch(Circle((135.4,y+6.2),2.7,fc=tint(color,0.28),ec="none"))
        self.text(135.4,y+6.2,str(number),18,bold=True,ha="center",max_width=4)
        self.text(140,y+6.2,title,19,bold=True,max_width=55)
        self.text(164,y+metric_y,metric,metric_pt,ha="center",max_width=61)

    def tag(self,x,y,w,label,color):
        self.box(x,y,w,5,fill=tint(color,0.7),edge=color,radius=0.8)
        self.text(x+w/2,y+2.5,label,18,ha="center",max_width=w-1)

    def readout_diagram(self,y):
        # An abstract vector and two readouts; no performance or success marks.
        for j,c in enumerate((P["teal"],P["cyan"],P["coral"],P["gold"])):
            self.box(139+j*2.4,y+11.5,1.6,6,fill=c,edge=c,radius=0.2)
        self.line([(149,y+14.5),(155,y+14.5),(155,y+11.5)])
        self.line([(155,y+14.5),(155,y+17.5)])
        self.arrow((155,y+11.5),(160,y+11.5))
        self.arrow((155,y+17.5),(160,y+17.5))
        self.tag(162,y+9,27,"Fields",P["cyan"])
        self.tag(162,y+15,27,"Identity",P["coral"])

    def geometry_diagram(self,y):
        # Two schematic relational arrangements, not observed embeddings or
        # distances. Different topologies avoid implying a measured agreement.
        for x,pts,edges,label in (
            (146,[(-4,0),(0,-1),(4,0),(-2,4),(3,3)],[(0,1),(1,2),(1,3),(2,4)],"Representation"),
            (181,[(-4,0),(0,2),(4,-1),(-2,4),(4,4)],[(0,3),(1,3),(1,4),(2,4)],"Response")):
            self.text(x,y+10.4,label,17,ha="center",max_width=24)
            coords=[(x+dx,y+14+dy) for dx,dy in pts]
            for a,b in edges:
                self.line([coords[a],coords[b]],P["border"],0.55)
            for (xx,yy),c in zip(coords,(P["teal"],P["coral"],P["cyan"],P["gold"],P["olive"])):
                self.ax.add_patch(Circle((xx,yy),0.82,fc=c,ec=P["teal"],lw=0.3))
        self.ax.add_patch(FancyArrowPatch((157,y+16),(169,y+16),arrowstyle="<->",
                                        mutation_scale=7,lw=0.6,color=P["teal"]))

    def prior_diagram(self,y):
        # Text augmentation is separate from text/native fusion.
        self.tag(135,y+9.5,16,"Text",P["cyan"])
        self.arrow((153,y+12),(158,y+12))
        self.tag(160,y+9.5,36,"Text + mechanism",P["cyan"])
        self.tag(135,y+17,16,"Text",P["cyan"])
        self.text(154,y+19.5,"+",18,ha="center",max_width=3)
        self.tag(157,y+17,17,"Native",P["olive"])
        self.arrow((176,y+19.5),(179,y+19.5))
        self.tag(181,y+17,15,"Fusion",P["gold"])

    def holdout_diagram(self,y):
        # Abstract source/held-out tiles, not a claimed sample/fold count.
        for x in (139,144,149):
            self.box(x,y+10.5,3.3,4.8,fill=tint(P["teal"],0.55),edge=P["teal"],radius=0.3)
        for x in (174,179,184):
            self.box(x,y+10.5,3.3,4.8,fill="white",edge=P["coral"],radius=0.3)
        self.arrow((156,y+13),(170,y+13))
        self.text(146,y+18.2,"Source",18,ha="center",max_width=23)
        self.text(181,y+18.2,"Held-out conditions",18,ha="center",max_width=32)

    def export(self):
        OUT.mkdir(exist_ok=True,parents=True);QA.mkdir(exist_ok=True,parents=True)
        self.fig.canvas.draw();renderer=self.fig.canvas.get_renderer()
        require_matplotlib_panel_alignment(self.fig,json_out=QA/'axes_alignment.json',
                                          require_panel_labels=False,strict=True)
        rects={k:v.get_window_extent(renderer).bounds for k,v in self.rects.items()}
        factor=72/self.fig.dpi
        groups={
            'header_top':[rects[k][1]+rects[k][3] for k in ['header1','header2','header3']],
            'header_bottom':[rects[k][1] for k in ['header1','header2','header3']],
            'right_left':[rects[k][0] for k in ['information','alignment','prediction','auxiliary']],
            'right_right':[rects[k][0]+rects[k][2] for k in ['information','alignment','prediction','auxiliary']],
            'right_heights':[rects[k][3] for k in ['information','alignment','prediction','auxiliary']],
            'right_gaps':[rects[a][1]-rects[b][1]-rects[b][3] for a,b in [('information','alignment'),('alignment','prediction'),('prediction','auxiliary')]],
            'content_top':[rects[k][1]+rects[k][3] for k in ['views','information']],
            'content_bottom':[rects[k][1] for k in ['priors','auxiliary']],
            'center_left':[rects[k][0] for k in ['views','encoders','baselines','priors']],
            'center_right':[rects[k][0]+rects[k][2] for k in ['views','encoders','baselines','priors']],
            'center_gaps':[rects[a][1]-rects[b][1]-rects[b][3] for a,b in [('views','encoders'),('encoders','baselines'),('baselines','priors')]],
        }
        spreads={k:(max(v)-min(v))*factor for k,v in groups.items()}
        errors=[];layout=[]
        for obj,limit in self.texts:
            b=obj.get_window_extent(renderer);v=self.ax.transData.inverted().transform([[b.x0,b.y0],[b.x1,b.y1]])
            if limit is not None and abs(v[1,0]-v[0,0])>limit:
                errors.append({'text':obj.get_text(),'width':abs(v[1,0]-v[0,0]),'limit':limit})
            if b.x0<-.1 or b.y0<-.1 or b.x1>self.fig.bbox.width+.1 or b.y1>self.fig.bbox.height+.1:
                errors.append({'text':obj.get_text(),'clipped':True})
            layout.append({'text':obj.get_text(),'bbox_pt':[b.x0*factor,b.y0*factor,b.x1*factor,b.y1*factor]})
        report={'status':'PASS' if not errors and max(spreads.values())<1.5 else 'FAIL',
                'text_width_errors':errors,'alignment_spreads_pt':spreads,
                'width_mm':WIDTH_MM,'height_mm':HEIGHT_MM,
                'diagram_alignment':'Single schematic plane; physical node alignment checked separately.'}
        (QA/'layout_check.json').write_text(json.dumps(report,indent=2))
        (QA/'text_layout.json').write_text(json.dumps(layout,indent=2))
        if report['status']!='PASS':raise RuntimeError(json.dumps(report,indent=2))
        stem=OUT/'Figure_1'
        self.fig.savefig(stem.with_suffix('.pdf'))
        self.fig.savefig(stem.with_suffix('.svg'))
        with fitz.open(stem.with_suffix('.pdf')) as doc:
            doc[0].get_pixmap(dpi=PREVIEW_DPI,alpha=False).save(stem.with_suffix('.png'))
        plt.close(self.fig)


def draw():
    s=Overview()
    s.header(2,56,'Data and context',P['coral'],'header1')
    s.header(65,58,'Representations',P['cyan'],'header2')
    s.header(130,68,'Evaluation matrix',P['gold'],'header3')
    s.arrow((59.4,7),(63.6,7));s.arrow((124.4,7),(128.6,7))

    s.box(2,16,56,35,fill=tint(P['light'],.67))
    s.database(9.5,24)
    s.text(17,22,'9 single-cell datasets',19,bold=True,max_width=39)
    s.text(17,28,'Genetic · Drug · Combinations',16,max_width=39)
    s.text(6,36,'In-depth analyses:',18,bold=True,max_width=48)
    s.text(6,42,'sci-Plex 3 · OP3',18,max_width=48)
    s.text(6,47,'Cell-line / donor transfer',16.5,max_width=48)

    for y,label,detail,icon,color in [
        (55,'Perturbation identity','Gene · Drug · Combinations',s.dna,P['coral']),
        (73,'Biological context','Species · Cell type · Cell line',s.cell,P['cyan']),
        (91,'Experimental context','Dose · Duration',s.clock,P['gold'])]:
        s.box(2,y,56,16,fill=tint(color,.84),edge=tint(color,.3))
        icon(9.5,y+7.5)
        s.text(17,y+5,label,19,bold=True,max_width=39)
        s.text(17,y+10.6,detail,16.2 if label!='Experimental context' else 17,max_width=39)
        if label=='Experimental context':s.text(17,y+14,'Platform · Batch*',15,max_width=39)
    # Condition fields go to text construction; donors are not text inputs.
    s.line([(60.5,62.5),(60.5,98.5)])
    for y in [62.5,80.5,98.5]:s.line([(58.5,y),(60.5,y)])
    s.line([(60.5,62.5),(62,62.5),(62,31)])
    s.arrow((62,31),(64.3,31))

    s.box(2,114,56,28,fill='white',edge=P['teal'])
    s.text(6,119,'Measured responses',19,bold=True,max_width=48)
    s.cell(9,127,2.2,P['cyan']);s.cell(17,127,2.2,P['coral'])
    s.text(13,127,'vs',15,ha='center',max_width=3)
    s.text(23,126,'Treated vs matched controls',15.5,max_width=32)
    s.text(6,135,'Response vectors by context',17,max_width=48)
    # Raw-data expression branch is independent of the condition-field cards.
    s.line([(2,34),(.7,34),(.7,128)],dashed=True)
    s.arrow((.7,128),(2,128),dashed=True)

    s.box(65,16,58,33,fill=tint(P['cyan'],.94),key='views')
    s.text(69,21,'Four condition text views',19,bold=True,max_width=50)
    for x,label in [(82,'Identity'),(94,'Biology'),(106,'Exposure'),(117,'Tech.*')]:
        s.text(x,27,label,15,ha='center',max_width=11)
    rows=[[1,0,0,0],[1,1,0,0],[1,0,1,1],[1,1,1,1]]
    for j,row in enumerate(rows):
        yy=32+j*4
        s.text(69,yy,'P'+str(j+1),15.8,bold=True,max_width=5)
        for x,on in zip([82,94,106,117],row):
            if on:s.ax.add_patch(Circle((x,yy),.65,fc=P['teal'],ec='none'))
            else:s.line([(x-.6,yy),(x+.6,yy)],P['border'],.5)
    s.text(69,47,'*Tech. fields: retention only',15,max_width=50)

    s.box(65,52,58,42,fill=tint(P['cyan'],.94),key='encoders')
    s.chip(72,58)
    s.text(79,58,'6 frozen text encoders',19,bold=True,max_width=41)
    s.text(70,65,'General-purpose',17.5,bold=True,max_width=48)
    s.text(73,70.5,'BGE-M3',18,max_width=46)
    s.text(73,76,'Qwen3-Embedding-0.6B',18,max_width=46)
    s.text(70,82,'Biomedical',17.5,bold=True,max_width=48)
    s.text(73,87,'SapBERT · BiomedBERT',17.5,max_width=46)
    s.text(73,92,'MedCPT Article · MedCPT Query',17.5,max_width=46)
    s.arrow((94,49),(94,52))

    s.box(65,97,58,18,fill=tint(P['light'],.72),key='baselines')
    s.baseline_icon(72,102)
    s.text(79,102,'Simple baselines',19,bold=True,max_width=41)
    s.text(70,108.5,'TF-IDF · One-hot · Random',17,max_width=48)
    s.text(70,113,'Prediction: SameDrug / Scaled SameDrug',15,max_width=50)
    # Parallel field/text branch; controls are not an encoder post-processing step.
    s.line([(65,41),(63.8,41),(63.8,106)])
    s.arrow((63.8,106),(65,106))

    s.box(65,118,58,24,fill=tint(P['olive'],.9),key='priors')
    s.native_icon(72,124)
    s.text(79,124,'Supplementary inputs',18.5,bold=True,max_width=41)
    s.text(70,130,'Gene / protein priors',16.5,max_width=48)
    s.text(70,135,'Drug structure · Targets · MoA',16,max_width=48)
    s.text(70,140,'Text augmentation / fusion',16.5,max_width=48)

    # Four original evaluation sections, with equal heights and gutters.
    s.box(130,16,68,28.5,fill=tint(P['gold'],.9),edge=tint(P['gold'],.2),key='information')
    s.text(135,21.2,'Information retention',19,bold=True,max_width=60)
    s.readout_diagram(15)
    s.text(164,40.8,'Macro-F1 · Accuracy · MRR · Hit@1',17.5,ha='center',max_width=61)

    s.box(130,48.5,68,28.5,fill=tint(P['cyan'],.9),edge=tint(P['cyan'],.2),key='alignment')
    s.text(135,54.7,'Response alignment',19,bold=True,max_width=60)
    s.geometry_diagram(48.5)
    s.text(164,71,'RSA · NDCG@10',18,ha='center',max_width=61)
    s.text(164,74.9,'Global · Local · Context comparisons',15,ha='center',max_width=61)

    s.box(130,81,68,28.5,fill=tint(P['coral'],.9),edge=tint(P['coral'],.2),key='prediction')
    s.text(135,86.8,'Prediction utility',19,bold=True,max_width=60)
    s.text(135,91.5,'Source-trained fixed ridge',16.5,max_width=37)
    s.text(194,91.5,'OP3 / sci-Plex 3',15,ha='right',max_width=24)
    for x in [139,144,149]:s.box(x,94.5,3.3,4.8,fill=tint(P['teal'],.55),edge=P['teal'],radius=.3)
    for x in [174,179,184]:s.box(x,94.5,3.3,4.8,fill='white',edge=P['coral'],radius=.3)
    s.arrow((156,97),(170,97))
    s.text(146,102,'Source',16.5,ha='center',max_width=23)
    s.text(181,102,'Held-out scoring',16.5,ha='center',max_width=32)
    s.text(164,106.7,'MAE · DrugOrder',18,ha='center',max_width=61)

    s.box(130,113.5,68,28.5,fill=tint(P['olive'],.91),edge=tint(P['olive'],.2),key='auxiliary')
    s.text(135,119,'Additional comparisons',18.5,bold=True,max_width=60)
    s.prior_diagram(113.5)
    s.text(164,138.7,'MoA mismatch · Native priors / fusion',15.5,ha='center',max_width=61)

    # Representations feed the core tasks; measured responses feed alignment and prediction.
    s.line([(123,76),(124.7,76),(124.7,30)])
    s.line([(123,108.5),(124.7,108.5),(124.7,76)])
    for yy in [30,62.5,93]:s.arrow((124.7,yy),(129.2,yy))
    s.line([(30,142),(30,147),(126.6,147),(126.6,65.5)],dashed=True)
    for yy in [65.5,97]:s.arrow((126.6,yy),(129.2,yy),dashed=True)
    s.export()

def main():
    global OUT, QA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, required=True)
    args = parser.parse_args()
    OUT = args.outdir.resolve()
    QA = OUT / 'figure1_qa'
    draw()

if __name__ == '__main__':
    main()

