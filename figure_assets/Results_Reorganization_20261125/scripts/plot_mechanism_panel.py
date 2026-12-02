"""Frozen mechanism-control panel: correct versus all length-balanced mismatches.

Native Matplotlib re-layout of two existing metrics; no observations excluded.
Differences subtract the matching encoder's base value. Box summaries show median,
IQR and 1.5-IQR whiskers. All 20 mismatch observations are also plotted.
"""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_panel_alignment import require_matplotlib_panel_alignment
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'inputs/mechanism_geometry.tsv'
OUT = ROOT/'preview/components'
QA = ROOT/'qa'
OUT.mkdir(parents=True, exist_ok=True)
QA.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
 'font.size':6.2,'axes.labelsize':6.2,'xtick.labelsize':6,'ytick.labelsize':6.2,
 'axes.linewidth':0.6,'axes.spines.top':False,'axes.spines.right':False,
 'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False,
 'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black'})
MODELS=['bge_m3','qwen3_0_6b','sapbert','biomedbert','medcpt_article','medcpt_query']
NAMES=['BGE-M3','Qwen3-0.6B','SapBERT','BiomedBERT','MedCPT Article','MedCPT Query']
COLORS=['#477f93','#6eb5ca','#e8d789','#ea8576','#9db821','#609bb1']
df = pd.read_csv(SOURCE,sep='\t')
assert len(df)==132
assert not df[['rsa','excess_ndcg']].isna().any().any()
records=[]
for model in MODELS:
 group=df[df.model_key.eq(model)]
 assert len(group)==22
 assert group.variant.value_counts().to_dict()=={'length_balanced_shuffled':20,'base':1,'correct':1}
 base=group[group.variant.eq('base')].iloc[0]
 for row in group.itertuples(index=False):
  if row.variant=='base':continue
  records.append({'model_key':model,'variant':row.variant,'perm_index':int(row.perm_index),
    'delta_rsa':row.rsa-base.rsa,'delta_excess_ndcg':row.excess_ndcg-base.excess_ndcg})
deltas=pd.DataFrame(records)
assert len(deltas)==126
assert np.isclose(deltas.loc[deltas.model_key.eq('bge_m3')&deltas.variant.eq('correct'),'delta_rsa'].iloc[0],.0924655524683139,rtol=0,atol=1e-14)
deltas.to_csv(QA/'mechanism_plot_deltas.csv',index=False,float_format='%.17g')
fig=plt.figure(figsize=(3.4722222222222223,4.027777777777778),facecolor='white')
# Final plot rectangles are equal and share exactly the same left/right edges.
axes=[fig.add_axes([72/250,160/290,171/250,95/290]),fig.add_axes([72/250,32/290,171/250,95/290])]
metrics=[('delta_rsa','Δ text–response RSA',(-.087,.128),[-.06,0,.06,.12]),
         ('delta_excess_ndcg','Δ excess NDCG@10',(-.043,.071),[-.03,0,.03,.06])]
for ax,(metric,label,limits,ticks) in zip(axes,metrics):
 for i,(model,col) in enumerate(zip(MODELS,COLORS)):
  m=deltas[deltas.model_key.eq(model)]
  sh=m[m.variant.eq('length_balanced_shuffled')].sort_values('perm_index')[metric].to_numpy()
  correct=float(m.loc[m.variant.eq('correct'),metric].iloc[0])
  # Deterministic display-only jitter gives every frozen mismatch a visible mark.
  jitter=np.linspace(-.17,.17,20)[np.array([0,11,5,16,2,13,7,18,4,15,9,1,12,6,17,3,14,8,19,10])]
  ax.scatter(sh,i+jitter,s=4,color='#b9c7c2',alpha=.75,linewidths=0,zorder=4)
  ax.boxplot([sh],positions=[i],vert=False,widths=.46,whis=1.5,showfliers=False,patch_artist=True,
    boxprops={'facecolor':'#dce4e0','edgecolor':'#96a9a1','linewidth':.65},
    medianprops={'color':'#6e837a','linewidth':.9},
    whiskerprops={'color':'#96a9a1','linewidth':.65},
    capprops={'color':'#96a9a1','linewidth':.65},zorder=3)
  ax.scatter([correct],[i],s=15,color=col,edgecolors='white',linewidths=.35,zorder=5)
 ax.set_yticks(range(6),NAMES)
 ax.set_ylim(5.65,-.65)
 ax.set_xlim(limits)
 ax.set_xticks(ticks, [f'{x:.2f}' if x else '0' for x in ticks])
 ax.axvline(0,color='#8c9a94',linestyle=(0,(2.5,2.5)),linewidth=.65,zorder=1)
 ax.grid(axis='x',color='#edf0ef',linewidth=.5,zorder=0)
 ax.tick_params(axis='y',length=0,pad=3)
 ax.tick_params(axis='x',length=2.1,width=.5,pad=2)
 ax.set_xlabel(label,labelpad=4)
 for spine in ['left','bottom']:ax.spines[spine].set_color('#444444')
# Two line legend is legible at the final half-column size.
handles=[Line2D([0],[0],marker='o',color='none',markerfacecolor='#b9c7c2',markeredgecolor='none',markersize=3),
         Line2D([0],[0],marker='o',color='none',markerfacecolor='#4f9188',markeredgecolor='none',markersize=3.4)]
fig.legend(handles,['20 length-balanced mismatches','Correct mechanism match'],
           loc='upper center',bbox_to_anchor=(.53,.985),fontsize=6.2,
           handletextpad=.5,labelspacing=.55,borderaxespad=0)
fig.canvas.draw()
report=require_matplotlib_panel_alignment(fig,json_out=QA/'mechanism_panel.alignment.json',
 overlay_svg=QA/'mechanism_panel.alignment.svg',tolerance_pt=1.5,gutter_tolerance_pt=1.5,
 panel_ids=['rsa','ndcg'],column_groups=[{'id':'mechanism_metrics','panels':['rsa','ndcg']}],require_panel_labels=False,strict=True)
fig.savefig(OUT/'mechanism_panel.pdf',facecolor='white')
fig.savefig(OUT/'mechanism_panel.svg',facecolor='white')
fig.savefig(OUT/'mechanism_panel.png',dpi=600,facecolor='white')
plt.close(fig)
summary={'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'source_rows':132,
 'base_rows':6,'mismatches_per_model':20,'displayed_mismatch_points_per_metric':120,
 'displayed_correct_points_per_metric':6,'exclusions':[],
 'transformation':'Each metric minus matching encoder base metric',
 'box_definition':'Median, IQR; whiskers to most extreme observed values within 1.5 IQR; all points shown',
 'jitter':'Fixed deterministic permutation of 20 evenly spaced vertical positions; x values unchanged',
 'correct_deltas':deltas[deltas.variant.eq('correct')].to_dict('records'),
 'size_pt':[250,290], 'font_floor_pt':6}
(QA/'mechanism_panel.verification.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Rendered',OUT/'mechanism_panel.pdf')
