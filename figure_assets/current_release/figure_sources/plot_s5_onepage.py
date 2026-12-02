"""One-page S5: frozen summaries, all original observations/comparisons.

Question: does lower MAE establish response fidelity and reliable transfer?
Evidence roles: a task contrasts; b source calibration; c response amplitude;
d cell-line transfer; e strict drug holdout; f control-state sensitivity.
Quantitative grid, Python only. No models/experiments/inference are rerun.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'figure_sources/s5_frozen_data'
QA = ROOT/'figure_sources/qa'
sys.path.insert(0, str(ROOT/'figure_sources/qa_tools'))
from audit_panel_alignment import require_matplotlib_panel_alignment
W, H = 184/25.4*72, 548
TEAL, CORAL, BLUE, ORANGE = '#458F8A', '#E08B7B', '#1887D2', '#E98226'
M6 = [
 ('bge_entity_exposure','BGE-M3','#478EAD'),
 ('qwen3_entity_exposure','Qwen3-0.6B','#84BBCB'),
 ('sapbert_entity_exposure','SapBERT','#DDBF62'),
 ('biomedbert_entity_exposure','BiomedBERT','#D98577'),
 ('medcpt_article_entity_exposure','MedCPT Article','#93B441'),
 ('medcpt_query_entity_exposure','MedCPT Query','#568DAF')]
M10 = [('same_drug_dose_mean','Same-drug source','#8B9A97'),
 ('identity_exposure','Identity','#9CACAA'),
 ('tfidf_entity_exposure','TF-IDF','#9EADAA'),
 ('morgan_entity_exposure','Morgan','#A7B1AC')] + M6
M14 = [('zero','Zero'),('source_mean','Source mean'),('source_median','Source median'),
 ('same_drug_source_mean','SameDrug'),('identity_exposure','Identity'),
 ('tfidf_entity_exposure','TF-IDF'),('morgan_entity_exposure','Morgan'),
 ('bge_entity_exposure','BGE-M3'),('sapbert_entity_exposure','SapBERT'),
 ('qwen3_entity_exposure','Qwen3-0.6B'),('biomedbert_entity_exposure','BiomedBERT'),
 ('medcpt_article_entity_exposure','MedCPT Article'),
 ('medcpt_query_entity_exposure','MedCPT Query'),
 ('same_drug_source_mean__source_calibrated_zero_shrink','Scaled SameDrug')]
M9, SHRINK = M6 + M10[1:4], M14[-1][0]
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':6,
 'axes.labelsize':6,'axes.titlesize':6.2,'xtick.labelsize':5.8,'ytick.labelsize':5.8,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.45,
 'axes.edgecolor':'black','axes.labelcolor':'black','text.color':'black',
 'xtick.color':'black','ytick.color':'black','xtick.major.size':2,
 'ytick.major.size':0,'xtick.major.width':.45,'ytick.major.width':.45,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
 'legend.frameon':False,'figure.facecolor':'white','savefig.facecolor':'white'})

def axis(fig, name, x, y, w, h):
 ax=fig.add_axes([x/W,y/H,w/W,h/H],label=name)
 ax.grid(axis='x',color='#E3E8E7',lw=.4,zorder=0)
 ax.set_axisbelow(True);ax.tick_params(pad=2)
 return ax

def rows(ax, labels):
 ax.set_yticks(range(len(labels)),labels);ax.set_ylim(len(labels)-.5,-.5)
 ax.spines['left'].set_visible(False)

def jitter(n, extent):
 return np.linspace(-extent,extent,n) if n>1 else np.zeros(1)

def box(ax,x,values,color,width=.35,mean=True,alpha=.65):
 a=np.sort(np.asarray(values,dtype=float))
 assert len(a) and np.isfinite(a).all()
 q1,med,q3=np.percentile(a,[25,50,75],method='linear');iq=q3-q1
 keep=a[(a>=q1-1.5*iq-1e-14)&(a<=q3+1.5*iq+1e-14)]
 lo,hi=keep.min(),keep.max()
 ax.add_patch(Rectangle((x-width/2,q1),width,q3-q1,
  fc=mpl.colors.to_rgba(color,.18),ec=color,lw=.55,zorder=2))
 ax.plot([x,x],[lo,q1],color=color,lw=.45,zorder=2)
 ax.plot([x,x],[q3,hi],color=color,lw=.45,zorder=2)
 ax.plot([x-width/2,x+width/2],[med,med],color=color,lw=.75,zorder=3)
 for v in [lo,hi]:ax.plot([x-width/5,x+width/5],[v,v],color=color,lw=.5,zorder=2)
 ax.scatter(x+jitter(len(a),width*.32),a,s=3.5,c=color,alpha=alpha,lw=0,zorder=4)
 if mean:ax.scatter([x],[a.mean()],marker='D',s=7,c=color,ec='white',lw=.3,zorder=5)
 return {'n':len(a),'q1':q1,'median':med,'q3':q3,'whisker_low':lo,
  'whisker_high':hi,'mean':a.mean(),'minimum':a.min(),'maximum':a.max()}

def method_axis(ax, labels):
 # Vertical labels preserve every full method name at the same glyph size.
 ax.grid(axis='x',visible=False)
 ax.grid(axis='y',color='#E3E8E7',lw=.4,zorder=0)
 ax.set_xticks(range(len(labels)),labels,rotation=90,ha='right',va='center',
  rotation_mode='anchor',fontsize=5.8)
 ax.set_xlim(-.7,len(labels)-.3)
 ax.tick_params(axis='x',pad=3)
 ax.tick_params(axis='y',length=2)

def legend(fig,handles,x,y,ncol=2,fontsize=5.8):
 return fig.legend(handles=handles,ncol=ncol,loc='center',bbox_to_anchor=(x/W,y/H),
  fontsize=fontsize,handlelength=1,handletextpad=.4,columnspacing=1.1)

def build():
 QA.mkdir(exist_ok=True)
 for item in json.loads((SOURCE/'manifest.json').read_text()):
  assert hashlib.sha256((SOURCE/item['file']).read_bytes()).hexdigest()==item['sha256']
 d={p.stem:pd.read_csv(p,sep='\t',float_precision='round_trip') for p in SOURCE.glob('*.tsv')}
 fig=plt.figure(figsize=(W/72,H/72),dpi=300)
 for letter,x,y in [('a',5,535),('b',269,535),('c',5,378),('d',269,378),('e',5,182),('f',269,182)]:
  fig.text(x/W,y/H,letter,fontsize=10,fontweight='bold',ha='left',va='baseline')
 audit={'source_integrity':'SHA256 verified','no_experiments_rerun':True,'panels':{}}
 t=d['per_task_metrics'];macro=d['macro_summary'].set_index('method')
 assert len(t)==84 and len(macro)==14

 # a: same six retrospectively selected descriptive contrasts as archived.
 ax=axis(fig,'a',65,407,180,100);contrasts=[];labs=[]
 for cell in ['NK cells','T cells CD4+']:
  for donor in ['donor_0','donor_1','donor_2']:
   g=t[(t.cell_type==cell)&(t.donor_id==donor)].set_index('method');s=g.loc[SHRINK,'mae_mean']
   dt=g.loc[[m[0] for m in M6],'mae_mean'].min()-s
   dc=g.loc[['zero','source_mean','source_median'],'mae_mean'].min()-s
   i=len(contrasts);ax.plot([dc,dt],[i,i],color='#ABBAB5',lw=.6,zorder=2)
   ax.scatter([dt],[i],s=12,color=TEAL,zorder=4)
   ax.scatter([dc],[i],s=11,marker='s',color='#8B9A97',zorder=4)
   contrasts.append({'cell_type':cell,'donor':donor,'best_text_minus_scaled':dt,'best_constant_minus_scaled':dc})
   labs.append(('NK' if cell=='NK cells' else 'CD4 T')+' / '+donor.replace('_',' '))
 rows(ax,labs);ax.axvline(0,color='#A8B5B0',lw=.45,ls='--')
 ax.set_xlim(-.0024,.027);ax.set_xticks([0,.01,.02])
 ax.set_xlabel('Baseline MAE − scaled MAE',labelpad=3)
 legend(fig,[Line2D([],[],marker='o',color=TEAL,ls='',markersize=3,label='Best text'),
  Line2D([],[],marker='s',color='#8B9A97',ls='',markersize=3,label='Best constant')],155,523)
 audit['panels']['a']={'tasks':6,'contrasts':contrasts}

 # b: all frozen calibration scores, with already-selected optima.
 scores,sel=d['source_calibration_scores'],d['selected_lambdas']
 colors=['#46788E','#DD8C7A','#9CB51A'];assert len(scores)==126 and len(sel)==6
 for cell,x,name in [('NK cells',300,'NK'),('T cells CD4+',425,'CD4 T')]:
  ax=axis(fig,'b_'+name,x,407,87,100)
  for i,donor in enumerate(['donor_0','donor_1','donor_2']):
   r=sel[(sel.cell_type==cell)&(sel.query_donor==donor)].iloc[0]
   s=scores[scores.task_id==r.task_id].sort_values('lambda_value');assert len(s)==21
   q=s[s.lambda_value==r.lambda_value].iloc[0]
   ax.plot(s.lambda_value,s.equal_direction_mae,c=colors[i],lw=.65)
   ax.scatter([r.lambda_value],[q.equal_direction_mae],color=colors[i],ec='black',lw=.25,s=10,zorder=5)
  ax.set_xlim(-.03,1.03);ax.set_xticks([0,.5,1]);ax.set_xlabel('Scaling factor λ',labelpad=3)
  ax.set_title(name,pad=4)
  if cell=='NK cells':ax.set_ylabel('Reciprocal source MAE',labelpad=3)
 legend(fig,[Line2D([],[],c=c,lw=.8,label=f'Task donor {i}') for i,c in enumerate(colors)],411,533,3)
 audit['panels']['b']={'curve_points':126,'selected_optima':6}

 # c: methods on x, amplitude ratio on y; all original data are retained.
 ax=axis(fig,'c',35,258,210,93);stats=[]
 for i,(method,label) in enumerate(M14):
  groups=[]
  for shift,cell,color in [(-.17,'NK cells',BLUE),(.17,'T cells CD4+',ORANGE)]:
   a=t.loc[(t.method==method)&(t.cell_type==cell),'sd_ratio_of_gene_means'].to_numpy(float)
   assert len(a)==3;groups.append(box(ax,i+shift,a,color,.26,False,.8))
  value=macro.loc[method,'sd_ratio_of_gene_means']
  assert abs(np.mean([g['mean'] for g in groups])-value)<1e-12
  ax.scatter([i],[value],marker='D',s=9,fc='white',ec='#475A61',lw=.5,zorder=6)
  stats.append({'method':method,'groups':groups,'macro':value})
 method_axis(ax,[m[1] for m in M14]);ax.set_ylim(-.025,1.04);ax.set_yticks([0,.5,1])
 ax.set_ylabel('Predicted / measured\ncross-drug SD',labelpad=3)
 legend(fig,[Line2D([],[],ls='',marker='o',c=BLUE,markersize=3,label='NK'),
  Line2D([],[],ls='',marker='o',c=ORANGE,markersize=3,label='CD4 T'),
  Line2D([],[],ls='',marker='D',mfc='white',mec='#475A61',markersize=3,label='Macro mean')],157,366,3)
 audit['panels']['c']={'records':84,'summaries':stats}

 # d/e: same original non-constant comparisons, with all fold observations.
 for panel,frame,methods,y,h,xs,specs in [
  ('d',d['S5_loco_folds'],M10,258,93,[300,426],
   [('mae_mean','MAE ↓',(.128,.227),[.14,.18,.22]),
    ('gene_spearman_equal_dose_mean','DrugOrder ↑',(.057,.122),[.06,.09,.12])]),
  ('e',d['S6_unseen'],M6,84,70,[35,157],
   [('mae_mean','MAE ↓',(.112,.225),[.12,.17,.22]),
    ('gene_spearman_equal_dose_mean','DrugOrder ↑',(-.014,.114),[0,.05,.1])])]:
  assert len(frame)==(39 if panel=='d' else 180);stats=[]
  settings=[('unseen_entity_seen_context','Unseen drug',TEAL),
   ('unseen_entity_unseen_context','Unseen drug + cell line',CORAL)]
  for j,(metric,title,limits,ticks) in enumerate(specs):
   ax=axis(fig,panel+'_'+metric,xs[j],y,90 if panel=='d' else 88,h)
   for i,(method,label,color) in enumerate(methods):
    for shift,setting,c in ([(0,None,color)] if panel=='d' else
     [(-.19,settings[0][0],TEAL),(.19,settings[1][0],CORAL)]):
     subset=frame[frame.method==method]
     if setting is not None:subset=subset[subset.task==setting]
     a=subset[metric].to_numpy(float);assert len(a)==(3 if panel=='d' else 15)
     stats.append({'method':method,'setting':setting,'metric':metric,
      **box(ax,i+shift,a,c,.48 if panel=='d' else .30,alpha=.65 if panel=='d' else .45)})
   method_axis(ax,[m[1] for m in methods])
   ax.set_ylim(*limits);ax.set_yticks(ticks);ax.set_title(title,pad=4)
  audit['panels'][panel]={'source_records':len(frame),'displayed_records':30 if panel=='d' else 180,'summaries':stats}
  if panel=='d':audit['panels'][panel]['unchanged_scope']='The archived panel also omits the nine constant-baseline rows.'
  else:legend(fig,[Rectangle((0,0),1,1,fc=c,label=lab) for _,lab,c in settings],153,185,fontsize=5.5)

 # f: full linear ranges retain both formerly off-scale negative extremes.
 stats=[]
 for dataset,x,limits,ticks,n in [('sciplex',300,(-.121,.008),[-.1,-.05,0],3),
  ('op3',426,(-.089,.007),[-.08,-.04,0],6)]:
  frame=d['S6_state_'+dataset];assert len(frame)==9*n
  ax=axis(fig,'f_'+dataset,x,84,90,70)
  for i,(method,label,color) in enumerate(M9):
   a=np.sort(frame.loc[frame.method==method,'MAE_reduction_with_state'].to_numpy(float))
   assert len(a)==n and np.isfinite(a).all() and a.min()>limits[0] and a.max()<limits[1]
   ax.bar(i,a.mean(),width=.38,color=color,alpha=.23,zorder=2)
   ax.scatter(i+jitter(n,.22),a,s=4,c=color,alpha=.7,lw=0,zorder=3)
   ax.scatter([i],[a.mean()],s=9,marker='D',c=color,ec='white',lw=.3,zorder=4)
   stats.append({'dataset':dataset,'method':method,'n':n,'mean':a.mean(),'minimum':a.min(),'maximum':a.max()})
  method_axis(ax,[m[1] for m in M9])
  ax.axhline(0,color='#9DAAA6',lw=.6);ax.set_ylim(*limits);ax.set_yticks(ticks)
  ax.set_title('sci-Plex 3' if dataset=='sciplex' else 'OP3',pad=4)
  if dataset=='sciplex':ax.set_ylabel('MAE reduction\nwith control state',labelpad=3)
 audit['panels']['f']={'records':81,'excluded_or_clipped_records':0,'axis':'Full linear range','summaries':stats}
 audit['method_comparison_orientation']={'panels':['c','d','e','f'],'x':'Method','y':'Performance'}
 fig.canvas.draw()
 require_matplotlib_panel_alignment(fig,json_out=QA/'Figure_S5.alignment.json',
  overlay_svg=QA/'Figure_S5.alignment.svg',strict=True,
  row_groups=[['a','b_NK','b_CD4 T'],['c','d_mae_mean','d_gene_spearman_equal_dose_mean'],
   ['e_mae_mean','e_gene_spearman_equal_dose_mean'],['f_sciplex','f_op3']],
  exemptions=[{'panels':['a','c'],'checks':['panel-width','horizontal-gutter'],
   'reason':'Single-axis a/c panels are wider than each axis of paired b/d panels.'}])
 target=ROOT/'English/supplement/figures/Figure_S5.pdf'
 fig.savefig(target,dpi=600,pad_inches=0)
 fig.savefig(ROOT/'figure_sources/Figure_S5.svg',pad_inches=0)
 fig.savefig(QA/'Figure_S5.png',dpi=300,pad_inches=0)
 shutil.copy2(target,ROOT/'Chinese/supplement/figures/Figure_S5.pdf')
 (QA/'Figure_S5.data_audit.json').write_text(json.dumps(audit,indent=2,
  default=lambda x:x.item() if hasattr(x,'item') else x)+'\n')
 plt.close(fig);print(target)

if __name__=='__main__':build()
