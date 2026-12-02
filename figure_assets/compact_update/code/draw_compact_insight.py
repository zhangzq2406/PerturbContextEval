#!/usr/bin/env python3
"""Plot the frozen context-insight source tables; no model fitting or cache reads."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import Bbox
import fitz

for _font in (Path(__file__).resolve().parents[1]/'fonts').glob('LiberationSans-*.ttf'):
    font_manager.fontManager.addfont(str(_font))
MODELS = ['bge_m3','qwen3_0_6b','sapbert','biomedbert','medcpt_article','medcpt_query']
LABELS = ['BGE-M3','Qwen3-0.6B','SapBERT','BiomedBERT','MedCPT Article','MedCPT Query']
LABEL = dict(zip(MODELS, LABELS))
COLORS = dict(zip(MODELS,['#46788E','#78B7C9','#E6D488','#DD8C7A','#9CB51A','#5E8FA8']))
GREY='#8C9993'; GRID='#E6EBEA'; INK='#111111'; POS='#4C8781'; NEG='#D68473'
CMAP=LinearSegmentedColormap.from_list('confirmed_blue',['#F5F7F9','#C3D5E0','#5F8099'])
CONTRASTS=['A549->K562','A549->MCF7','K562->MCF7']
CLABEL=['A549–K562','A549–MCF7','K562–MCF7']
TEXT_METHOD=dict(zip(MODELS,['bge_entity_exposure','qwen3_entity_exposure','sapbert_entity_exposure','biomedbert_entity_exposure','medcpt_article_entity_exposure','medcpt_query_entity_exposure']))
SHRINK='same_drug_source_mean__source_calibrated_zero_shrink'
METHODS=['zero','source_mean','source_median','same_drug_source_mean','identity_exposure','tfidf_entity_exposure','morgan_entity_exposure']+[TEXT_METHOD[m] for m in MODELS]+[SHRINK]
MLABEL={'zero':'Zero','source_mean':'SourceMean','source_median':'SourceMedian','same_drug_source_mean':'SameDrug','identity_exposure':'Identity','tfidf_entity_exposure':'TF-IDF','morgan_entity_exposure':'Morgan',SHRINK:'Shrunk SameDrug',**{v:LABEL[k] for k,v in TEXT_METHOD.items()}}
MCOLOR={m:GREY for m in METHODS}
MCOLOR.update({TEXT_METHOD[k]:v for k,v in COLORS.items()})
MCOLOR.update({'same_drug_source_mean':INK,SHRINK:POS,'morgan_entity_exposure':'#C19D3F'})
plt.rcParams.update({'font.family':'Liberation Sans','font.size':7.5,'axes.labelsize':7.5,'axes.titlesize':7.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,'axes.linewidth':.5,'xtick.major.width':.45,'ytick.major.width':.45,'xtick.major.size':2.2,'ytick.major.size':2.2,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','figure.facecolor':'white'})

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def mm(x): return x/25.4
def clean(ax,axis='x',zero=False):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis=axis,color=GRID,lw=.35,zorder=-10)
    if zero: (ax.axvline if axis=='x' else ax.axhline)(0,color=GREY,lw=.65,ls=(0,(3,3)),zorder=0)
    ax.set_axisbelow(True)

def rowaxis(ax, rows, labels=None):
    ax.set_yticks(np.arange(len(rows)), [LABEL.get(x,x) for x in rows] if labels is None else labels)
    ax.set_ylim(len(rows)-.5,-.5)
    ax.tick_params(axis='y',length=0,pad=3)
    ax.spines['left'].set_visible(False)

class Plots:
    def __init__(self, results, out):
        self.results=Path(results).resolve(); self.out=Path(out).resolve()
        self.coords=[]; self.qa=[]; self.sources=[]
        for x in ['sources','panels','figures','qa','input']: (self.out/x).mkdir(parents=True,exist_ok=True)
        # Rebuilding to a fresh destination remains self-contained in this shipped folder.
        assets=Path(__file__).resolve().parents[1]
        for branch in ['input']:
            (self.out/branch).mkdir(exist_ok=True)
            for src in (assets/branch).rglob('*'):
                if src.is_file() and src.suffix in {'.pdf','.txt'}:
                    dst=self.out/branch/src.relative_to(assets/branch)
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    if src.resolve()!=dst.resolve(): shutil.copy2(src,dst)
        for branch, names in {
          '02_context_interaction':['macro_summary.tsv','per_contrast_rsa.tsv','drug_label_mismatch.tsv','drug_subset_stability.tsv','response_interaction_reliability.tsv','additive_fit_summary.tsv','shift_amplitude.tsv','protocol.json'],
          '01_OP3_shrinkage':['macro_summary.tsv','per_task_metrics.tsv','source_calibration_scores.tsv','selected_lambdas.tsv','protocol.json']}.items():
            dest=self.out/'sources'/branch; dest.mkdir(exist_ok=True)
            for name in names:
                src=self.results/branch/name; dst=dest/name
                if src.resolve()!=dst.resolve(): shutil.copy2(src,dst)
                self.sources.append({'source':str(src),'copy':str(dst.relative_to(self.out)),'sha256':sha(src),'copy_sha256':sha(dst)})
        self.e={x.stem:pd.read_csv(x,sep='\t',float_precision='round_trip') for x in (self.out/'sources'/'02_context_interaction').glob('*.tsv')}
        self.p={x.stem:pd.read_csv(x,sep='\t',float_precision='round_trip') for x in (self.out/'sources'/'01_OP3_shrinkage').glob('*.tsv')}
        self.m=self.e['macro_summary'].set_index('model'); self.pm=self.p['macro_summary'].set_index('method')
        assert self.e['per_contrast_rsa'].shape[0]==18
        assert self.e['drug_label_mismatch'].permutation.nunique()==500
        assert self.e['drug_subset_stability'].subset.nunique()==100
        assert set(self.e['drug_subset_stability'].n_drugs)=={150}
        assert len(self.p['selected_lambdas'])==6
        assert all(x['sha256']==x['copy_sha256'] for x in self.sources)

    def title(self,fig,letter,title,box):
        x,y,w,h=box
        fig.text(x+.011,y+h-.026,letter,fontweight='bold',fontsize=9,ha='left',va='center')
        fig.text(x+w*.54,y+h-.026,title,fontsize=7.5,ha='center',va='center')

    def record(self,figure,panel,series,identity,x,y=None,**extra):
        self.coords.append({'figure':figure,'panel':panel,'series':series,'identity':identity,'x':float(x),'y':None if y is None else float(y),**extra})

    def save(self,fig,name,boxes):
        fig.canvas.draw(); renderer=fig.canvas.get_renderer(); fw,fh=fig.bbox.width,fig.bbox.height
        outside=[]
        for t in fig.findobj(match=matplotlib.text.Text):
            if not t.get_visible() or not t.get_text(): continue
            bb=t.get_window_extent(renderer)
            if bb.x0 < -.75 or bb.y0 < -.75 or bb.x1 > fw+.75 or bb.y1 > fh+.75:
                outside.append({'text':t.get_text(),'bbox':list(map(float,bb.extents))})
        self.qa.append({'figure':name,'width_mm':fig.get_figwidth()*25.4,'height_mm':fig.get_figheight()*25.4,'text_outside_figure':outside})
        assembled_intermediate=name.endswith('_lower') or name.endswith('_top')
        fig_dest=self.out/'panels'/'_assembly' if assembled_intermediate else self.out/'figures'
        fig_dest.mkdir(exist_ok=True)
        for ext in ['pdf','svg','png']:
            buffer=io.BytesIO(); fig.savefig(buffer,format=ext,dpi=600)
            (fig_dest/f'{name}.{ext}').write_bytes(buffer.getvalue())
        W,H=fig.get_size_inches()
        for letter,(x,y,w,h) in boxes.items():
            panel_name=name.removesuffix('_lower').removesuffix('_top')+letter
            pdest=self.out/'panels'/panel_name; pdest.mkdir(exist_ok=True)
            bbox=Bbox.from_bounds(x*W,y*H,w*W,h*H)
            for ext in ['pdf','svg','png']:
                buffer=io.BytesIO(); fig.savefig(buffer,format=ext,dpi=600,bbox_inches=bbox,pad_inches=0)
                (pdest/f'{panel_name}.{ext}').write_bytes(buffer.getvalue())
        plt.close(fig)

    def fig2(self):
        fig=plt.figure(figsize=(mm(183),mm(166)))
        boxes={'a':(0,.505,.5,.495),'b':(.5,.505,.5,.495),'c':(0,0,.5,.505),'d':(.5,0,.5,.505)}
        ax=fig.add_axes([.142,.617,.337,.303]); self.title(fig,'a','Drug-dependent context-shift geometry',boxes['a'])
        n=self.e['drug_label_mismatch'].groupby(['model','permutation'],sort=False).residual_rsa.mean().unstack(0)
        stats=[]
        for i,m in enumerate(MODELS):
            a=n[m].to_numpy(); q=np.quantile(a,[.05,.25,.5,.75,.95]); stats.append({'med':q[2],'q1':q[1],'q3':q[3],'whislo':q[0],'whishi':q[4],'fliers':[]})
            assert np.isclose(q[0],self.m.loc[m,'mismatch_p05'],atol=1e-12)
            self.record('Figure_2','a','observed',m,self.m.loc[m,'residual_rsa_mean_three'],i,mismatch_q05=float(q[0]),mismatch_q25=float(q[1]),mismatch_median=float(q[2]),mismatch_q75=float(q[3]),mismatch_q95=float(q[4]))
        ax.bxp(stats,positions=np.arange(6),vert=False,showfliers=False,widths=.53,patch_artist=True,boxprops={'facecolor':'#DCE2DF','edgecolor':'#9EAAA5','lw':.55},medianprops={'color':GREY,'lw':.8},whiskerprops={'color':GREY,'lw':.65},capprops={'color':GREY,'lw':.65})
        for i,m in enumerate(MODELS): ax.scatter(self.m.loc[m,'residual_rsa_mean_three'],i,s=24,color=COLORS[m],edgecolors=INK,lw=.35,zorder=4)
        rowaxis(ax,MODELS); clean(ax,zero=True); ax.set_xlim(-.013,.033); ax.set_xticks([-.01,0,.01,.02,.03]); ax.set_xlabel('Centered context-shift RSA')
        fig.legend(handles=[Line2D([],[],marker='o',color='none',markerfacecolor=INK,markersize=4,label='Observed'),Rectangle((0,0),1,1,facecolor='#DCE2DF',edgecolor='#9EAAA5',label='Synchronized mismatch')],loc='center',bbox_to_anchor=(.303,.552),ncol=2,handlelength=1.3,handletextpad=.5,columnspacing=1.,labelspacing=.3,fontsize=7.5)

        self.title(fig,'b','Drug-dependent share of context-shift energy',boxes['b'])
        # Three separate context pairs remain visible for every space.  The
        # across-drug centered residual and shared shift partition the energy;
        # the complements below are not an uncertainty interval or a mean.
        ax=fig.add_axes([.6775,.6238,.300,.289575]); spaces=MODELS+['response']; amp=self.e['shift_amplitude'].set_index(['space','contrast'])
        for i,m in enumerate(spaces):
            for j,k in enumerate(CONTRASTS):
                v=float(amp.loc[(m,k),'residual_to_raw_energy']); y=6-i+(.225,0,-.225)[j]
                ax.barh(y,v,height=.175,color=POS,edgecolor='none',zorder=3)
                ax.barh(y,1-v,left=v,height=.175,color='#DCE2DF',edgecolor='none',zorder=2)
                ax.scatter(-.044,y,s=7.5,marker=['o','s','^'][j],color=INK,lw=.4,clip_on=False,zorder=5)
                self.record('Figure_2','b','residual_to_raw_energy',m+'|'+k,v,y,left=0.,right=v,component='drug_dependent')
                self.record('Figure_2','b','shared_to_raw_energy',m+'|'+k,1-v,y,left=v,right=1.,component='shared')
        ax.set_yticks(range(6,-1,-1),[LABEL.get(x,'Measured response') for x in spaces]); ax.set_ylim(-.48,6.48)
        ax.tick_params(axis='y',length=0,pad=12); ax.spines['left'].set_visible(False)
        clean(ax); ax.axhline(.5,color='#D7DDDA',lw=.45,zorder=1)
        ax.set_xlim(0,1.0); ax.set_xticks([0,.25,.5,.75,1]); ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_xlabel('Share of context-shift energy',labelpad=4)
        fig.legend(handles=[Rectangle((0,0),1,1,facecolor=POS,label='Drug-dependent'),Rectangle((0,0),1,1,facecolor='#DCE2DF',label='Shared')],loc='center',bbox_to_anchor=(.8075,.94456),ncol=2,fontsize=7.5,handlelength=1.2,handletextpad=.45,columnspacing=1.25,borderpad=0)
        fig.legend(handles=[Line2D([],[],marker=['o','s','^'][j],color='none',markerfacecolor=INK,markeredgecolor=INK,markersize=3,markeredgewidth=.4,label=CLABEL[j]) for j in range(3)],loc='center',bbox_to_anchor=(.75,.540145),ncol=3,fontsize=7.5,handlelength=.7,handletextpad=.45,columnspacing=.75,borderpad=0)

        self.title(fig,'c','MAE and drug ranking after shrinkage',boxes['c'])
        ax=fig.add_axes([.084,.136,.395,.293]); clean(ax,axis='y')
        ax.set_xlim(.318,.387); ax.set_ylim(.063,.132); ax.set_xticks([.32,.34,.36,.38]); ax.set_yticks([.08,.10,.12]); ax.set_xlabel('MAE (lower is better)'); ax.set_ylabel('DrugOrder (higher is better)')
        # Constants have undefined DrugOrder and are deliberately not plotted as 2D points.
        labelpos={'bge_m3':(.36,.110),'qwen3_0_6b':(.36,.1035),'sapbert':(.345,.0915),'biomedbert':(.319,.0825),'medcpt_article':(.325,.1015),'medcpt_query':(.36,.096)}
        for m in MODELS:
            r=self.pm.loc[TEXT_METHOD[m]]; x,y=r.mae_mean,r.gene_spearman_mean
            ax.scatter(x,y,color=COLORS[m],edgecolors=INK,lw=.35,s=24,zorder=4)
            ax.annotate(LABEL[m],(x,y),xytext=labelpos[m],textcoords='data',fontsize=7.5,ha='left',va='center',arrowprops={'arrowstyle':'-','color':COLORS[m],'lw':.5},zorder=5)
            self.record('Figure_2','c','text',m,x,y)
        old=self.pm.loc['same_drug_source_mean']; new=self.pm.loc[SHRINK]
        ax.annotate('',(new.mae_mean,new.gene_spearman_mean),(old.mae_mean,old.gene_spearman_mean),arrowprops={'arrowstyle':'->','color':POS,'lw':1.05,'shrinkA':4,'shrinkB':4},zorder=2)
        ax.scatter(old.mae_mean,old.gene_spearman_mean,s=30,marker='s',facecolor=INK,zorder=4)
        ax.scatter(new.mae_mean,new.gene_spearman_mean,s=32,marker='D',facecolor=POS,edgecolor=INK,lw=.35,zorder=4)
        ax.annotate('SameDrug',(old.mae_mean,old.gene_spearman_mean),xytext=(0,9),textcoords='offset points',ha='center',fontsize=7.5)
        ax.annotate('Shrunk\nSameDrug',(new.mae_mean,new.gene_spearman_mean),xytext=(-1,10),textcoords='offset points',ha='left',fontsize=7.5,color=POS)
        # The best constant's DrugOrder is undefined; mark its MAE only.
        best_constant=float(self.pm.loc['source_median','mae_mean'])
        ax.axvline(best_constant,ymin=.05,ymax=.17,color=GREY,lw=.5,ls=(0,(1.5,1.8)),zorder=1)
        ax.text(best_constant+.0016,.0710,f'Best constant: {best_constant:.4f}\n(DrugOrder NA)',fontsize=6.3,ha='left',va='baseline',color='#5E6E65')
        self.record('Figure_2','c','same_drug','original',old.mae_mean,old.gene_spearman_mean); self.record('Figure_2','c','same_drug','source_calibrated',new.mae_mean,new.gene_spearman_mean)

        self.title(fig,'d','Task-wise MAE gains after shrinkage',boxes['d'])
        ax=fig.add_axes([.664,.136,.291,.293]); rows=[]
        t=self.p['per_task_metrics']
        for cell in ['NK cells','T cells CD4+']:
            for donor in ['donor_0','donor_1','donor_2']:
                g=t[(t.cell_type==cell)&(t.donor_id==donor)].set_index('method'); s=g.loc[SHRINK,'mae_mean']
                rows.append((cell,donor,float(g.loc[list(TEXT_METHOD.values()),'mae_mean'].min()-s),float(g.loc[['zero','source_mean','source_median'],'mae_mean'].min()-s)))
        for i,(cell,donor,dt,dc) in enumerate(rows):
            ax.plot([dc,dt],[i,i],color='#B7C3BE',lw=.7,zorder=1)
            ax.scatter(dt,i,color=POS,marker='o',s=23,zorder=3); ax.scatter(dc,i,color=GREY,marker='s',s=20,zorder=3)
            self.record('Figure_2','d','best_text_minus_shrink',cell+'|'+donor,dt,i); self.record('Figure_2','d','best_constant_minus_shrink',cell+'|'+donor,dc,i)
        labs=[('NK' if cell=='NK cells' else 'CD4 T')+' / '+donor.replace('donor_','donor ') for cell,donor,_,_ in rows]
        rowaxis(ax,rows,labs); clean(ax,zero=True); ax.set_xlim(-.0024,.027); ax.set_xticks([0,.01,.02]); ax.set_xlabel('Baseline MAE − shrink MAE')
        ax.text(.98,.03,'Positive = improvement',transform=ax.transAxes,ha='right',va='bottom',fontsize=7.5,color=POS)
        ax.legend(handles=[Line2D([],[],marker='o',color='none',markerfacecolor=POS,markersize=4,label='Best task-wise text'),Line2D([],[],marker='s',color='none',markerfacecolor=GREY,markersize=4,label='Best task-wise constant')],loc='upper center',bbox_to_anchor=(.4,-.25),labelspacing=.3,handletextpad=.5)
        self.save(fig,'Figure_2',boxes)

    def s3_lower(self):
        fig=plt.figure(figsize=(mm(183),mm(82)))
        boxes={'b':(0,0,.5,1),'c':(.5,0,.5,1)}
        self.title(fig,'b','Residual alignment and response repeat consistency',boxes['b'])
        ax=fig.add_axes([.142,.392,.32,.448])
        c=self.e['per_contrast_rsa'].pivot(index='model',columns='contrast',values='residual_rsa').loc[MODELS,CONTRASTS]
        im=ax.imshow(c.to_numpy(),cmap=CMAP,vmin=0,vmax=.04,aspect='auto',interpolation='none')
        ax.set_xticks(range(3),CLABEL); ax.xaxis.tick_top(); ax.set_yticks(range(6),LABELS); ax.tick_params(length=0,pad=3)
        for i,m in enumerate(MODELS):
            for j,k in enumerate(CONTRASTS):
                v=c.loc[m,k]; ax.text(j,i,f'{v:.3f}',ha='center',va='center',fontsize=7.5,color='white' if v>.029 else INK)
                self.record('Figure_S3','b','residual_rsa',m+'|'+k,j,i,value=float(v))
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.set_xticks(np.arange(-.5,3),minor=True); ax.set_yticks(np.arange(-.5,6),minor=True); ax.grid(which='minor',color='white',lw=1.); ax.tick_params(which='minor',length=0)
        cax=fig.add_axes([.184,.305,.236,.025]); cb=fig.colorbar(im,cax=cax,orientation='horizontal'); cb.set_ticks([0,.02,.04]); cb.set_label('Centered context-shift RSA',fontsize=7.5,labelpad=1); cb.ax.tick_params(labelsize=7.5,length=2,pad=1)
        rel=self.e['response_interaction_reliability'].set_index('contrast')
        fig.text(.304,.18,'Response rep1 / rep2 (separate diagnostic)',ha='center',fontsize=7.5)
        for j,k in enumerate(CONTRASTS):
            fig.text(.142+.32*(j+.5)/3,.108,f"{rel.loc[k,'interaction_repeat_rsa']:.3f}",ha='center',fontsize=7.5)
            self.record('Figure_S3','b','response_repeat_rsa',k,j,value=rel.loc[k,'interaction_repeat_rsa'])
        self.title(fig,'c','Subset sensitivity and additive text reference',boxes['c'])
        ax=fig.add_axes([.657,.285,.31,.56])
        for i,m in enumerate(MODELS):
            r=self.m.loc[m]; ax.plot([r.subset_stability_p05,r.subset_stability_p95],[i,i],color=COLORS[m],lw=1.2,zorder=1)
            ax.scatter(r.additive_reference_rsa_mean_three,i,s=31,color='white',edgecolor=COLORS[m],lw=1,zorder=3)
            ax.scatter(r.residual_rsa_mean_three,i,s=22,color=COLORS[m],edgecolors=INK,lw=.3,zorder=4)
            self.record('Figure_S3','c','full_cohort',m,r.residual_rsa_mean_three,i,subset_q05=r.subset_stability_p05,subset_q95=r.subset_stability_p95)
            self.record('Figure_S3','c','text_only_additive_reference',m,r.additive_reference_rsa_mean_three,i)
        rowaxis(ax,MODELS); clean(ax,zero=True); ax.set_xlim(-.002,.043); ax.set_xticks([0,.01,.02,.03,.04]); ax.set_xlabel('Centered context-shift RSA')
        fig.legend(handles=[Line2D([],[],marker='o',color='none',markerfacecolor=INK,markersize=4,label='Full cohort'),Line2D([],[],marker='o',color='none',markerfacecolor='white',markeredgecolor=GREY,markersize=4,label='Additive reference')],loc='center',bbox_to_anchor=(.8,.122),ncol=2,fontsize=7.5,handlelength=.7,handletextpad=.4,columnspacing=.8)
        fig.text(.81,.055,'100 × 150 drugs: empirical 5–95%, not CI',ha='center',fontsize=7.5,color='#555555')
        self.save(fig,'Figure_S3_lower',boxes)

    def s5_top(self):
        fig=plt.figure(figsize=(mm(183),mm(155)))
        boxes={'a':(0,94/155,1,61/155),'b':(0,0,1,94/155)}
        self.title(fig,'a','Source-only reciprocal donor calibration',boxes['a'])
        scores=self.p['source_calibration_scores']; sel=self.p['selected_lambdas'].set_index('task_id')
        donorcolors=['#46788E','#DD8C7A','#9CB51A']
        for cell,left in [('NK cells',.085),('T cells CD4+',.59)]:
            ax=fig.add_axes([left,.727,.355,.205])
            for i,donor in enumerate(['donor_0','donor_1','donor_2']):
                task=sel[(sel.cell_type==cell)&(sel.query_donor==donor)].index.item(); s=scores[scores.task_id==task].sort_values('lambda_value'); chosen=sel.loc[task,'lambda_value']; q=s[s.lambda_value.eq(chosen)].iloc[0]
                ax.plot(s.lambda_value,s.equal_direction_mae,color=donorcolors[i],lw=1.,label=donor.replace('donor_','Task donor '))
                ax.scatter(chosen,q.equal_direction_mae,color=donorcolors[i],s=24,edgecolors=INK,lw=.3,zorder=3)
                for _,r in s.iterrows(): self.record('Figure_S5','a','source_calibration_curve',task,r.lambda_value,r.equal_direction_mae,selected=bool(r.selected))
            clean(ax,axis='y'); ax.set_xlim(-.025,1.025); ax.set_xticks([0,.25,.5,.75,1]); ax.set_xlabel('Shrinkage λ'); ax.set_ylabel('Reciprocal source MAE')
            ax.set_title('NK' if cell=='NK cells' else 'CD4 T',fontsize=7.5,pad=3)
        fig.legend(handles=[Line2D([],[],color=donorcolors[i],lw=1,label='Task donor '+str(i)) for i in range(3)],loc='center',bbox_to_anchor=(.51,.641),ncol=3,fontsize=7.5,columnspacing=1.3,handlelength=1.6)
        self.title(fig,'b','Across-drug response amplitude',boxes['b'])
        ax=fig.add_axes([.168,.100,.775,.43]); task=self.p['per_task_metrics']
        for i,m in enumerate(METHODS):
            r=task[task.method.eq(m)].sort_values(['cell_type','donor_id']); vals=r.sd_ratio_of_gene_means.to_numpy(); offsets=np.linspace(-.16,.16,6)
            ax.scatter(vals,i+offsets,s=16,color=MCOLOR[m],alpha=.48,edgecolor='none',zorder=2)
            macro=self.pm.loc[m,'sd_ratio_of_gene_means']; ax.scatter(macro,i,s=28,color=MCOLOR[m],marker='D',edgecolor=INK,lw=.3,zorder=4)
            self.record('Figure_S5','b','macro_amplitude_ratio',m,macro,i)
            for j,(_,s) in enumerate(r.iterrows()): self.record('Figure_S5','b','task_amplitude_ratio',m+'|'+s.cell_type+'|'+s.donor_id,s.sd_ratio_of_gene_means,i+offsets[j])
        rowaxis(ax,METHODS,[MLABEL[m] for m in METHODS]); clean(ax)
        ax.axvline(1,color=GREY,lw=.7,ls=(0,(3,3))); ax.set_xlim(-.025,1.13); ax.set_xticks([0,.25,.5,.75,1.]); ax.set_xlabel('Predicted / measured across-drug SD (gene means, then task macro)')
        fig.legend(handles=[Line2D([],[],marker='o',color='none',markerfacecolor=GREY,alpha=.55,markersize=4,label='Six tasks'),Line2D([],[],marker='D',color='none',markerfacecolor=GREY,markeredgecolor=INK,markersize=4,label='Equal type / donor macro')],loc='center',bbox_to_anchor=(.55,.034),ncol=2,fontsize=7.5,handlelength=1.2,columnspacing=1.)
        self.save(fig,'Figure_S5_top',boxes)

    def assemble(self,name,height,placements,labels):
        doc=fitz.open(); page=doc.new_page(width=mm(183)*72,height=mm(height)*72)
        for source,x,y,w,h in placements:
            child=fitz.open(source); rect=fitz.Rect(x/25.4*72,y/25.4*72,(x+w)/25.4*72,(y+h)/25.4*72)
            assert abs(child[0].rect.width/72*25.4-w)<.002
            assert abs(child[0].rect.height/72*25.4-h)<.002
            page.show_pdf_page(rect,child,0,keep_proportion=True)
        page.insert_font(fontname='LiberationB',fontfile=font_manager.findfont(font_manager.FontProperties(family='Liberation Sans', weight='bold'), fallback_to_default=False))
        for letter,x,y in labels: page.insert_text((x/25.4*72,y/25.4*72),letter,fontname='LiberationB',fontsize=9)
        doc.save(self.out/'figures'/f'{name}.pdf',garbage=4,deflate=True)
        (self.out/'figures'/f'{name}.svg').write_text(page.get_svg_image(),encoding='utf-8')
        (self.out/'figures'/f'{name}.png').write_bytes(page.get_pixmap(dpi=600,alpha=False).tobytes('png'))
        return {'figure':name,'width_mm':183,'height_mm':height,'placements':[{'source':str(s.relative_to(self.out)),'x_mm':x,'y_mm':y,'width_mm':w,'height_mm':h} for s,x,y,w,h in placements],'added_labels':labels}

    def run(self):
        self.fig2(); self.s3_lower(); self.s5_top()
        maps=[]
        maps.append(self.assemble('Figure_S3',164,[(self.out/'input'/'FigS3c.pdf',4.5,0,174,78),(self.out/'panels'/'_assembly'/'Figure_S3_lower.pdf',0,82,183,82)],[('a',1.5,4)]))
        maps.append(self.assemble('Figure_S5',211,[(self.out/'panels'/'_assembly'/'Figure_S5_top.pdf',0,0,183,155),(self.out/'input'/'Fig2d.pdf',0,159,183,52)],[('c',1.5,160.7)]))
        pd.DataFrame(self.coords).to_csv(self.out/'qa'/'plot_coordinates.tsv',sep='\t',index=False,float_format='%.17g')
        (self.out/'qa'/'source_hashes.json').write_text(json.dumps(self.sources,ensure_ascii=False,indent=2)+'\n')
        (self.out/'qa'/'figure_bounds.json').write_text(json.dumps(self.qa,ensure_ascii=False,indent=2)+'\n')
        (self.out/'qa'/'new_panel_map.json').write_text(json.dumps(maps,ensure_ascii=False,indent=2)+'\n')
        assert all(not x['text_outside_figure'] for x in self.qa), 'Text extends outside a figure; inspect figure_bounds.json.'
        print('Saved Figure_2, Figure_S3 and Figure_S5, preserving legacy panel physical dimensions.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root',required=True,type=Path)
    parser.add_argument('--output-root',required=True,type=Path)
    args=parser.parse_args(); Plots(args.results_root,args.output_root).run()

