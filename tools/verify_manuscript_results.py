#!/usr/bin/env python3
"""Verify manuscript values and numerical aggregates from deposited frozen tables.

This check reproduces metric aggregation; it does not rerun raw-data models.
The reference table values are read from the accepted Chinese source bundle.
"""
from pathlib import Path
import argparse,json,re,hashlib,zipfile,collections
import pandas as pd
import numpy as np
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--figshare-root',type=Path,required=True)
parser.add_argument('--manuscript-supplement',type=Path)
parser.add_argument('--report',type=Path,required=True)
args=parser.parse_args()
F=args.figshare_root.resolve();S=F/'source_data'
checks=[]
def ck(name,actual,expected=None,tol=1e-10,source='',criterion=''):
 if expected is None: passed=bool(actual)
 elif isinstance(actual,(float,np.floating)): passed=bool(np.isclose(actual,expected,atol=tol,rtol=0,equal_nan=True))
 elif isinstance(actual,list) and isinstance(expected,list) and all(isinstance(x,(int,float,np.number)) for x in actual+expected): passed=len(actual)==len(expected) and bool(np.allclose(actual,expected,rtol=0,atol=tol,equal_nan=True))
 else: passed=actual==expected
 def val(x):
  if isinstance(x,np.generic):return x.item()
  return x
 checks.append({'check':name,'passed':passed,'actual':val(actual),'expected':val(expected),'tolerance':tol if isinstance(actual,(float,np.floating)) else None,'source':source,'criterion':criterion})
def read(f):return pd.read_csv(S/f,sep='\t')
def matchround(name,a,b,digits,src):ck(name,float(a),b,0.5*10**-digits,src,'matches reported rounded value')
models=['bge_m3','qwen3_0_6b','sapbert','biomedbert','medcpt_article','medcpt_query']
cls=read('main/classification_macro.tsv').query('prompt_type=="P4" and method_key in @models')
for m,k,v in [('biomedbert','dose',.733),('biomedbert','combo_n',.912),('sapbert','duration',.832),('medcpt_article','cell_line',.938),('medcpt_query','cell_type',.999)]:
 a=cls.query('method_key==@m and label==@k').iloc[0].macro_f1_dataset_macro_mean
 matchround('field Macro-F1 '+m+' '+k,a,v,3,'source_data/main/classification_macro.tsv')
 ck('best six encoder '+k,cls.query('label==@k').sort_values('macro_f1_dataset_macro_mean').iloc[-1].method_key,m)
r=read('main/retrieval_macro.tsv').query('method_key in @models')
for prompt,m in [('P1','qwen3_0_6b'),('P2','qwen3_0_6b'),('P3','sapbert')]:ck('retrieval winner '+prompt,r.query('source_prompt==@prompt').sort_values('mrr_macro_mean').iloc[-1].method_key,m)
for fname,metric,expected in [('main/sciplex_dose_accuracy.tsv','dose_accuracy',{'biomedbert':.965,'medcpt_query':.549}),('main/sciplex_identity_retrieval.tsv','identity_hit1',{'biomedbert':.129,'medcpt_query':.997})]:
 d=read(fname)
 # canonical display tables use model/value columns
 mc='model' if 'model' in d else 'method_key'
 vc=metric if metric in d else [c for c in d.columns if c not in [mc,'model_display']][-1]
 for m,v in expected.items():matchround(fname+' '+m,d.loc[d[mc].eq(m),vc].iloc[0],v,3,'source_data/'+fname)
e=read('main/exposure_paired_changes.tsv');ee=e.query('contrast_id in ["E1","E2"]')
ck('exposure paired comparisons',len(ee),36)
for c,acc,ndcg in [('E1',57.8,.0113),('E2',54.9,.0100)]:
 d=e.query('contrast_id==@c');matchround(c+' dose increase percentage points',100*d.delta_dose_accuracy.mean(),acc,1,'source_data/main/exposure_paired_changes.tsv');matchround(c+' excess NDCG increase',d.delta_excess_ndcg_mean.mean(),ndcg,4,'source_data/main/exposure_paired_changes.tsv')
ck('exposure RSA improved count',int((ee.delta_rsa>0).sum()),15)
ck('exposure RSA decreased count',int((ee.delta_rsa<0).sum()),21)
base=read('inherited/s1_base_metrics.tsv'); b=base.set_index(['model','cell_line','view'])
for old,new in [('entity','entity_exposure'),('entity_context','complete_metadata')]:
 if old in base['view'].values and new in base['view'].values:
  delta=b.xs(new,level='view').dose_macro_f1-b.xs(old,level='view').dose_macro_f1
  ck('dose Macro-F1 all improved '+old+'→'+new,bool((delta>0).all()),source='source_data/inherited/s1_base_metrics.tsv')
rsa=read('main/response_rsa_matrix.tsv'); ndcg=read('main/response_ndcg_matrix.tsv'); six=['BGE','Qwn','Sap','Bio','Art','Qry'];rsa=rsa.set_index('dataset_id');ndcg=ndcg.set_index('dataset_id')
for ds,v in {'combo_sciplex':.509,'tian_activation':-.025,'tian_inhibition':.001,'srivatsan_sciplex3':.114,'mcfarland_2020':.117,'kaggle_cross_patient':.055,'norman_2019':.084}.items():matchround('six encoder mean RSA '+ds,rsa.loc[ds,six].mean(),v,3,'source_data/main/response_rsa_matrix.tsv')
for ds,v in {'combo_sciplex':.324,'norman_2019':.312}.items():matchround('six encoder mean NDCG gain '+ds,ndcg.loc[ds,six].mean(),v,3,'source_data/main/response_ndcg_matrix.tsv')
for ds,oh,best in [('srivatsan_sciplex3',.165,.149),('mcfarland_2020',.221,.156)]:
 matchround('one-hot RSA '+ds,rsa.loc[ds,'OH'],oh,3,'source_data/main/response_rsa_matrix.tsv');matchround('best encoder RSA '+ds,rsa.loc[ds,six].max(),best,3,'source_data/main/response_rsa_matrix.tsv')
ck('valid response atoms all9',int(rsa.n_response_atoms.sum()),9054);ck('Combo valid atoms',int(rsa.loc['combo_sciplex'].n_response_atoms),31)
counts=pd.read_csv(F/'records/response_correspondence/07_cross_context/01_pair_authority/WITHIN_CONDITION_CROSS_CONTEXT_DATASET_SUMMARY.tsv',sep='\t')
ck('cross-context condition count',int(counts.cross_context_condition_n.sum()),918);ck('cross-context background pair count',int(counts.within_condition_cross_context_pair_n.sum()),55284)
auth=pd.read_csv(F/'records/response_correspondence/02_input_authority/DATASET_AUTHORITY_WITH_H5AD.tsv',sep='\t');ck('semantic text instance count',int(auth.semantic_instance_n.sum()),186319);ck('valid intervention conditions',int(counts.eligible_condition_n.sum()),5882)
s=read('supplement/S3_identity_gain.tsv')
for view,nr,nh in [('P2',6,11),('P4',5,7)]:
 d=s.query('identity_conditioned_view==@view');ck('identity gain RSA '+view,int((d.delta_rsa_identity_conditioning_mean>0).sum()),nr);ck('identity gain nearest background '+view,int((d.delta_hit_gain_identity_conditioning_mean>0).sum()),nh)
x='context_insight/02_context_interaction/'; mac=read(x+'macro_summary.tsv');pc=read(x+'per_contrast_rsa.tsv');shift=read(x+'shift_amplitude.tsv');cohort=read(x+'cohort.tsv');genes=read(x+'gene_axis.tsv')
ck('context cohort rows',len(cohort),561);ck('context drugs',cohort.source_entity_key.nunique(),187);ck('context common gene axis',len(genes),2099);ck('all18 contrasts positive',int((pc.residual_rsa>0).sum()),18)
matchround('macro residual RSA min',mac.residual_rsa_mean_three.min(),.0146,4,'source_data/'+x+'macro_summary.tsv');matchround('macro residual RSA max',mac.residual_rsa_mean_three.max(),.0272,4,'source_data/'+x+'macro_summary.tsv');ck('six macro RSA exceed mismatch p95',bool((mac.residual_rsa_mean_three>mac.mismatch_p95).all()))
text=shift[shift.space.isin(models)]; response=shift.query('space=="response"')
for name,actual,exp,dig in [('text residual share min',100*text.residual_to_raw_energy.min(),4.2,1),('text residual share max',100*text.residual_to_raw_energy.max(),19.6,1),('response residual share min',100*response.residual_to_raw_energy.min(),88.3,1),('response residual share max',100*response.residual_to_raw_energy.max(),89.0,1)]:matchround(name,actual,exp,dig,'source_data/'+x+'shift_amplitude.tsv')
ck('energy shares recompute',bool(np.allclose(shift.residual_energy/shift.raw_delta_energy,shift.residual_to_raw_energy,rtol=0,atol=1e-14)))
for m in models:
 t=pc.query('model==@m'); v=mac.query('model==@m').iloc[0];ck('context macro recompute '+m,t.residual_rsa.mean(),v.residual_rsa_mean_three)
sp=mac.query('model=="sapbert"').iloc[0];matchround('SapBERT observed residual RSA',sp.residual_rsa_mean_three,.0272,4,'source_data/'+x+'macro_summary.tsv');matchround('SapBERT additive residual RSA',sp.additive_reference_rsa_mean_three,.0279,4,'source_data/'+x+'macro_summary.tsv')
mis=read(x+'drug_label_mismatch.tsv');sub=read(x+'drug_subset_stability.tsv');ck('mismatch permutations',mis.permutation.nunique(),500);ck('subsets',sub.subset.nunique(),100);ck('subset drugs',sub.n_drugs.unique().tolist(),[150])
for m in models:
 u=mis.query('model==@m').groupby('permutation').residual_rsa.mean();v=mac.query('model==@m').iloc[0];ck('permutation p95 recompute '+m,np.percentile(u,95),v.mismatch_p95)
kg=pd.read_csv(F/'records/response_correspondence/08_knowledge_native/03_corrected_p5a/00_authority/CORRECTED_P5A_ELIGIBLE_ATOM_COUNT_AUDIT.tsv',sep='\t');ck('knowledge P5A valid units',int(kg.final_p5a_atom_n.sum()),7188);ck('knowledge excluded units',int(kg.excluded_noneligible_atom_n.sum()),26);ck('knowledge dataset count',len(kg),8)
geo=read('main/mechanism_geometry.tsv');pred=read('main/mechanism_prediction.tsv');ck('mechanism six encoders',geo.model_key.nunique(),6);ck('length balanced per-model permutations',geo.query('variant=="length_balanced_shuffled"').groupby('model_key').size().unique().tolist(),[20])
for metric in ['rsa','excess_ndcg']:
 z=geo.pivot_table(index='model_key',columns='variant',values=metric,aggfunc='mean');ck('correct mechanism beats mismatch mean '+metric,bool((z['correct']>z['length_balanced_shuffled']).all()))
q='context_insight/01_OP3_shrinkage/'; m=read(q+'macro_summary.tsv').set_index('method');t=read(q+'per_task_metrics.tsv');sl=read(q+'selected_lambdas.tsv');cal=read(q+'source_calibration_scores.tsv');ck('OP3 six tasks',t.task_id.nunique(),6);ck('OP3 fourteen methods',len(m),14);ck('OP3 target condition total',int(sl.n_query_primary.sum()),810);ck('OP3 source lambda NK',sl.loc[sl.cell_type.eq('NK cells'),'lambda_value'].unique().tolist(),[.1]);ck('OP3 source lambda CD4',sl.loc[sl.cell_type.str.contains('CD4'),'lambda_value'].unique().tolist(),[.15])
for task,d in cal.groupby('task_id'):
 best=d.sort_values(['equal_direction_mae','lambda_value']).iloc[0];v=sl.set_index('task_id').loc[task].lambda_value;ck('source-only selected lambda '+task,best.lambda_value,v);ck('reciprocal direction average '+task,bool(np.allclose(d.equal_direction_mae,(d.direction_a_to_b_mae+d.direction_b_to_a_mae)/2,rtol=0,atol=1e-14)))
# Reproduce task-level numerical metrics from frozen condition/gene tables.
c=read(q+'per_condition_metrics.tsv');g=read(q+'per_gene_metrics.tsv');key=['task_id','method'];tt=t.set_index(key)
mae=c.groupby(key).mae.mean();rho=g.groupby(key).gene_drug_spearman.mean();std=g.groupby(key)[['prediction_across_drug_sd','truth_across_drug_sd']].mean();A=std.prediction_across_drug_sd/std.truth_across_drug_sd
for col,vals in [('mae_mean',mae),('gene_spearman_mean',rho),('sd_ratio_of_gene_means',A)]:ck('all84 per-task '+col+' recompute',bool(np.allclose(vals.sort_index(),tt[col].sort_index(),equal_nan=True,rtol=0,atol=1e-12)))
for col in ['mae_mean','gene_spearman_mean','sd_ratio_of_gene_means']:
 macro=t.groupby(['method','cell_type'])[col].mean().groupby('method').mean();ck('14 macro '+col+' recompute',bool(np.allclose(macro.sort_index(),m[col].sort_index(),equal_nan=True,rtol=0,atol=1e-12)))
same='same_drug_source_mean';scaled=same+'__source_calibrated_zero_shrink';matchround('SameDrug MAE',m.loc[same].mae_mean,.38,2,'source_data/'+q+'macro_summary.tsv');matchround('ScaledSameDrug MAE',m.loc[scaled].mae_mean,.32,2,'source_data/'+q+'macro_summary.tsv');matchround('relative shrinkage gain %',100*(1-m.loc[scaled].mae_mean/m.loc[same].mae_mean),14.5,1,'source_data/'+q+'macro_summary.tsv');matchround('source median improvement %',100*(1-m.loc[scaled].mae_mean/m.loc['source_median'].mae_mean),1.05,2,'source_data/'+q+'macro_summary.tsv');ck('DrugOrder rank invariance macro',m.loc[same].gene_spearman_mean,m.loc[scaled].gene_spearman_mean)
for method in [same,scaled]:matchround('DrugOrder '+method,m.loc[method].gene_spearman_mean,.12,2,'source_data/'+q+'macro_summary.tsv')
for method,value in [(same,.76),(scaled,.10)]:matchround('amplitude ratio '+method,m.loc[method].sd_ratio_of_gene_means,value,2,'source_data/'+q+'macro_summary.tsv')
piv=t.pivot(index='task_id',columns='method',values='mae_mean');textmethods=[v for v in m.index if any(v.startswith(k) for k in ['bge_','sapbert_','qwen3_','biomedbert_','medcpt_article_','medcpt_query_'])]
ck('scaled beats best text task count',int((piv[scaled]<piv[textmethods].min(axis=1)).sum()),6);ck('scaled beats best constant task count',int((piv[scaled]<piv[['zero','source_mean','source_median']].min(axis=1)).sum()),5)
for method in textmethods:
 ck('text lower MAE than SameDrug '+method,m.loc[method].mae_mean<m.loc[same].mae_mean)
 ck('text higher MAE than all3 constants '+method,bool((m.loc[method].mae_mean>m.loc[['zero','source_mean','source_median']].mae_mean).all()))
 ck('text lower DrugOrder than SameDrug '+method,m.loc[method].gene_spearman_mean<m.loc[same].gene_spearman_mean)
ck('constant DrugOrder remains NA',bool(m.loc[['zero','source_mean','source_median']].gene_spearman_mean.isna().all()))
# Verify actual hashes/catalog, excluding top-level file changes that root may now be making.
catalog=pd.read_csv(F/'manifests/TABLE_CATALOG.tsv',sep='\t');bad=[]
for row in catalog.to_dict('records'):
 p=F/row['path']
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:bad.append(row['path'])
ck('source-data catalog hashes unchanged',len(bad),0)
# Supplementary held-out prediction and measured-state result coverage.
state_sc=read('supplement/S6_state_sciplex.tsv');state_op=read('supplement/S6_state_op3.tsv');unseen=read('supplement/S6_unseen.tsv')
ck('state sensitivity total observations',len(state_sc)+len(state_op),81,source='source_data/supplement/S6_state_sciplex.tsv; source_data/supplement/S6_state_op3.tsv')
ck('state sci-Plex BiomedBERT all3 negative',int((state_sc.query('method=="biomedbert_entity_exposure"').MAE_reduction_with_state<0).sum()),3,source='source_data/supplement/S6_state_sciplex.tsv')
ck('unseen prediction six encoders',unseen.method.nunique(),6,source='source_data/supplement/S6_unseen.tsv')
ck('unseen prediction settings',unseen.task.nunique(),2,source='source_data/supplement/S6_unseen.tsv')
ck('unseen observations per method and setting',unseen.groupby(['method','task']).size().unique().tolist(),[15],source='source_data/supplement/S6_unseen.tsv')
ck('unseen six encoders both settings mean MAE no gain vs Zero',bool((unseen.groupby(['method','task']).mae_improvement_vs_zero.mean()<0).all()),source='source_data/supplement/S6_unseen.tsv')
# Check every displayed numeric cell in supplementary Tables S5 and S6.
if args.manuscript_supplement:
 CN=args.manuscript_supplement.read_text()
else:
 archive=F/'manuscript/source/PerturbContextAlign_Chinese_Complete_20261113.zip'
 with zipfile.ZipFile(archive) as z:
  names=[n for n in z.namelist() if n.endswith('/supplement/supplement.tex')]
  assert len(names)==1, names
  CN=z.read(names[0]).decode('utf-8')
methodmap={'Zero':'zero','Source mean':'source_mean','Source median':'source_median','SameDrug source mean':'same_drug_source_mean','Identity':'identity_exposure','TF--IDF':'tfidf_entity_exposure','Morgan':'morgan_entity_exposure','BGE-M3':'bge_entity_exposure','SapBERT':'sapbert_entity_exposure','Qwen3':'qwen3_entity_exposure','BiomedBERT':'biomedbert_entity_exposure','MedCPT Article':'medcpt_article_entity_exposure','MedCPT Query':'medcpt_query_entity_exposure','Scaled SameDrug':'same_drug_source_mean__source_calibrated_zero_shrink'}
part=CN.split(r'\label{tab:op3_macro}')[1].split(r'\end{tabularx}')[0]
for line in part.splitlines():
 if '&' not in line:continue
 cells=[v.strip() for v in line.replace(r'\\','').split('&')]
 if cells[0] not in methodmap:continue
 method=methodmap[cells[0]]
 for display,col in zip(cells[1:],['mae_mean','gene_spearman_mean','sd_ratio_of_gene_means']):
  val=float(display) if display!='NA' else float('nan')
  ck('Table S6 '+cells[0]+' '+col,float(m.loc[method,col]),val,5e-7,'source_data/'+q+'macro_summary.tsv','source value rounds to displayed 6 decimal places')
datasetmap={'Norman 2019':'norman_2019','Replogle 2022 K562-essential':'replogle_k562_essential','Replogle 2022 RPE1-essential':'replogle_rpe1','Tian 2021 CRISPRa':'tian_activation','Tian 2021 CRISPRi':'tian_inhibition','sci-Plex 3':'srivatsan_sciplex3','McFarland 2020':'mcfarland_2020','OP3':'kaggle_cross_patient','ComboSciPlex':'combo_sciplex'}
aut=auth.set_index('dataset_id');ct=counts.set_index('dataset_id');part=CN.split(r'\label{tab:s5}')[1].split(r'\end{tabularx}')[0]
for line in part.splitlines():
 if '&' not in line:continue
 cells=[v.strip() for v in line.replace(r'\\','').split('&')]
 if cells[0] not in datasetmap:continue
 ds=datasetmap[cells[0]];expected=[int(x.replace(',','')) for x in cells[1:]]
 actual=[int(aut.loc[ds,'semantic_instance_n']),int(ct.loc[ds,'eligible_condition_n']),int(ct.loc[ds,'eligible_response_atom_n'])]
 for col,a,b in zip(['text_instances','valid_conditions','response_atoms'],actual,expected):ck('Table S5 '+ds+' '+col,a,b,source='records/response_correspondence/02_input_authority/DATASET_AUTHORITY_WITH_H5AD.tsv; records/response_correspondence/07_cross_context/01_pair_authority/WITHIN_CONDITION_CROSS_CONTEXT_DATASET_SUMMARY.tsv')

report={'status':'passed' if all(c['passed'] for c in checks) else 'failed','checks':checks,'failures':[c for c in checks if not c['passed']],'scope':'Frozen source tables, manuscript numeric cells and metric aggregation; no raw-array model rerun.'}
args.report.parent.mkdir(parents=True,exist_ok=True)
args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=lambda x: bool(x) if isinstance(x,np.bool_) else x.item() if isinstance(x,np.generic) else str(x)))
print(json.dumps({'status':report['status'],'checks':len(checks),'failures':len(report['failures'])},indent=2))
raise SystemExit(0 if report['status']=='passed' else 1)
