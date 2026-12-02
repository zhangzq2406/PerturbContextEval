# E08 matched prediction v1 — schema frozen before execution

Experiment root: `N/experiments/e08_prediction_v1` (E). `config.json`,
`input_manifest.json`, `preflight/` and `execution_sealed.json` precede any new
response read/fit. The new producer writes only `E/results/`; existing output is
refused. All arrays use `allow_pickle=False` compatible native numeric/string
dtypes. No filename or method ID contains `/`.

Method order is: four refs `zero, source_mean, source_median, same_drug_source_mean`;
then model order from config, each with `__C,__CK,__K` in mechanism57 or `__C` in
target56; mechanism57 adds `tfidf__C,tfidf__CK,tfidf__K,structured_identity_exposure`;
then `native_morgan_exposure` or `native_target_exposure`; finally model-order
`{model}__fusion_morgan` or `__fusion_target`. Thus 33 and 17, including 29 and13
ridge settings. Registry columns: cohort,method,kind,model,view,native. Contrast
registry: cohort,contrast,left,right,family; left is the focal method, gains positive
for left improvement. Contrasts follow config order with explicit IDs
`{left}__vs__{right}`, deduplicated only if the ordered pair is identical.

For each `results/{cohort}/{heldout}/`:

- `source_atoms.tsv`, `query_atoms.tsv`, `landmarks.tsv`: unchanged selected atomic
  index rows plus `effect_row` identifying original2256 axis; inherited atomic ID order,
  except landmarks use selection order. `gene_panel.tsv`: original3000 rows sorted rank.
- `text_mapping.tsv`: atomic_id,view,text_id,prompt_sha256,prompt_text; all selected
  cohort inputs, C only for target56, C/CK/K for mechanism57.
- `source_response.npz`: source_y float64 (source,3000), atomic_id,
  source_feature_row, original_ensembl_id.
- `kernels/{method}.npz`: source_features float64,query_features float64,
  source_atomic_id,query_atomic_id,landmark_atomic_id; ridge methods only.
- `parameters/{method}.npz`: feature_mean,feature_scale,target_mean,coef float64.
- `feature_audit.json`: TFIDF source vocabulary/IDF/source prompt hashes,
  unique-input/feature counts, method-level zero/constant-column diagnostics.
- `predictions.npz`: predictions float32 [methods,queries,3000], method,
  atomic_id,source_feature_row,original_ensembl_id.
- `truth.npz`: truth float32 [queries,3000],atomic_id,source_feature_row,
  original_ensembl_id. Written after global `predictions_sealed.json` (all6folds/150
  outputs); `scoring_started.json` binds its SHA before the first logical query truth.
- `condition_metrics.tsv.gz`: cohort,heldout_cell_line,method,atomic_id,
  source_entity_key,dose_value,time,mae,rmse,spearman,n_genes,spearman_valid,spearman_n.
- `gene_metrics.tsv.gz`: cohort,heldout_cell_line,method,dose_value,
  source_feature_row,original_ensembl_id,gene_symbol,spearman,spearman_valid,
  spearman_n,n_conditions,pair_order_accuracy,n_pairs.
- `paired_condition_metrics.tsv.gz`: cohort,heldout_cell_line,contrast,left,right,
  atomic_id,dose_value,mae_gain,rmse_gain,spearman_gain (NA iff either undefined).
- `paired_gene_metrics.tsv.gz`: cohort,heldout_cell_line,contrast,left,right,
  dose_value,source_feature_row,spearman_gain,order_gain (shared finite only).

Top-level result tables are long-form, metric names exactly
`mae,rmse,condition_spearman,gene_spearman,gene_order`:

- `dose_summary.tsv`: cohort,heldout_cell_line,method,dose_value,metric,value,
  n_units,n_valid_units,n_na_units,n_children,n_valid_children. Here children are
  unit observations (query atoms or genes), value is their finite arithmetic mean.
- `fold_summary.tsv`: same, minus dose_value; value is equal valid-dose mean,
  children are the4dose means; unit counts summed without claiming independence.
- `macro_summary.tsv`: same, minus heldout_cell_line; value equal valid-fold mean,
  children are the3folds. No cross-cohort macro.
- `paired_dose_summary.tsv`, `paired_fold_summary.tsv`, `paired_macro_summary.tsv`:
  replace method with contrast,left,right,family; value is mean within-unit gain,
  not subtraction of marginal means; same two aggregation levels and counters.

NaN written as `NA`; no undefined correlation is coerced to zero. Counts remain
integer. Each fold summary has 5metrics×method_count rows, full fold total750;
macro250. Paired fold total98×3×5=1470; paired macro490. Dose totals3000 and5880.
Condition total33996; gene total1800000; paired condition total66624; paired gene
total3528000. These are metadata-derived table rows, not an independence claim.
No scientific result-dependent row removal.

Top-level `method_registry.tsv`, `contrast_registry.tsv`, `input_manifest.json`,
`frozen_config.json`, `execution_seal.json`, `predictions_sealed.json`,
`scoring_started.json`, `audit.json`, `output_manifest.json` record all integrity
bindings. Output manifest seals all files except itself; audit status PASS is
producer-only until the independently authored checker accepts every required item.
