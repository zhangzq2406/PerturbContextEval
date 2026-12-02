# E08 剩余知识输入同 decoder 预测：只读设计与代码可用性核实

日期：2026-09-20。状态：**输入可用、无须重新编码；待 root 冻结科学合同及新 runner 后方可运行。** 本轮没有拟合模型、生成预测、计算科学分数或按既有几何结果选模型/视图。所有旧产物只读，唯一新输出为本报告。

更新：root 要求覆盖原 E08 的 native/fixed-fusion 同 decoder 核心。**第 9 节的 33-settings/17-settings 双共同覆盖矩阵取代第 1、8 节的狭义文本分支范围选项，作为最终设计建议。** 前文保留输入/代码核实和为何不能只凭文本分支声称 E08 闭环的依据；尚未运行新分数。

路径约定：

- `R=${PCA_DEEP_ROOT}`，只读上游。
- `P=${PCA_PLAN_ROOT}`，原科学设计与执行计划。
- `N=${PCA_PAPER_ROOT}`，所有新增配置、代码、运行记录、预测、评分与 QA 的根。

已完整读取 `bio-dataset-qc` 和 `biostatistical-validation`。以下建议据此固定身份/覆盖/训练边界及依赖单位，避免把准入子集、模型数、剂量重复或三次 LOCO 当作独立研究。

## 1. 推荐的最小科学合同

问题限定为：**在固定 decoder、source 响应支持和目标查询完全相同的条件下，向完整 metadata 追加已准入机制文本，是否改善 seen-drug → heldout-cell-line 的响应预测？** K-only 是预定的机制文本单独输入参照，不是与 C 同信息量的编码比较。

推荐主矩阵：6 个现有冻结模型 × 3 输入视图 × 3 LOCO。六模型全部保留，不根据 E08 几何好坏选取；不增加 state、unseen-entity、匿名、新 encoder、学习融合或超参搜索。

| 项目 | 推荐冻结值 |
|---|---|
| 模型 | bge_m3、sapbert、qwen3_0_6b、biomedbert、medcpt_article、medcpt_query |
| 输入 | C=`complete_metadata`；C+K=`complete_metadata+knowledge`；K=`knowledge_only` |
| 队列 | 已验收 57 药 × 3 cell lines × 4 doses，共 684 primary atoms；训练和测试都限制在同一 57 药集合 |
| LOCO | A549、K562、MCF7 分别 heldout，另两条细胞系为 source |
| track | metadata-only；不把目标 A/control state 输入预测；B/reference 真值仅评分使用 |
| source / target | 每折 456 source atoms / 228 target atoms，source 两条线各 228 |
| exposure | 10、100、1000、10000 nM，24 h；每个 fixed target-line × dose 恰有 57 药 |
| 基因 | 复用该 heldout fold 的 source-A-selected 3000 基因及原有顺序，不重选 |
| decoder | 既有 float64 `LandmarkRidge`，alpha=10，256 source-only landmarks，seed=20260914；无调参 |
| 表征 kernel | 输入向量逐行 cosine 到共同 source landmarks；不再加入 state，不复用 E08 RSA 的成对 rank fusion |
| 基线 | zero、source_mean、source_median、same_drug_source_mean，均只由该折 456 source atoms 定义 |
| 主比较 | 每模型 C+K vs C；并报告各方法相对 same-drug source mean 的配对误差变化 |
| 次比较 | K vs C，全部六模型保留；不能解释为“只剔除内部知识”的消融 |

此最小合同有 18 个 ridge settings + 4 references = 22 个 settings；三折共 54 次 ridge fit、66 个 method-fold 预测对象。它完成狭义“知识输入同 decoder 预测”比较，**不自动完成 E08 全部 native/fusion 预测分支**。

## 2. 实际 metadata 与容量支持

本轮从 `R/effects/atomic_effects_v1/atomic_index.tsv` 与 `R/metadata/knowledge_inputs_v1/entity_coverage.tsv` 重新 join：57 个 `admitted_mechanism` 实体的 main-eligible atoms 恰为 684，三条线每剂量都是 57。两新 view 的 rowmap 都恰为 684，atomic ID 和上下文/exposure 完整一致；C 在原 clean registry 也全部存在。每个 target entity × dose 都恰有两条不同 source cell line，时间均 24 h。

沿用旧规则“SHA256(seed|atomic_id) 排序，每药先取一条，再按同一顺序填满 256”，只用这 456 个 source atoms，实际可得到：

| heldout | source lines / atoms | target atoms | landmarks 按 source line | landmarks 按 10/100/1000/10000 nM | genes |
|---|---|---:|---|---|---:|
| A549 | K562=228；MCF7=228 | 228 | K562=125；MCF7=131 | 60 / 66 / 66 / 64 | 3000 |
| K562 | A549=228；MCF7=228 | 228 | A549=115；MCF7=141 | 62 / 65 / 71 / 58 | 3000 |
| MCF7 | A549=228；K562=228 | 228 | A549=116；K562=140 | 65 / 64 / 71 / 56 | 3000 |

每折 256 个 landmark 都是不同 source atomic IDs，覆盖全部 57 药；分配没有额外按剂量/背景平衡，不能在看结果后换成“更平衡”的规则。建议直接保持这一既有确定性规则，所有 views/models 共用同一列身份和顺序。

256 < 456，alpha 严格正，既有 ridge 可合法求解。相同列数给所有方法相同名义参数预算：`256×3000 + 3000 = 771000`（含截距）。但名义预算不是相同有效秩，尤其 K-only 有大量重复，必须报告其 unique-input 数，不能用容量公平之名抹去真实输入碰撞。

原 `fold_gene_panels.tsv` 三折各 3000 行且 source feature ID 唯一。`feature_selection_sealed.json` 明确面板在读取 treated expression 前、仅由非 heldout 细胞系的 A wells 选择，既未使用 target controls，也未使用任何 treated expression。因此 57 药限制不会要求重新选基因；保持旧 source-A 控制面板比另做 cohort-dependent panel 更直接。此项属于 source-only feature selection 权限，不意味着本次 metadata-only predictor 获得目标 control state。

只检查 NPZ header，旧效应 archive 为 `effect_log2fc: (2256,3730), float32`，union feature 3730；每折用原 `union_column` 取 3000，不把 3730 全部当评分轴。没有读取响应数值或计算任何预测分数。

## 3. 现有 vectors 可用，目标 cell-line token 不构成泄漏

本轮重新验证六模型的旧 C 与新 C+K/K NPZ 文件 SHA 对应其已验收记录；全部 684 atoms 的 text ID、prompt SHA join 完整，所取 vectors 有限，知识 vectors 的 L2 范数在既有容差内。六模型旧/新 revision 与冻结模型配置一致：

| model | 维度 | 冻结 pooling | C 唯一文本 / C+K 唯一文本 / K 唯一文本 |
|---|---:|---|---|
| bge_m3 | 1024 | bundled CLS | 684 / 684 / 45 |
| sapbert | 768 | mean | 684 / 684 / 45 |
| qwen3_0_6b | 1024 | bundled last-token，无 instruction | 684 / 684 / 45 |
| biomedbert | 768 | mean | 684 / 684 / 45 |
| medcpt_article | 768 | CLS | 684 / 684 / 45 |
| medcpt_query | 768 | CLS | 684 / 684 / 45 |

C 来源：BGE/SapBERT 在 `R/representations/clean_embeddings_v1/full`，另四模型在 `R/representations/clean_embeddings_v2_additional_four/full`，文件 `{model}__source_name.npz`。C+K/K 来源为 `R/representations/knowledge_embeddings_v1/full/{model}__verified_chembl37_snapshot.npz`，每模型 729 unique input vectors，用准入 rowmap 回到 684 atoms。

**无须重新编码。** 冻结预训练模型按单条允许 metadata 生成 heldout 文本向量，是原设计明确允许的推理操作（科学设计 §5.1、§7.2）。所有 C 文本都含对应真实 `cell line: ...`；该 token 可以是预训练中已知名字，heldout 的含义是其任务扰动响应不进入该 fold 的 fit，不是名字或预训练语义从未出现。不能把这一实验叫严格未知生物实体或完全未见任何目标信息。

安全条件必须继续保持：不能由 target 响应选择 prompt、模型、层、pooling、超参或注释；不能用包含 target rows 的拟合式 scaler/PCA/SVD；landmarks 必须在 source；ridge 的均值/方差/target mean 只在 source。向量自身逐行 L2/cosine 不拟合测试集合统计，允许。

现有独立 encoding audit 已 PASS，锁定 max_length=512；知识文本六模型实际 token maximum 分别为 229、154、195、154、154、154，未截断。每模型三条旧 cache 控制重编码差异最大约 `3.79e-7`，小于预先冻结的 `1e-4`，但**不是 bitwise 一致，也不是对历史权重字节身份的完整证明**。本次复用已锁定产物并保留该既有界限，不重新编码去追求一个事后更优比较。

### K-only 必须显式保留的信息限制

K 文本不含新增药名、dose、time 或 cell-line token；57 药只有 45 种独特机制文本，六模型 numeric vector 的 unique 行数也各为 45。每折 source 中 C/C+K 各 456 unique texts，K 只有 45；target 中 C/C+K 各 228，K 仍 45。

因此，同一机制文本在一个 fold 内必须得到相同预测，包括不同剂量及共享机制文本的不同药。它不能从输入区分剂量或目标细胞身份；其估计对象是该机制文本在训练支持上的响应概括。不要偷偷附加 dose kernel、cell token 或 source entity ID，否则就不再是已冻结 K-only。

应先按 exact numeric input/kernel row 去重计算 cosine 和 query prediction，再广播回原子条件；**不得去重 biological source rows 后 fit**。训练仍保留全部 456 个响应观测及其原权重。这样精确相同的输入不会因矩阵分块造成微小预测差别再变成虚假基因排序；不按看过的分数设 epsilon 合并近似 ties。

## 4. 强基线与 native 的必要程度

### 本子任务不可缺的四个 response references

- `zero`：零效应，MAE/RMSE 仍评分，常向量 Spearman 为 NA，不能换成 0。
- `source_mean` 与 `source_median`：该折 456 条 source 条件逐基因均值/中位数，不能使用旧 1500-source 全队列统计。
- `same_drug_source_mean`：每个 target 条件只取两个 source cell lines 中同 entity、dose、24 h 的响应均值。沿用旧科学对象 `same_drug_dose_mean`，如新命名需显式记录 alias，不改变定义。只有两个 source 值时逐基因 median 与 mean 数学上相同，无须另列一个重复 reference。

### 是否加入 TF-IDF

如果本轮结论仅为“在六个冻结 encoder 中追加已准入机制文本的预测增量”，22-settings 最小矩阵足够。若还要区分新增词语本身与 LLM 编码的特殊价值，建议在运行前另加**现有** TF-IDF 的 C/C+K/K 三个 view settings，总计 25；这不是新神经 encoder，也不增加超参搜索。固定旧参数：word 1–2 grams、min_df=1、max_features=20000、sublinear_tf、lowercase，词表/IDF 仅 fit sorted unique source prompts，不做 SVD。heldout cell 名称在 TF-IDF 中可能 OOV，这是该编码的约束而非许可改用 target 词表的理由。

由 root 现在选定 22 或 25，不在科学分数之后追加更有利的控制。structured identity 可作另一个已存在参照，但不是识别 C+K vs C 配对信息增量的必要新增设置；本轮不扩成旧 29 方法的笛卡尔积。

### 是否加入 native / fusion

对狭义“相同 decoder 下 C+K 相对 C”主问题，native 不是因果式配对输入比较的识别必需条件；它是更强的不同信息来源参照。这里的“配对输入增量”也不能进一步推断机制知识的独立生物学因果作用。

- Morgan 在全部 57 药有来源支持，可在本共同覆盖上预定加一个既有 `(Tanimoto + numeric-dose equality)/2` decoder 参照，不应复用 188 药训练的预测。如果加入，它属于结构信息参照，不是同信息编码质量对照。
- human target 只覆盖其中 56 药。要把它及 fusion 纳入预测比较，必须另冻结 **56 药对所有参与方法同训练/同查询** 的分支（每折 source=448、target=224），不能只删某方法失败的一药，不能填空靶点为零，也不能比较 56 与 57 的未配对均值。
- 先前 E08 几何存档是固定 line × dose 内的 pair similarities/ranks，没有完整 query-to-source landmark 跨 context/exposure 特征。它们不能直接作为本预测器输入；尤其不能把含目标 query 集合的 rank 分布当 source-only 已拟合转换。若之后实现预测 fusion，要先另定 source-landmark kernels、固定变换/权重与共同覆盖，不借用已见几何收益择方案。
- 学习融合是执行计划 E11 的可选扩展，不是本次前置条件。只有两条 source lines，不推荐为这一有界子任务再开训练内权重搜索。

因此建议本轮先完成 **57 药知识同 decoder 子任务**。如 root 希望宣称 E08 native/fusion 的预测部分也全部完成，则必须显式扩大并冻结上述 native/fusion 分支；不能用已完成的关联实验替代它。这个范围选择是需要 root 决定的科学事项，不是缺失输入阻断。

## 5. decoder 复用范围与实际代码障碍

可直接复用 `R/code/landmark_decoder.py` 中 `cosine_similarity`、`LandmarkRidge` 的数学核心和 `R/code/prediction_metrics.py`。前者对 source feature 列使用 ddof=0 mean/std，std < 1e-8 的固定列令 scale=1；fit source Y 的逐基因均值作为不惩罚截距，alpha=10。新 runner 必须保留这些定义。

不能直接执行 `R/code/run_sciplex_prediction_v2.py`：

1. `VIEWS` 只含 entity_exposure / complete_metadata，没有 C+K/K；方法固定为 29 且会运行 state 方法。
2. 主流程 hard-code 2256 metadata、2250 primary、每折 1500/750，而新匹配队列应为 684、456/228。
3. 冻结校验要求与旧 17-method 预测 float32 bitwise regression。新训练队列、source means 和 landmarks 已变，此要求不适用；不能把合法新 C 预测不同误判为故障，也不能放宽旧科学验收本身。
4. 原 loader 只接旧 `source_name` registry；需新增已验收 knowledge rowmap/NPZ 的 exact join，并绑定两个独立上游 PASS。

生产 agent 应在 N 新建薄 runner/config/tests，禁止改 R。可以只读导入 immutable 通用 decoder/metrics，并在运行前关闭 bytecode 写入；不把 legacy runner 整体当训练入口。新的 C/C+K/K 都重新 fit 456 source rows，同一新 landmark axis。**截取旧全队列 C 预测是不公平的训练支持比较，即使其 query 恰好相同。**

建议 fit 函数只接 `source_features, source_y, query_features`，不接 target truth；scorer 另阶段读取封闭真值。保存预测及参数/feature/hash seal 后才进行 scoring，保存真实 `scoring_started` 事件。原压缩 archive 的物理读取不等于 fit 权限，但不能将目标响应传入特征构造、模型选择或 fit。

## 6. 评分与输出最低合同

- 主幅度端点：每 target atom 在该 fold 全 3000 基因的 MAE；RMSE 辅助。配对 improvement 建议统一正值为改善：`error_C − error_C+K`，或 `error_same_drug − error_method`。
- 条件排序：每 target atom 的 across-gene Spearman；NA 保留，报告总 query=228、valid n、paired-valid n，不用仅可算集合抬高方法均值。
- 固定基因扰动区分：在每条 heldout line × dose × 24 h 的 **57 个 unique source entities** 上逐基因 Spearman 和 exact-tie pair-order accuracy；沿用最小 20 药阈值，四剂量均满足。真实排序 ties 排除不区分的 pair；预测 tie 记 0.5。常预测 rho 为 NA，不改成 0。
- 每 gene/dose 先保留原值/NA/分母，按四剂量等权，再按三 heldout lines 等权；三折 gene 面板允许不同，不混合 gene 列成统一未经对齐坐标。相关性改善只用共享有效单位配对，计数与 NA 单列。
- 本共同覆盖每 dose 都57药，condition 全228平均与四剂量等权一致；仍保存 dose-level 表，防止未来漏行被静默掩盖。
- 保存全预测、method/atom/gene/source/landmark axes、fit parameters、source feature statistics、source Y、gene panels、input texts/digests、独立 QA gate、冻结 config/code/input hashes、逐条件/逐基因/配对/分层摘要和失败原因。新结果任何失败保留目录，不覆盖重跑。
- 不新增 p 值或 CI；三 folds 是同一研究、共享药物及 source/target 重用，六 encoders 也非生物重复。知道既有几何方向不使本次新 prediction outcomes 成为前瞻盲法；明确为冻结后执行的回顾性检验。不得依据 geometry、预测得分或可算比例选择 view、dose、genes 或方法。

## 7. 上游 gate 与本轮核实范围

已读取实际 audit 字段并验证绑定；以下是新 runner 应固定的关键锚点（均相对 R）：

| artifact | SHA256 / status |
|---|---|
| `metadata/knowledge_inputs_v1/output_manifest.json` | `a26c50d33537f3cf40e4d4e35539a610e213ab10d67df5a31f85b5446230d2d1` |
| `qa/knowledge_inputs_independent_v1/audit.json` | `1d2b29de1a997ef1dcf7c9f44dc51f9641a62dd5c3a8f121b56f84585e19071f`；`PASS_INDEPENDENT_KNOWLEDGE_INPUTS` |
| `representations/knowledge_embeddings_v1/full/output_manifest.json` | `32ae5fc9384635e83a650a41b59978ac46524f1926dc5fb1a62a49ab09a1b524` |
| `qa/knowledge_embeddings_independent_v1.json` | `4c0c3454c480ab270f0b8b895fed59322e1bd7b1e176d611ae8583a4eff5f03f`；`PASS_INDEPENDENT_KNOWLEDGE_EMBEDDINGS` |
| `effects/atomic_effects_v1/audit.json` | `678d96f575c72383beb08d2c0bd5302d39044007cb76c31c7499eb868c5d002d`；`PASS` |
| `effects/atomic_effects_v1/arrays.npz` | `414e4ed90569dc708cf9ab3baf0df9dd4c83797fdf099bf411d3ad2eb4e875ff`（本轮重新 hash，与 audit 一致；仅读 header，未解释响应值） |
| `effects/atomic_effects_v1/atomic_index.tsv` | `dd774445bc6361d97e1dec50e5cbc7024c513ed47c203673f27aee0492a1c201` |
| `effects/atomic_effects_v1/fold_gene_panels.tsv` | `209687796595fa94ec97f7dbcd62452c57f9e10af9a35854521c59ef9a056119` |
| `effects/atomic_effects_v1/feature_selection_sealed.json` | `87ffd5bef76d838540e160b61c3a1b503b47ccf6610d97f1b057ae49a7e10a75` |
| `representations/clean_embeddings_v1/full/audit.json` | `51da0ed2ba337825969ac7ecae85b7c4c40e8ddf16c2bd56d538cb584ee00671` |
| `representations/clean_embeddings_v2_additional_four/full/audit.json` | `0521155fb6968a1b870a9b64b27f1c1d269391903e9d3fcedd0fe0b28654a5d7` |
| `configs/prediction_six_encoder_v1.json` | `d9ba406092810e9f8335e48a4d4a47fd9c5152558d4cc100bac91e2297f554bc` |
| `code/landmark_decoder.py` | `4ebe0a9d4d4d85076f36da1432fac2089b0c29e05bd9351dbe08c8ff44ff34ba` |
| `code/prediction_metrics.py` | `690d8d09711db134e9747c25517fd66d8d1d5454253613409905262844b56b75` |

计划依据：P 的科学设计 §5.1、§5.3、§6、§7、§8、§9.2，以及执行计划 E08/E11；科学设计 SHA `dee7073f31b243248b617c092f166a1491daaf3d2e64412e604195f4f3118a6c`，执行计划 SHA `83a13deb982eecf60e55eb358b8ced7c68bb347df1aefcb2d51356b4b02aa4b3`。

本轮验证的是输入可用性、实际支持数、metadata-only landmark 可构造性、源代码合同及既有验收绑定，不是新预测 QA，也没有重新独立推理六模型全量 embedding 或重建原始细胞效应。生产前还应重新 hash 全部具体输入并绑定既有 effect/encoding 独立验收。新预测的独立 checker 合同需在分数前冻结；本 agent 保留独立 checker 角色，不担任此轮生产 runner 作者。

## 8. root 待决定与停止点

1. 接受 57 药 / 456→228 / metadata-only / alpha10 / m256 / 原 source-A3000 的匹配训练合同；不复用旧全队列预测。
2. 冻结最小 22 settings，还是预先加现有 TF-IDF 三 views 成为 25；选择取决于拟声称的问题，不取决于任何新分数。
3. 本轮仅完成知识输入预测子任务，还是另立 native/fusion 预测分支；后一选择不能由现有 E08 关联 PASS 代替。

没有发现需要新 raw 数据、重新编码、换模型或降低准入标准的阻断。**在 root 审核并冻结以上选择、新生产配置及独立 checker 合同前，停止于设计/代码可用性结论，不运行科学预测。**

## 9. root 指定的最小 E08 预测闭环：兼容性与可行性复核

**结论：科学上相容、实际输入完整；建议采用。** 它补齐原执行计划 E08 的“原生先验、知识与固定融合；共同覆盖；相同 decoder”，不增加学习权重、state、unseen-entity 或 encoder。主要图仍用已批准的 geometry panels，新的同 decoder 预测闭环先作为精简 SI 表及有界结果陈述；不能预先承诺预测一定改善。

### 9.1 两个分别 matched 的矩阵

| cohort | 设置 | n settings | ridge settings | 每折 source → target |
|---|---|---:|---:|---|
| mechanism57 | 六模型 C/C+K/K（18）；TF-IDF 三 views（3）；structured identity/exposure（1）；Morgan+exposure（1）；六模型 fixed(C, Morgan+exposure)（6）；四 references（4） | 33 | 29 | 456 → 228 |
| target56 | 六模型 C（6）；nativeTarget+exposure（1）；六模型 fixed(C, target+exposure)（6）；同四种定义的 references（4） | 17 | 13 | 448 → 224 |

每个 cohort 都运行 A549、K562、MCF7 三折；合计 126 次 ridge fit / 150 个 method-fold 预测对象。四 references 的**定义相同而训练统计按当前 cohort 重算**，不是把 57 药 source mean/median 搬到 56 药；同药均值也重新检查每个 query 的两条 source 身份。C 在两个 cohort 各自 fit，不把57训练的C截取为56训练的C。

两 cohort 是一个研究内的重叠实体集合，不是两个独立研究，也不应形成不区分覆盖的跨 cohort 总榜。57 集合只比 56 多 `Iniparib (BSI-201)`（`localentity:6286353b35f2d03c954476a4`），这是既有准入差异，不由结果选取。

本轮重新检查 target56 实际为 672 atoms；每个 line×dose 恰56药；每折 source448、target224，所有 target 都有两个可比 source；gene_min_n=20 的四剂量端点均可支持。72 个 human target IDs、126 条实体–target 成员记录覆盖这56药，集合大小1–15，无空集；靶点对象不解释为72个基因。Morgan57 恰57条不同且非零的2048bit指纹，来源文件 SHA 与既有 PASS 一致。

target56 复用 m256/source-only旧hash分配的实际支持如下（不作事后再平衡）：

| heldout | landmarks 按 source line | landmarks 按 10/100/1000/10000 nM |
|---|---|---|
| A549 | K562=127；MCF7=129 | 63 / 64 / 66 / 63 |
| K562 | A549=115；MCF7=141 | 62 / 65 / 70 / 59 |
| MCF7 | A549=116；K562=140 | 66 / 62 / 71 / 57 |

两 cohort 每 fold 仍使用同一旧 source-A 3000 gene panel、alpha10、seed20260914；每个 cohort 内共享其256 landmark IDs/顺序。可以有不同 cohort 的不同 landmarks，因为其 source 支持不同；不能把这差异误写成模型单独选择。

### 9.2 精确 kernel 合同

以下所有 `i,j` 均指当前 cohort 的 condition 与该 fold 的 source landmark；native 原料与元数据来源冻结。定义：

```text
C(i,j) = cosine(frozen_complete_vector_i, frozen_complete_vector_j)
D(i,j) = 1[dose_i == dose_j]                 # 规范数值 nM；24 h 固定
P_M(i,j) = Tanimoto(binary_full_source_Morgan_i, Morgan_j)
P_T(i,j) = Jaccard(nonempty_human_target_set_i, target_set_j)
N_M(i,j) = (P_M(i,j) + D(i,j)) / 2
N_T(i,j) = (P_T(i,j) + D(i,j)) / 2
F_M(i,j) = 0.5 * (C(i,j) + 1) / 2 + 0.5 * N_M(i,j)
F_T(i,j) = 0.5 * (C(i,j) + 1) / 2 + 0.5 * N_T(i,j)
```

C+K、K、各 TF-IDF view 和 structured identity/exposure 继续各用自己的 direct cosine kernel，不把 C 仿射项扩展成额外独立方法。structured baseline 复用 source-vocabulary drug-one-hot + dose-one-hot；当前 seen-drug/seen-dose 条件都在 source 词表内，不输入 cell/state。所有 ridge 在**组合 kernel 形成后**，使用相同 source-only列标准化和相同目标中心化，不把各 component 先独立 z-score 再融合。

固定0.5权重是在规定数值范围上等权，并不保证同等方差、同等有效秩、同等信息量或同等生物贡献。native+exposure 是结构/靶点相似性与剂量相等的加性 kernel，不是显式 drug×dose interaction；fusion 是固定表示混合，不能称 learned fusion 或机制模型。

此合同不依赖 target response，也不对所有 query candidates 排序/取分位，保留 source-landmark预测接口。它**不同于已完成 E08 关联实验的 strict-upper rank fusion**，两者应分别命名，例如 `fixed_kernel_fusion` 与 `fixed_rank_geometry_fusion`。原升级计划只要求预定固定等权而未锁死预测融合公式，因此该区别不与原批准计划冲突；但必须在本次分数前单独冻结，不能声称复现原 rank 融合的预测表现。

### 9.3 C 仿射等价：需要精确限定的一处细节

对非退化列，`C'=(C+1)/2` 的 source mean/std 同时作正仿射变换，因此 source 标准化后的值在精确算术下与 C 相同。常量列也都中心化为零。因此把 C 映到 [0,1] 再与 native kernel 混合，是合法的事先约定尺度转换。

但现有 `LandmarkRidge` 对 std < 1e-8 设置 scale=1：极小非零方差列在缩放后可能跨越该阈值，且阈值两侧/都被保护的列不保证上述严格等价；普通浮点运算也不保证 bitwise 相同。**建议 standalone C 保留旧 raw cosine，只有 fusion 内使用 `(C+1)/2`，保持旧 decoder数值规则，不改阈值。** 新 synthetic tests 应覆盖正常列、常量列与临界 std；如保存 C→仿射诊断，只报告实际误差/阈值触发情况，不自动修复、不据结果调 epsilon。这不是科学不可行阻断，只是不得作无条件“与原C数值完全等价”的声明。

### 9.4 必须完整保留的三类配对及解释

- mechanism57 的六个 `C+K vs C` 是机制文本增量主比较；六个 `K vs C` 和既有 TF-IDF 三 views 说明输入/编码边界，不选最优 model/view。
- 在 mechanism57，六个 `fusion_M vs C`、六个 `fusion_M vs native_M`，并保留六个 `native_M vs C`；在 target56 同样保留三类完整对照。这样不会把胜过较弱组件说成融合提供额外价值。
- 每 cohort 的所有方法都对照 same-drug source mean；zero/source mean/median 保留全端点和 NA 计数。MAE 改善、condition rho、fixed-dose gene rho 与 pair-order 的正负方向按第6节冻结，不从已有 geometry 方向推断未来 prediction 方向。
- 跨 cohort 分别报告，不能直接用 target56 与 Morgan57 的分数差选择更优资源；此处 Morgan57 也不同于先前 geometry 的 Morgan188范围。保持 exact common-row comparisons、同gene轴、同 source 支持、同 m/alpha/seed。

推荐 root 将本节矩阵、kernel公式、非退化仿射限定及三类配对固化成新的生产 JSON，并在分数前冻结独立 checker 的 axes/全预测/参数/基线/指标/配对验证范围。至此无额外数据或模型阻断；**本轮仍只做 metadata与代码可用性核实，不启动任何 fit、预测或评分。**
