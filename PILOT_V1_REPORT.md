# LoopLens Pilot v1 报告

**Shared Weights, Shared Semantics? Probing Cross-Iteration Alignment in Looped Transformers**

模型：`ByteDance/Ouro-1.4B@574fa66` ｜ 日期：2026-12-18 ｜ 性质：**探索性 pilot**，非预注册确认性研究。
所有数字来自 `results/pilot_v1/`（CSV/Markdown/per-sample），图在 `figures/`（PDF+PNG）。
未完成或不能下结论的项目标为 **NOT RUN** / **INCONCLUSIVE**。

---

## 1. Executive Summary

本轮在 Ouro-1.4B（24 层 × 4 loops，权重共享）上完成了 P0–P3 全部和 P4 的大部分：hook 审计（A–J 全部通过）、4 个域的跨 loop probe、
低秩 ridge-RRR editor 的跨 loop 迁移、随机 codebook 因果干预（weekday/month/symbol/integer，每域 300 个 test worlds）、几何分析、
以及基于 WikiText 的任务无关对齐（A0–A6，句子 reader 评估 + weekday/month 因果评估）。共用 **1.69 / 16 GPU-h**。

主要发现（均为探索性）：

1. **“可读”在 loop 间基本共享，“可写”不共享。** P1 处线性 probe 跨 loop 迁移良好（weekday 最大 gap 8 pp，目标中心化后 ≤ 3 pp；month 17 → 0.8 pp），
   但同一批语义编辑在因果 codebook 任务中跨 loop 直接迁移大幅失败：post-norm、loop 1–3 合并，native vs 直接迁移
   weekday **96.6% vs 64.3%**、month 99.0% vs 81.5%、symbol 98.7% vs 85.3%（integer gated 93.6% vs 83.8%），最差对（weekday L1→L3）只有 21.6%。
   72 个“目标为 loop 1–3”的有序对中 13 个满足情形 B（probe gap ≤ 5 pp 且 editor gap ≥ 20 pp），覆盖 3 个域。
2. **结构是“loop 1 vs 后期 loop”，不是均匀漂移。** loop 2–4 在几何上非常接近（CKA 0.95–0.99、类中心主角 5–16°），loop 1 是离群点（CKA 0.85–0.89、主角 27–32°、范数小约 40%）。
   进入 loop 1 的失败大多是**尺度失配**：单个标量（A2，WikiText 上的 RMS 比）就把 weekday L2→L1 从 43% 提到 81%、month L4→L1 从 42% 提到 95%；
   从 loop 1 出发到 loop 3 的失败则**任何任务无关对齐都修不好**（weekday 22% → ≤ 25%）。
3. **失败发生在写入点，不是被下游覆盖。** 直接迁移失败中，编辑位点上同格式 reader 就读不出目标（类型 2：weekday 27.4% 的运行）远多于“局部成功但输出不变”（8.3%）；
   先可解码后被覆盖的比例平均 ≤ 3.2%（单个编辑位点最高 6.6%）；native 与 full-patch 编辑在之后每个 loop 都持续存在。
4. **任务无关对齐没有超出标量的增益（情形 D 不成立）。** WikiText 拟合的 Procrustes（A4）、ridge（A5）、对角（A3）在句子和因果测试中都不提升甚至破坏编辑；
   最好的低秩 A6 只在 month 因果测试中恢复 63%，与标量 A2（60%）配对差仅 +0.5 pp [0.3, 0.7]；weekday 中 A6 比 A2 差 13 pp。
5. **评估方式很关键。** 句子 + 冻结 reader 的“编辑成功率”远高于因果成功率（loop 2–4 之间 reader ≈ 98–100%，因果 82–98%）；在 Stage 1 句子上拟合的 post-norm editor 换到 codebook 格式
   （同一 loop）也只剩 18–81%，即 post-norm 编辑方向本身强烈依赖格式。

结论：**Go（有条件）**——值得继续，但研究重点应从“找一个无监督语义坐标旋转”转向“可读性/可写性分离，以及早期 loop 到后期 loop 的编辑不可迁移性的机制”。

---

## 2. 研究问题和动机

Looped Transformer 在每次迭代（loop）中重复使用同一组权重。权重共享本身并不保证不同 loop 的隐藏状态处于
同一个“语义坐标系”：同一组线性层可以把不同分布的输入映射到不同区域。如果坐标系确实共享，那么在一个 loop
训练的线性 probe/低秩 editor 应能直接用于其他 loop；如果不共享，就需要显式对齐，或者说明“可读”与“可写”分离。

| RQ | 问题 | 本轮对应实验 |
|---|---|---|
| RQ1 | 每个 loop 的语义信息是否线性可解码？ | Stage 2 within-loop probe |
| RQ2 | 表示是否跨 loop 可迁移？ | Stage 2 cross-loop probe（A–E 预处理） |
| RQ3 | 编辑操作是否跨 loop 可迁移？ | Stage 3（reader 判定）+ Stage 4（因果 codebook） |
| RQ4 | 简单、任务无关的对齐能否恢复失败的迁移？ | Stage 6（WikiText 无标签对齐，A0–A6） |
| RQ5 | 失败来自坐标错位、分布偏移、信息缺失还是下游覆盖？ | Stage 2 centering、Stage 4 失败分型 + 存活追踪、Stage 5 几何 |

---

## 3. 实际模型配置

| 项 | 值 |
|---|---|
| 模型 | `ByteDance/Ouro-1.4B`，revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`（HF cache 中首次下载一次，之后全部离线 `HF_HUB_OFFLINE=1`） |
| 结构 | 24 个 sandwich-norm decoder layer × 4 loops，d = 2048，vocab 49152，1,434,652,673 参数（含 early-exit gate） |
| 每个 loop 结束 | `h = norm(h)`（共享 RMSNorm）；post-norm 状态既是 loop t 的 readout 输入，也是 loop t+1 的输入 |
| 推理策略 | 始终跑满 4 loops：`exit_at_step=3`，`use_weighted_exit=False`，`use_cache=False`，`model.eval()`；使用最后一个 loop 的 readout |
| 精度 | BF16 推理，捕获状态存 FP32；线性代数在 CPU 上用 FP32/FP64 |
| 注意力 | `sdpa`；B300 上 cuDNN SDPA 不可用，`torch.backends.cuda.enable_cudnn_sdp(False)`；TF32 关闭 |
| 软件 | torch 2.11.0+cu128，transformers 4.54.1（模型卡要求 <4.56，仅装在项目 `.venv`），驱动 615.71.09 |
| 硬件 | 1× NVIDIA B300 SXM6 AC / job，全部通过 Slurm `sbatch`（B300q） |
| 权重 | 从未修改；无 fine-tune、无预训练 |

阅读 remote code 后的关键事实（详见 `MODEL_AUDIT.md`）：logit 选择顺序为 `exit_at_step` → `exit_threshold`（config 默认 1.0）
→ `use_weighted_exit`；因为默认阈值 1.0，默认调用本来就用第 4 个 loop（exit 直方图 [0,0,0,75]），与 `exit_at_step=3` 完全一致（max diff 0）。
手工计算的加权混合 readout 与最终 readout 不同（max 2.62，top-1 一致率 0.987），说明我们确实关闭了一条真实存在的路径。
每个 loop 的 `lm_head(post-norm)` 与最终 top-1 的一致率为 0.41 / 0.59 / 0.79 / 1.00；post-norm 中位范数 20.9 / 30.2 / 41.5 / 41.9。

**位点（sites）**：loop t ∈ {1,2,3,4} × 相对层 {6,12,18,24}（层 24 输出 = pre-norm）+ 每个 loop 的 post-norm，共 20 个；
另有输入 embedding 作词汇基线。**Loop-4 post-norm 只作终端对照，从不与 loop 1–3 合并统计。**

---

## 4. Hook 和干预正确性验证

全部测试在 Slurm job 86270/86271 上运行，**0 FAIL**（`MODEL_AUDIT.md`，`results/pilot_v1/stage0/audit.json`）。

| 测试 | 结果 |
|---|---|
| A 官方 forward vs 带 hook forward；官方 vs 独立 loop 重实现 | max abs logit diff = 0，top-1 一致 1.000 |
| B/C 恒等 replace、零 add、恒等 fn（6 个位点 × 3 种模式） | 全部 0 |
| D 单样本 vs batch（右 padding） | BF16 max 0.25（rel 1%，top-1 1.0；BF16 vs FP32 本身差 0.19）；FP32 9.2e-5 |
| E hook 计数 / 顺序 / 位点身份 | 每层与 norm 每次 forward 恰好触发 4 次；顺序 (1,1)…(1,post),(2,1)…正确；20 个位点捕获值与重实现完全相同（0） |
| E pre-norm vs post-norm | loop-4 层 24 输出范数 24.5 vs post-norm 42.3；`lm_head(post4)` 精确复现 logits |
| F 局部性 | 编辑一行一位置 p：其他行 0；编辑前位点 0；位置 < p 为 0；≥ p 改变；加性 delta 恢复相对误差 0.0016 |
| G 清理 | 正常结束与异常退出后已注册 hook 数均为 0 |
| H 无状态泄漏 / 共享引用 | 编辑后 clean 重跑差 0；重复行只改被编辑行 |
| I early-exit 控制 | 见 §3 |
| J toy 网络（FP64 带因果 token mixing 的玩具 looped net） | `tests/test_toy_hooks.py` 9 passed |

额外单元测试：`tests/test_rrr.py`（ridge-RRR 闭式解满足秩约束、优于 LBFGS 暴力搜索与朴素截断、满秩等于 ridge；2 passed），
`tests/test_align.py`（1 passed）。Stage 4 中 query 后缀多位置 patch 精确复现反事实 prompt 的 code logits（max diff 0.0）。

---

## 5. 数据及划分

**Stage 1 句子数据**（`data/stage1/*.jsonl`，manifest `manifests/stage1_manifest.json`，含每个 split 的 hash；测试集锁定）。

* 域：Weekday（7 类）、Month（12）、Integer 0–19（20）、12 个任意符号词（Apple … Willow），编辑目标为一个显式随机 12-cycle（seed 20261218）。
* 每个域 32 个显式模板族（{X} 在从句末尾），按**模板族**划分 18/6/8（train/val/test），测试模板全部未见。
  每个场景（scene = 模板 + lead-in + 姓名/城市）枚举全部类别，因此 (scene, c) → (scene, succ(c)) 构成最小对，前缀在 100% 样本中逐 token 相同。
* 位置：P1 = 语义词最后一个 token；P2 = 固定中性后缀 “, according to the notes.” 的最后一个 token。
* 隐式子集（weekday、month）：12 个族（“Today is {X}. Tomorrow is”等），族级划分 7/2/3，标签 = 后继；位置 P1 与 Plast（最后一个 prompt token）。

| 域 | train | val | test | 隐式 train/val/test |
|---|---|---|---|---|
| weekday | 1260 | 336 | 672 | 245 / 70 / 105 |
| month | 1296 | 360 | 672 | 336 / 96 / 144 |
| integer | 1440 | 360 | 800 | — |
| symbol | 1296 | 360 | 672 | — |

Tokenization：weekday、month、symbol 的带前导空格词均为单 token；integer 为多 token（“ 17” → [‘ ’,‘1’,‘7’]），因此 integer 的 P1 只看到末位数字（输入 embedding 基线最多 50%）。

**Stage 4 codebook 数据**：每个 world 一个随机双射（类别 → 23 个大写字母 code 中的单 token），
100 个 calibration worlds 只用于选模板；240 个 editor-train worlds（192 拟合 / 48 验证）；300 个独立 test worlds。
**Stage 6 语料**：WikiText-103 raw train（CC BY-SA 3.0），排除包含首字母大写 weekday/month 名或模板片段的文档（14,908 中排除 13,408），
1500 篇 × 16 个 token 位置；按文档划分 19,200 / 4,800 对（align-train / align-val）。

---

## 6. Cross-iteration probe results（Stage 2，Fig. 1）

Ridge one-vs-rest probe（α 只在源位点的 validation 上选）；种子 42/43/44 = 80% 训练场景子采样；95% CI 为测试场景 cluster bootstrap（2000 次）。
Gap = 目标位点 native probe 准确率 − 迁移 probe 准确率。“raw” = 直接迁移；“tgt_ctr” = 用目标 loop 的**无标签**训练均值做中心化（无标签目标校准，与直接迁移分开报告）。

![Fig 1](figures/fig1_probe_transfer_heatmaps.png)

**post-norm，显式句子（%）**

| 域 | 位置 | within-loop 均值 | cross-loop 均值（raw） | 最差 cross（raw） | 最大 gap raw → tgt_ctr |
|---|---|---|---|---|---|
| weekday | P1 | 99.6 | 97.3 | 91.1（L4→L1） | 8.0 → 2.7 pp |
| month | P1 | 99.9 | 98.1 | 82.2（L4→L1） | 17.4 → 0.8 pp |
| integer | P1 | 97.0 | 92.7 | 80.2（L4→L1） | 19.1 → 7.0 pp |
| symbol | P1 | 100 | 100 | 100 | 0 → 0 |
| weekday | P2 | 53.8 | 32.9 | 20.6 | 58.9 → 54.3 pp |
| month | P2 | 39.7 | 25.0 | 9.8 | 48.4 → 47.0 pp |
| integer | P2 | 18.1 | 12.1 | 7.3 | 15.4 → 11.3 pp |
| symbol | P2 | 88.6 | 64.1 | 9.8 | 54.8 → 39.2 pp |

* **RQ1**：P1 处所有域、所有 loop 都 ≥95% 可解码；但 **输入 embedding 在 P1 已有 100%（weekday/month/symbol）**——P1 probe 读的是词汇身份，不能当作“语义计算”的证据。
  P2（信息需经注意力搬运到后缀 token）within-loop 准确率随 loop 上升（weekday 41 → 33 → 60 → 82%，month 21 → 22 → 49 → 67%，symbol 65 → 90 → 100 → 100%），integer 在 P2 基本不可解码（14–24%，机会 5%）。
* **RQ2**：P1 的跨 loop 迁移几乎都很好，损失集中在 **loop 1 ↔ 其他 loop**（尤其 L4→L1），且**目标中心化恢复大部分损失**（month 17.4 → 0.8 pp）。
  这是“均值偏移”型损失，而不是需要旋转的坐标错位。P2 的跨 loop 迁移很差，中心化几乎不救（weekday 58.9 → 54.3 pp）——但 P2 本身 within-loop 就弱，
  且晚期 loop 才“写入”信息，所以这更像**信息在不同 loop 中逐步构建（信息缺失）**而不是坐标问题。
* 层 12（loop 内部、pre-norm 残差流中段）：P1 几乎全部 100%，cross-loop gap ≈0（integer 最大 10 pp）。
* 控制：shuffled-label 与 majority 处于机会水平（weekday 13.3% vs 14.3%）；seen-template vs unseen-template 在 P1 无差异（weekday it1_post 1.000 vs 0.993，其余 post/L12 位点 1.000 vs ≥ 0.993）；
  logistic regression（标准化）与 ridge 结论一致（P1 cross 98.9–100%）。
* 隐式 prompt（Plast，标签 = 后继）：within-loop post 95.4%（weekday）、88.9%（month）；cross-loop 均值 80.5 / 80.7%，**强烈不对称**：
  在 loop 4 训练、在 loop 1 测试只有 31%（weekday）/ 41%（month），weekday loop 3/4 → loop 2 也只有 66%；反向（loop 1 训练、后期测试）weekday 98–99%、month 85–92%；中心化把最差格提到 67% / 62%。
  因为答案是被提及词的双射，probe 无法区分“答案已算出”与“只是保留了被提及词”。因此加做了**每个 loop 的 lm_head readout**（`implicit_loop_readout.csv`）：
  在类别 token 中，答案为 argmax 的比例（loop 1→4）weekday 77.1 / 85.7 / 87.6 / 89.5%，month 53.5 / 66.0 / 61.1 / 66.7%；被提及词为 argmax ≤ 8.3%。
  也就是说，模型自己的 readout 在 loop 1 已经偏向答案，后续 loop 主要在细化。

---

## 7. Cross-iteration editor results（Stage 3，reader 判定）

Editor：E_i(h) = h + U_iV_iᵀh + b_i，用**精确 ridge reduced-rank regression**闭式拟合（白化 + SVD，单元测试验证最优性）。
λ 按秩在源位点 validation MSE 上选（λ 网格扩到 100 的敏感性分析 `stage3/sensitivity_lamwide/` 选出的 λ 从不 > 1，结果逐位相同）。
成功 = 目标位点冻结的 clean reader 把编辑后状态判为后继类。参考秩 N−1（weekday 6、month 11、integer 19、symbol 11）。
直接迁移 = 在 loop i 训练的 editor 原样作用于 loop j，不使用 loop j 的任何标签。完整表：`stage3/editor_diagnostics.md`、`editor_transfer_paired.csv`。

**post-norm，P1，秩 N−1，三种子平均（%）**

| 域 | native（L1 / L2 / L3 / L4） | 直接迁移：进入 L1 的 gap | 从 L1 出发的 gap | L2–L4 之间的 gap |
|---|---|---|---|---|
| weekday | 90.2 / 99.3 / 99.1 / 100 | 19.9 pp | 17.9 pp | 0.6 pp |
| month | 95.8 / 99.3 / 99.6 / 99.3 | 7.2 pp | 13.2 pp | 0.5 pp |
| integer | 56.9 / 78.0 / 72.7 / 76.0 | 20.7 pp | 17.2 pp | 10.7 pp |
| symbol | 100 / 100 / 100 / 100 | 0.3 pp | 2.9 pp | 2.0 pp |

* 层 12：weekday/month/symbol 直接迁移 gap ≈ 0（native 与直接迁移均 ~100%）；integer 进入 L1 为 9.6 pp。
* 96 个有序位点对中只有 7 个 gap ≥ 20 pp（weekday L3→L1、L4→L1、L1→L4；integer 4 对）；按模板族聚类的 CI（仅 8 个测试族）宽 1.6 倍，41/96 对下界仍 > 0。
* 标量范数匹配几乎无用（增益 ≤ +4.6 pp）；直接迁移的 delta 余弦和更新范数比见 `editor_diagnostics.md`。
* 秩扫描（`editor_rank_sweep.pdf`）：weekday native 在秩 6 饱和（97.1%），month 在秩 11 饱和（98.5%），与 ESEP Proposition 1 的 N−1 参考点一致；
  symbol 在秩 6–8 即饱和（98.2 / 99.9%），低于 N−1 = 11；integer 到秩 32 仍未饱和（82%）——integer 的 post-norm 编辑本身就难（见 §12）。
* 控制：identity、mean-delta、norm-matched random、shuffled-target 均 ≈0（symbol shuffled ~6%）；full patch ≈100%（integer 97%）；class-mean-delta oracle ≈100%。
* 两步编辑（连续两次后继）同样只在涉及 loop 1 时下降（weekday native 两步 80.8%）。
* P2 editor：**NOT RUN**（P2 within-loop reader 只有 18–89%，用它判定编辑成功不可靠）。层 6/18/24 editor：**NOT RUN**（只做了 post-norm 与层 12）。

**解读**：在句子格式 + reader 判定下，editor 迁移与 probe 迁移的模式相同——问题只出在 loop 1 与晚期 loop 之间。这一指标比因果测试宽松得多（见 §8）。

---

## 8. Causal codebook results（Stage 4，Fig. 2、Fig. 5）

**任务**：prompt 中给出一个随机 codebook（每个 world 独立的随机双射），query “{Noun}: X / Code:”。把 query 中 X 的表示编辑为 succ(X)，
成功 = 输出 code 从 code(X) 变为 code(succ(X))（23 个单 token code 中 argmax）。编辑只作用于 query 中的语义 token，不动 codebook 行中的同名 token。

**模板选择**（100 个 calibration worlds，预先规定规则：weekday+month 平均 clean 准确率最高）：T2 被选中（weekday 1.000、month 1.000；integer 0.925、symbol 0.998）。**无需降级为 4-way/2-way。**

| 域 | test worlds | items | 运行数 | clean source | clean counterfactual | eligible coverage |
|---|---|---|---|---|---|---|
| weekday | 300 | 2,100 | 184,800 | 100% | 100% | 100% |
| month | 300 | 3,600 | 316,800 | 100% | 100% | 100% |
| symbol | 300 | 3,600 | 316,800 | 99.7% | 99.7% | 99.4% |
| integer | 300 | 6,000 | 475,200 | 91.2% | 91.2% | 84.3% |

integer：5,400/6,000 个 query 进入编辑（600 个的后继词 token 数不同，如 9→10、19→0，按预先规则排除，`valid_pair`）；query 后缀多位置 patch 成功率 91.9%（= clean 反事实准确率），但 max logit diff 0.44 而非 0（其他域为 0），原因未核实，可能是 BF16 batch 组成噪声。integer 的 clean-gated 结果：post native 93.6% vs 直接 83.8%（loop 1/2/3：直接 87.3 / 96.5 / 67.5%），L12 native 95.5% vs 直接 91.8%。

Editor 在独立的 editor-train worlds 上拟合（秩 N−1，λ 在 held-out editor-train worlds 上选）；reader 为同格式线性 reader。

**无条件成功率（%），loop 1/2/3（post 与层 12 各列 L1/L2/L3）**

| 域 | 条件 | post L1 / L2 / L3 | L12 L1 / L2 / L3 |
|---|---|---|---|
| weekday | full patch | 100 / 100 / 99.6 | 100 / 100 / 100 |
| | native（秩 6） | 97.7 / 98.3 / 93.8 | 100 / 94.0 / 88.0 |
| | 直接迁移（3 个源平均） | 47.6 / 80.8 / 64.5 | 76.4 / 80.7 / 68.4 |
| month | full patch | 100 / 100 / 99.6 | 100 / 100 / 100 |
| | native（秩 11） | 100 / 100 / 97.1 | 100 / 99.9 / 98.4 |
| | 直接迁移 | 74.5 / 96.2 / 73.9 | 98.3 / 98.1 / 86.5 |
| symbol | full patch | 99.8 / 99.7 / 97.2 | 99.8 / 99.7 / 99.3 |
| | native（秩 11） | 99.8 / 99.8 / 96.2 | 99.8 / 99.8 / 98.0 |
| | 直接迁移 | 81.7 / 93.8 / 80.0 | 99.8 / 97.9 / 85.1 |

所有域：identity 0%、mean-delta 0%、norm-matched random 0–1.9%、shuffled editor 2–11%。Loop-4 终端对照：post-norm 全部 0%（没有后续层），
层 12 的 full patch 只有 4.5 / 12.9 / 0.8%（剩余 12 层不足以把信息搬到输出 token），**因此 loop-4 位点不参与任何 native-vs-direct 结论**。
weekday/month/symbol 的 clean-gated 成功率与无条件成功率相差 ≤ 0.2 pp（eligible coverage ≥ 99.4%）；integer 两者差异较大（见下）。两者均在 `causal_summary.csv`。

**合并 loop 1–3（%）**

| 域 | post：native / 直接 / gap | L12：native / 直接 / gap | 直接迁移 target prob 变化 / margin 变化（post） | 直接迁移保留原答案 / 无关答案（post） |
|---|---|---|---|---|
| weekday | 96.6 / 64.3 / **32.3** | 94.0 / 75.2 / 18.8 | +0.59 / +6.9（native +0.89 / +9.3） | 20.8% / 14.9% |
| month | 99.0 / 81.5 / **17.5** | 99.4 / 94.3 / 5.1 | +0.72 / +7.9（native +0.89 / +9.2） | 11.5% / 7.0% |
| symbol | 98.7 / 85.3 / **13.4** | 99.3 / 94.5 / 4.8 | +0.69 / +8.5（native +0.81 / +9.5） | 7.8% / 7.0% |

最差的有序对（post）：weekday L1→L3 21.6%、L3→L1 45.4%；month L1→L3 36.4%、L4→L1 41.9%；symbol L1→L3 53.7%。所有 native − direct 配对差的 world 聚类 CI 见 `causal_native_vs_direct_paired.csv`。

**跨格式对照（stage1_native）**：在 Stage 1 句子上拟合、同一 loop 使用的 editor 用到 codebook 格式：层 12 基本可迁移（weekday 100 / 98.8 / 79.9%），
**post-norm 很差（weekday 55.0 / 38.4 / 18.2%，month 76.1 / 80.9 / 40.3%）**。即 post-norm 编辑方向本身就带有很强的格式/上下文特异性，跨格式损失与跨 loop 损失同量级。

**失败分型**（`failure_taxonomy.csv`，`failure_overwrite_survival.csv`；直接迁移，post，loop 1–3）：

| 域 | 成功 | 类型 1：局部编辑成功但输出未变 | 类型 2：局部编辑本身失败 | 类型 3：先可解码后被覆盖（存活子集） | 类型 4：模型无法 lookup |
|---|---|---|---|---|---|
| weekday | 64.3% | 8.3% | **27.4%** | 1.7%（query token） | 0% |
| month | 81.5% | 7.2% | **11.3%** | 0.2% | 0% |
| symbol | 85.3% | 6.7% | **8.0%** | 1.0% | 0.6% |
| integer（gated） | 83.8% | **10.3%** | 5.9% | 0.9% | 15.7% |

“局部成功” = 编辑位点上的同格式 reader 解码出目标类；类型 1/2 在 clean-eligible 运行上计算，类型 3 为编辑位点平均（单个位点最高 6.6%，weekday 最终 token）。**weekday/month/symbol 中直接迁移的主要失败是局部写入失败（类型 2），而不是下游覆盖**；integer 例外（类型 1 > 类型 2），且 integer 有 15.7% 的 item 模型本身不会 lookup；
native 与 full patch 的类型 3 为 0–0.4%。

**存活追踪（Fig. 5，前 100 个 test worlds）**：native 和 full patch 的编辑在之后每个 loop 的 query token 上都保持 ~97–100% 可解码，并在后续 loop 被搬到最终 token；
直接迁移的编辑在 query token 上保持其初始水平甚至略升（weekday 63 → 72%），没有逐 loop 衰减的迹象。

![Fig 2](figures/fig2_editor_transfer_heatmaps.png)
![Fig 5](figures/fig5_edit_survival.png)

---

## 9. Geometry analysis（Stage 5，Fig. 4）

同一输入、同一 token 位置在不同位点之间比较；子空间在 train 上拟合、在 test 上验证。三种空间：全状态、类中心（class-centroid）、编辑差（edit-difference）。
详细数值：`stage5/geometry_summary.md`、`geometry_metrics.csv`。

![Fig 4](figures/fig4_semantic_subspace_geometry.png)

* **loop 2–4 几何上非常接近，loop 1 是离群点**（P1，post-norm）：linear CKA loop 2/3/4 之间 0.95–0.99（weekday），loop 1 与它们 0.85–0.89；
  month 0.91–0.99；integer 0.69–0.98；symbol 0.90–0.98。
* 类中心子空间的平均主角：weekday loop 1 vs 其他 27–32°，loop 3 vs 4 只有 7°；month 18–24° vs 5–12°。编辑差子空间同样以 loop 1 最远（weekday 34–39°）。
* 均值偏移：‖μ_1 − μ_4‖ / mean‖h_4‖ = 0.49（weekday），loop 3 vs 4 为 0.09。同输入中心化余弦 loop 1 vs 4 = 0.63，loop 3 vs 4 = 0.96。
* 有效秩：weekday 30 → 41 → 41 → 37；loop 1 的 post-norm 状态更低维、范数更小（26.6 vs 43.4）。
* 几何与迁移损失的关系（96 个位点对、4 个域，Spearman，**描述性**，对之间强相关，名义 p 值无推断意义）：编辑差子空间的跨位点捕获方差与 Stage-3 editor gap
  ρ = −0.72，编辑差 Procrustes 残差 ρ = 0.78，CKA ρ = −0.61；与 probe gap 的相关稍弱（−0.45 至 −0.61）。
* 注意：Stage 1 上的全空间 Procrustes 残差（n ≈ 1,300 < d = 2048，欠定、过拟合）在 test 上接近或超过 1，**不能**解释为几何差异；
  良定的估计是 Stage 6 用 19,200 对 WikiText token 拟合的 A4。

---

## 10. Alignment recovery（Stage 6，Fig. 3）

**设置**：对每个有序位点对 (j → i)，在 WikiText（与任务无关、无标签）同一 token 的 loop-j / loop-i 状态上拟合映射 A：
A0 恒等、A1 中心化、A2 标量（RMS 比）、A3 对角、A4 带尺度正交 Procrustes、A5 全秩 ridge（λ 在 align-val 上选）、A6 低秩残差（秩 {8,16,32,64,128}，按 align-val MSE 选，24 对中 23 对选 128）。
反向映射 B 独立拟合、不带 bias（A4 用精确逆 Qᵀ/c）。Delta transfer：z = A(h_j)，δ = E_i(z) − z，h_new = h_j + B_lin(δ)。
控制：shuffled-pair（打乱 token 配对后拟合的 A4/A5/A6_r32）、与对齐 delta 范数相同的直接编辑（norm-matched direct）。
Recovery = (aligned − direct)/(native − direct)，native − direct < 5 pp 时为 NA，不截断。

**映射质量**（align-val 相对 MSE，post 组平均）：A0 0.74、A1 0.66、A2 0.46、A3 0.38、A4 0.38、A5 0.34、A6_r128 0.47；shuffled ≈ 1.0。
映射在 WikiText 上确实学到了东西，但这不等于保留语义编辑方向。

**Stage 1 句子（reader 判定，post，所有有序对合并）**

| 域 | native | direct | A1 | A2 | A4 | A5 | A6 | norm-matched direct | shuffled A4 | 最佳 recovery |
|---|---|---|---|---|---|---|---|---|---|---|
| weekday | 96.9 | 86.5 | 88.0 | 88.3 | 84.2 | 44.2 | 88.6 | 83.4 | 1.8 | 0.21（A6） |
| month | 98.7 | 93.6 | 93.4 | 93.1 | 90.3 | 41.2 | 93.6 | 93.0 | 0.2 | 0.00 |
| integer | 66.7 | 53.9 | 54.0 | 53.4 | 47.6 | 14.9 | 51.5 | 50.2 | 2.1 | 0.01（A1） |
| symbol | 100 | 97.4 | 97.6 | 97.7 | 95.7 | 37.9 | 97.7 | 95.6 | 0.2 | NA（gap < 5 pp） |

层 12 全部为 NA（native − direct < 5 pp）。A5 的失败与往返可读性下降一致（post 往返 reader 准确率 weekday/month/integer 0.80–0.88，其他方法 ≥ 0.97）。
shuffled-pair 的低秩 A6_r32 与真正的 A6 几乎一样（weekday 87.9 vs 88.6%），说明低秩部分学到的主要是均值/尺度，而非配对结构。

**因果 codebook（条件 8；loop 1–3 合并；world 聚类配对 bootstrap）**

| 域 · 组 | native | direct | A1 | A2 | A4 | A5 | A6 | NM-direct (A4) | shuffled A4 | recovery（A2 / A6） |
|---|---|---|---|---|---|---|---|---|---|---|
| weekday · post | 96.6 | 64.3 | 65.4 | **75.8** | 61.9 | 26.5 | 62.5 | 64.3 | 10.3 | **0.36** / −0.06 |
| weekday · L12 | 94.0 | 75.2 | 76.7 | 71.5 | 57.3 | 59.6 | 78.6 | 71.4 | 7.1 | −0.19 / 0.18 |
| month · post | 99.0 | 81.5 | 85.7 | **92.0** | 86.9 | 30.6 | **92.5** | 75.6 | 7.1 | **0.60 / 0.63** |
| month · L12 | 99.4 | 94.3 | 95.1 | 93.9 | 80.1 | 77.1 | 91.4 | 94.4 | 4.4 | −0.07 / −0.56 |

* A2 − direct（post）：weekday +11.5 pp [11.1, 11.9]，month +10.5 pp [10.2, 10.7]。A6 − A2（post）：month +0.5 pp [0.3, 0.7]，weekday −13.3 pp [−13.7, −12.9]。
* 恢复几乎全部来自**进入 loop 1** 的对：weekday L2→L1 43 → 81%（A2），L3→L1 45 → 85%；month L4→L1 42 → 95%（A2）/ 98%（A6）。
* **从 loop 1 到 loop 3 的对修不好**：weekday 21.6% → A2 25.1%、A6 17.3%；month 36.4% → A2 53.7%、A6 59.3%（native 97%）。
* norm-matched direct 不优于 direct（weekday post 64.3 vs 64.3%；month post 75.6 vs 81.5%），所以 A2 的作用不是“把 delta 放大到对的范数”，
  而是把**输入状态**放到 editor 训练时的尺度上（editor 的仿射项依赖输入尺度）。
* integer、symbol 的因果对齐：**NOT RUN**（P4，按优先级未做）。

**RQ4 结论**：简单的任务无关对齐只能修复尺度失配（主要是进入 loop 1 的方向），且在这一点上最好的方法就是一个标量；
旋转类映射（Procrustes）与更灵活的线性映射没有额外收益，往往有害。**情形 D 不成立**：只有 month 一个域 ≥ 50%，且不优于标量映射。

![Fig 3](figures/fig3_native_direct_aligned.png)

---

## 11. Negative results

以下假设或预期在本轮数据中**不成立**（探索性结论）：

1. **“权重共享 ⇒ 共享、可直接写入的语义坐标”（强形式）**：因果直接迁移在 loop 1–3 之间损失 4–32 pp（按域、按组合并），单个有序对最多损失 72 pp（weekday post L1→L3）。
2. **“probe 能迁移 ⇒ editor 能迁移”**：13 个有序对 probe gap ≤ 5 pp 而因果 editor gap ≥ 20 pp。
3. **“失败来自下游覆盖”**：先可解码后被覆盖平均 ≤ 3.2%（单位点最高 6.6%）；native 编辑在 3 个后续 loop 中几乎不衰减。**情形 F 被否定。**
4. **“无监督 Procrustes / 线性对齐可以恢复迁移”**：A4/A5/A3 在所有域都不提升或有害；A6 不优于标量；**情形 D 被否定。**
5. **“均值中心化能修复编辑迁移”**：对 probe 有效（情形 C 对 probe 成立），对编辑几乎无效（A1 因果恢复 3–24%）。
6. **Stage 3 的输出 delta 标量范数匹配**：增益 ≤ 4.6 pp；因果 norm-matched direct 不优于 direct。
7. **“所有域迁移都很好”（情形 E）**：只有 symbol 在句子/reader 评估中接近完美；因果测试中 symbol 也有 13 pp 损失。
8. **“秩必须为 N−1”**：weekday/month 符合，symbol 在秩 6–8 即饱和，integer 到秩 32 仍未饱和——秩需求依赖域的表示，而非只由循环置换决定。
9. **在 Stage 1 句子上学到的 post-norm editor 跨格式可用**：在同一 loop 的 codebook 格式中只剩 18–81%（层 12 基本可用）。
10. Loop 4 的位点不能用于因果编辑（post-norm 0%，层 12 full patch ≤ 13%）——这是预期的终端对照结果，不是方法失败。

未完成：P2 位点的 editor（**NOT RUN**，reader 太弱）；层 6/18/24 的 editor 与因果测试（**NOT RUN**）；integer/symbol 的因果对齐（**NOT RUN**）；
logistic probe 只做了 post-norm、seed 42 的检查。

---

## 12. Potential confounders

1. **P1 的词汇基线**：输入 embedding 在 P1 已有 100% 的 probe 准确率（weekday、month、symbol），P1 probe 迁移主要测试“词汇身份子空间”在 loop 间是否保持，而非语义计算。
2. **post-norm 的尺度与共享 RMSNorm**：post-norm 范数随 loop 变化（20.9 → 41.9），loop 1 → loop 2 之间有大的均值偏移；中心化/范数匹配不能完全分开“分布偏移”和“方向错位”。
3. **reader 判定 vs 因果判定**：Stage 3 的 reader 成功率显著高于 Stage 4 的因果成功率（例如 weekday L2→L3：reader 98.3% vs 因果 85.0%）。
   reader 只看一个线性方向集合，可能把“落在决策区域内但离数据流形较远”的状态算作成功；因果测试才是操作可迁移性的标准。
4. **局部可解码性也是 reader**：失败分型中的“局部成功”用的是同格式线性 reader，类型 1 与类型 2 的边界受 reader 误差影响。
5. **格式特异性**：post-norm editor 跨格式（句子 → codebook）也大幅失败（§8），所以 Stage 4 的直接迁移 gap 混合了“跨 loop”与“editor 在本 loop 的过拟合程度”；
   不过直接迁移与 native 用的是同一批 editor-train worlds、同一格式，gap 本身是干净的配对比较。
6. **integer 多 token**：integer 的 P1 只看到末位数字；Stage 3 post-norm native editor（reader 判定）只有 57–78%，Stage 4 因果 native 在 loop 3 降到 83%（gated），且 15.7% 的 item 模型本身不会 lookup；integer 的编辑结论比其他域弱。
7. **隐式任务的双射问题**：Plast probe 无法区分答案与被提及词，已用 lm_head readout 部分缓解。
8. **样本量与聚类**：测试模板族只有 8 个；主表用场景聚类，模板族聚类 CI 宽约 1.6 倍（`editor_transfer_paired.csv`）。PLAN 原定按模板族聚类，此处为偏离并已同时报告。
9. **BF16 batch 噪声**：clean 与编辑运行处于同形 batch 内；BF16 单样本 vs batch 差 ≤ 0.25 logit，远小于编辑引起的 margin 变化（~7–10）。
10. **单模型**：只有 Ouro-1.4B，4 个 loop；结论不应外推到其他 looped 架构或更多迭代。

---

## 13. GPU cost and runtime

| 项 | 值 |
|---|---|
| 预算 | 16 GPU-h |
| 实际使用 | **1.69 GPU-h**（13 个 Slurm job，每个 1× B300；`sacct` 统计，`results/pilot_v1/budget.json`） |
| 其中浪费 | 0.17 GPU-h：登录节点前台 `srun` 在 task launch 处挂起 10 min（job 86267），之后全部改用 `sbatch` |
| 最大的 job | integer 因果测试 0.42 GPU-h（475,200 次运行）；month 因果对齐 0.36 GPU-h（680,400 次运行；其中约 3 min 用于加载 26 GB 的对齐映射） |
| 显存峰值 | 3.2–5.2 GB（推理 job），8.7 GB（Stage 0 审计，含一份 FP32 模型副本） |
| 吞吐（Stage 0） | bs128 × len32 约 1,237 seq/s（4 loops，捕获开启） |
| CPU 分析（登录节点，≤ 16 线程） | Stage 2 约 22 min；Stage 3 约 98 min（4 域 × 3 种子）；Stage 5 约 25 min；Stage 6 对齐拟合 + 评估约 50 min |
| 磁盘 | `cache/` 36 GB（激活、对齐映射；git-ignored，可由脚本重算）；git 仓库约 30 MB |

每个 job 的命令、时长、显存峰值见 `results/pilot_v1/RUN_LOG.md`。

---

## 14. Go / No-Go decision

以下阈值仅用于探索阶段的研究决策，不是显著性标准。

| 情形 | 判定 | 依据 |
|---|---|---|
| A within ≥ 90% 且 cross gap ≥ 15 pp | **部分成立**（只在个别对） | P1 within ≥ 95%；gap ≥ 15 pp 只出现在 month/integer 的 L4→L1，中心化后降到 ≤ 7 pp |
| B probe gap ≤ 5 pp 但 editor gap ≥ 20 pp，native 与正对照有效 | **成立**（13/72 个有序对，3/4 个域） | loop 1–3 native 88–100%、full patch ≥ 97%（integer gated ≥ 91%）、随机/均值/恒等 ≈ 0；weekday 7 对、symbol 4 对、month 2 对（其中 2 对以 loop 4 为源） |
| C 简单 centering 恢复大部分损失 | **对 probe 成立，对编辑不成立** | probe：month 17.4 → 0.8 pp；编辑：A1 因果恢复 3–24%；标量 A2 恢复 36–60% |
| D 无标签对齐在 ≥ 2 个域恢复 ≥ 50% 且优于标量与 shuffled | **不成立** | 只有 month（A6 63%），且 A6 − A2 = +0.5 pp；weekday 36%（A2） |
| E 所有域迁移都很好 | **不成立** | 见 §8 |
| F 编辑被后续 loop 覆盖 | **不成立** | 覆盖平均 ≤ 3.2%，单位点 ≤ 6.6% |
| G 基础任务 / native / clean patch 失败 | **不成立** | clean 准确率 ≥ 91%，eligible ≥ 84%，native 与 full patch 在 loop 1–3 有效；integer 较弱 |

**决定：Go（有条件）。** 最有价值的现象是情形 B：同一个语义变量在不同 loop 中可以被同一个线性 probe 读出，却不能被同一个编辑写入；
并且这种失败有方向性（loop 1 → 后期 loop 最难），失败发生在写入点（类型 2），而非下游覆盖。
**No-Go**：不建议继续投入“任务无关的无监督语义坐标对齐”本身——本轮数据中它没有超出一个标量的作用。

---

## 15. Recommended next experiment

**首选：可读性/可写性分离的机制定位（约 1–2 GPU-h）。**

1. **目标 loop 的“读出方向”测量**：对 codebook 任务，在 loop 1–3 的 query 位点计算正确 code 与原 code 的 logit 差对状态的 Jacobian
   （JVP，每个 world 一次反向传播），得到各 loop 真正被下游使用的方向；比较 native delta 与直接迁移 delta 在该方向上的投影。
   预期可以直接解释类型 2 失败：直接迁移的 delta 落在 probe 可读、但下游计算不读取的方向上。
2. **标签效率曲线**：用 8 / 32 / 128 对有标签的跨 loop 编辑样本，只在编辑差子空间（C 空间）内拟合 loop j → loop i 的映射，
   观察恢复率随标签数的变化；与本轮的无监督上限（标量 A2）对照。如果极少标签即可恢复 ≥ 90%，说明错位是低维、可学习的；否则说明需要按 loop 单独训练 editor。
3. **方向性的控制**：把 loop 1 → loop 3 与 loop 3 → loop 1 作为主对比（前者对齐后仍失败，后者标量即可修复），并加入 loop 2 → 3 作为“近邻”基线。

次选（预算允许时）：共享 editor（在 loop 2–4 的数据上联合拟合一个 editor）是否在因果测试中同时有效——这直接回答“权重共享的 looped 模型能否使用统一编辑器”；
在第二个 looped 模型或更多迭代步数（若可用）上复现情形 B。

保持不变的做法：模板和超参数只在 calibration/validation 上选，测试 world 锁定；loop-4 只作终端对照；全部 GPU 工作通过 sbatch 提交。

---

### 附录：复现

```bash
scripts/run_all.sh smoke         # 单元测试 + Stage 0 审计（sbatch）
scripts/run_all.sh stage N       # N = 0..6；GPU 部分 sbatch，CPU 部分本地
scripts/run_all.sh analyze       # 重新生成所有汇总表与 Fig. 1–5
scripts/run_all.sh budget        # sacct GPU-hour 账本
```
运行命令、Slurm job、时长、显存峰值、失败与排除记录：`results/pilot_v1/RUN_LOG.md`。
ESEP 代码复用来源（只读）：见 `README.md` 与 `PLAN.md §5`。
