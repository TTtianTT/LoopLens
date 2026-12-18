# LoopLens Pilot v2 报告

**读出与写入：loop 间语义编辑为何不迁移？——对 Pilot v1 结论的审计、delta transplantation 与机制诊断**

模型：`ByteDance/Ouro-1.4B@574fa66` ｜ 日期：2026-12-18 ｜ 分支：`cc/pilot-v2`（基于 v1 commit `9efc327`）
性质：**探索性诊断 + 一次冻结配置的确认运行**（Stage 8）。v2 计划（`PILOT_V2_PLAN.md`）写于任何 v2 前向之前；执行中的偏离记在该文件 §8。
所有数字来自 `results/pilot_v2/`，图在 `figures/v2/`（PDF + PNG）。v1 的代码、结果、报告、缓存未改动。
方法标签：**unsupervised**（无标签）、**unlabeled-calib**（只用无标签的 loop 统计量）、**supervised**（用编辑训练标签）、
**oracle**（用测试样本的真实反事实状态，仅作诊断）、**diagnostic**、**control**。百分点差记为 pp；CI 均为 2000 次 world-cluster bootstrap 的 95% 区间（seed 3101）。

---

## 1. Executive Summary

v2 用 **3.78 GPU-h**（上限 6）完成了 P0（Stage 7、8 和确认集）、P1（Stage 9、10、11）以及 P2（Stage 12、13）。
确认集是每个域 300 个新 world，与 v1 的世界无重叠，配置在提交确认作业前已冻结。确认集结果与 v1 test worlds 的探索结果几乎逐项一致：594 个（域 × site × 条件 × pair）成功率中，最大差 2.1 pp，95% 分位 1.0 pp。

主要结论（Stage 8 为冻结配置下的确认结果，其余均为探索性）：

1. **v1 的“13/72 情形 B”是非匹配比较，但匹配后分离依然存在，而且更干净。**
   - 问题所在：v1 的 probe gap 来自 Stage-1 句子，editor gap 来自 codebook 查询 token，两者的输入、样本、格式都不同。
     同一 loop 对在 post 和 L12 各算一次，13 个实际只有 9 个不同的（域，loop 对）；其中 2 个以 loop 4 为源。
   - 匹配后（同一 codebook 查询 token、同一 site、同一批 item）：v1 test 上 10/72，确认集上 10/48（不含 loop 4 源）。
     这 10 个比较里，reader 跨 loop 迁移的 gap 全部为 0.0 pp，目标 loop 的 reader 也能 100% 读出真实反事实状态 h_j′，
     而 editor gap 为 27–74 pp。
   - **两个限定**：
     (a) 在查询 token 上，类别直接写在 token 本身，**输入 embedding 就能 100% 解码**，所以这里的“可读”主要是词汇身份；
     (b) probe 与 editor 都用同样的无标签目标中心化时，只剩 2/48 仍满足情形 B（weekday 和 month 的 post L1→L3）。
2. **直接迁移失败可以操作性地拆成“输入错配 + 幅度”两部分；把源 editor 用在源状态上并校正幅度之后，剩下的方向误差是次要的**（确认集，pooled 6 对）。
   - 输入错配：weekday post 的 C3−C2 为 **+26.4 pp [25.8, 27.1]**，L12 为 +22.4 pp，即让源 editor 读源 loop 自己的状态。
     这是进入 loop 1 失败的主因：L2→L1 从 C2 42.8% 到 C3 98.3%。
   - 幅度：从 loop 1 出发时，真实语义 delta 本身就更短（post L1→L3 的 ‖h₁′−h₁‖/‖h₃′−h₃‖ = 0.45–0.61）。
     只做范数匹配或乘一个验证集选出的标量就能补齐：weekday L1→L3 的 C3 从 43.4% 到 C6 88.6%、C12p 93.0%；C4 从 74.6% 到 C7 99.1%。
   - C12p（源 editor 作用于源状态，再乘一个在验证 world 上选的标量；不用 oracle）在 36 个（域 × site × pair）里与 native 的差距都 ≤ 2.3 pp。
3. **真实反事实 delta 在 loop 间“相容到幅度为止”（情形 C 不成立，情形 D 成立）。**
   - 范数匹配后的源 oracle delta（C7）在全部 36 个确认比较中都 ≥ 95.4%；C5（目标 full patch）− C7 ≤ 2.2 pp。
   - 尽管 cos(h_i′−h_i, h_j′−h_j) 只有 0.49–0.89，而且 C7 编辑后的状态离 h_j′ 和原状态离 h_j′ 一样远（rel-L2 ≈ 1.0）。
     也就是说，下游计算容忍一个旋转了约 60° 的更新，只要幅度够大。
   - 随机方向（C8，≤ 2.8%）和错类 delta（C10，≤ 0.7%）几乎从不成功，说明这不是“随便推一下就成”。
4. **loop 1 在几何上是特殊的，在功能上不是。**
   - 差异集中在每个 loop 的前 3–4 层：loop 1 从 embedding（‖h‖≈1）出发往上长；loop 2–4 则把输入的 post-norm 状态（‖h‖≈17–45）
     在前 4 层内缩小 4–8 倍（方向基本保持，cos(h_in, h_out) 0.6–0.9）。
   - 这种差异在中心化、RMS 归一化、单位范数更新以及 WikiText 自然文本下都保留（前 3 层的 update-cos gap 约 0.7，后半程约 0.25）。
   - 但中后层呈渐进收敛：layer 12 的相邻 loop 对 update cos 依次为 0.57 / 0.76 / 0.88，更像“迭代的第一步也是最大的一步”，而不是另一套计算。
   - 功能上：一个在 loop 1–3 上**共享**训练的 editor，在 loop 1 上和专用 editor 一样好（weekday 99.0% vs 99.2%），参数只有 1/3。
     但 loop 1 的数据必须出现在训练里：只在 loop 2–3 上训练的共享 editor，到 loop 1 降为 67.3%。
5. **Jacobian 的一阶近似几乎不能解释成功。**
   - 所有语义 delta（包括目标 oracle）与下游梯度的 cos ≈ 0.02。
   - α = 1 时实际 margin 变化约为一阶预测的 20 倍，success 对 (log‖δ‖, cos) 的 R² ≈ 0.02–0.03（weekday、month 都一样）。
   - 响应高度非线性（开关式）：只有 α = 0.25 时一阶预测还算准（Pearson 0.82–0.85）。
   - 剂量-响应曲线把两种失败分开了：transplant 是阈值右移（幅度不足，放大即可），direct 是低平台（方向错误，放大也没用）。
6. **词汇对照：中性位置的单点编辑不可测（INCONCLUSIVE）。** 任何 X 之后的单个 token 都不是因果中介，oracle patch 成功率约 0%。
   无 codebook 的“明天/昨天”任务（Task C）在 X 处仍复现“从 loop 1 出发写不过去”：只算 eligible 样本时 L1→L3 direct 58% vs native 90%。
7. **稠密参照（Qwen2.5-1.5B）同样存在跨深度直接迁移失败，而且 oracle 相容性更差**（C7 为 82–90%，Ouro 为 99.7%）。
   loop 共享权重确实带来了比“不同深度”更强的写入相容性（参照性质，模型未匹配）。

**Go/No-Go**：对“可写性在 loop 间相容到幅度为止 + 共享 editor”这条线 **Go**；对立即开展架构实验 **No-Go（暂缓）**，详见 §14。

---

## 2. v1 claims audit

### 2.1 “13/72 情形 B”是怎么算出来的

`scripts/v2_stage7_audit.py` 从 v1 结果文件精确重现了 13/72。逐条检查：

| 检查项 | v1 的实现 | 后果 |
|---|---|---|
| 同一任务格式？ | **否**。probe gap 是 Stage-2 ridge probe 在 Stage-1 句子上的结果；editor gap 是 Stage-4 codebook 因果测试 | probe 与 editor 看的不是同一种输入 |
| 同一 token 位置？ | 名义上都是类别词 token（句子 P1 / codebook 查询 token），但上下文不同 | 不是同一批状态 |
| 同一 loop / site？ | 是（post-norm 或 loop 内 layer 12） | — |
| 同一批样本？ | **否**。probe 用 Stage-1 test 场景（8 个未见模板族），editor 用 codebook test worlds 0–299 | 两个 gap 不能配对 |
| 预处理 | 计数用的是 raw probe 对 raw（未校准）direct editor | 没有把目标中心化的 probe 和未校准的 editor 混比 ✓ |
| 72 怎么来 | 4 个域 × 2 个 site 组（post, L12）× 9 个有序对（目标 loop 1–3，源为其余 1–4 中任一） | — |
| 重复计数 | **是**。同一 loop 对在 post 与 L12 各算一次 | 13 个中有 4 对两种 site 都命中 → **9 个不同的（域，loop 对）** |
| loop 4 | 不作目标 ✓；**可作源** | 13 个中 2 个以 loop 4 为源（symbol post L4→L1，weekday L12 L4→L1） |
| integer | 计入 72（0 个命中） | brief 要求单独报告；v2 已分开 |

72 行完整列表见 `results/pilot_v2/v1_claim_audit.md` §1 和 `results/pilot_v2/stage7/v1_caseB_reproduction.csv`。

### 2.2 v1 五条主要结论在 v2 下的状态

| v1 结论 | v2 状态 | 依据 |
|---|---|---|
| ① “可读”在 loop 间共享、“可写”不共享 | **匹配后成立，并且更干净**，但“可读”这一侧在查询 token 上主要是词汇性的 | §4；Stage 9 中 X 位置的 embedding 基线为 100%；中性位置 reader 跨 loop 只有 24–44%（loop 内 100%） |
| ② 结构是“loop 1 vs 后期 loop” | **成立，并已细化**：集中在 loop 内前几层（loop 1 从 embedding 出发；loop 2–4 先缩小输入范数）；之后是渐进收敛 | §8 |
| ③ 进入 loop 1 的失败主要是尺度失配 | **修正**：主因是**输入错配**（C3 修好了 L2→L1 / L3→L1：43–44% → 98–99%）；无标签目标中心化（C2ctr）同样有效（93.8–98.5%） | §5 |
| ③′ 从 loop 1 到 loop 3 的失败任何任务无关对齐都修不好 | **已解释**：需要源 loop 自己的状态（输入）**加上**约 2 倍的幅度（C12p 93.0%），或者真实 delta 加范数匹配（C7 99.1%） | §5、§6 |
| ④ 失败发生在写入点 | **一致**：weekday post L1→L3 上，direct 编辑后本地 reader 只能读出 36.5%（native 96–100%）；C7 编辑后可读 100% | §5 |
| ⑤ 无监督对齐不比标量好 | **一致而且有了解释**：缺的主要是幅度，而不是坐标旋转 | §5、§6 |

---

## 3. 数据与确认集划分

| 集合 | 命名空间 | 每域 world 数 | 用途 |
|---|---|---|---|
| calibration（v1） | `calib` 0–99 | 100 | 只用于 Stage 9 新任务的格式与位置选择 |
| editor-train（v1） | `edtrain` 0–191 | 192 | 拟合 editor、reader、类均值 delta、无标签 loop 统计量 |
| validation（v1） | `edtrain` 192–239 | 48 | λ / α 选择（C12 标量、共享 editor 的 λ） |
| v1 test（**探索性**） | `test` 0–299 | 300 | Stage 7 审计、Stage 8 探索、Stage 9/12/13 测试；**v1 已用它产生假设，绝不称为确认集** |
| Jacobian 诊断 | `jacdiag` 0–95 | 96 | 仅 Stage 11 |
| **v2 确认集** | `confirm2` 0–299 | 300 | Stage 8，冻结配置下只运行一次 |

- **无泄漏检查**（`manifests/pilot_v2_confirm_manifest.json`）：4 个域的 confirm2 world 与 calib/edtrain/test 中任何 world 都没有完全重复（0）或映射相同（0），集合内部也没有重复（0）。每个域的 sha256 已记录。
- **冻结**：`configs/pilot_v2_stage8.json`（条件集、site、pair、rank N−1、λ、α，以及 `sha256_of_content` 内容哈希）在 commit `cfe9ff3`（16:33:02）中提交。
  确认作业 86400–86402 在 16:33:09 提交，只读这个文件。冻结后配置未再修改（单元测试 `test_frozen_config_hash`）。
- **α 的选择**：只在验证 world 上做，规则写在计划中（取最大验证成功率；0.5 pp 以内平局时取 log 距离最接近 1 的 α）。
  被选为 ≠ 1 的 α 集中在“源为 loop 1、目标为 loop 3/2”的 transplant（1.5–2.0），以及目标为 loop 3 的 native 对角线（1.25–1.5）。
- 主域为 weekday、month；symbol 是任意映射对照；integer 单独报告（只做 Stage 7 的 reader 部分，不与其他域合并）。
- 确认集上 eligible 比例：weekday 99.9%，month 100%，symbol 99.4%。下文的成功率均为**无条件**成功率，eligible-only 结果在 CSV 中。

---

## 4. Matched probe/editor comparison

**设计**。reader（ridge OVR）在 edtrain world 0–191 的 clean 查询 token 状态上于 loop i 训练，λ 在 192–239 上选择；
然后在同一批 test（或确认）item、同一 loop j、同一 site 的 clean 状态上评估。editor 结果来自完全相同的 item（v1 test 用 v1 的 runs，确认集用冻结的 Stage-8 运行）。
reader 的预处理有四种：A raw；B 只用源统计量标准化；C 目标 loop 中心化；D 目标标准化（C、D 只用无标签的目标统计量）。
**C/D 的 probe 只与同样校准过的 editor（C2ctr / C2std）比较**，从不与 raw direct 比较。
匹配情形 B 的定义：native ≥ 90%、full patch ≥ 90%、probe gap A ≤ 5 pp、editor gap ≥ 20 pp。

**确认集上全部 10 个匹配情形 B**（`results/pilot_v2/matched_probe_editor.csv`）：

| 域 | site | src→tgt | probe gap A | reader(h_j′) 读出目标 | editor native | direct | editor gap | 中心化 editor（C2ctr）的 gap |
|---|---|---|---|---|---|---|---|---|
| weekday | post | L2→L1 | 0.0 | 100 | 97.0 | 42.8 | 54.3 | −1.5 |
| weekday | post | L1→L2 | 0.0 | 100 | 98.8 | 65.1 | 33.7 | 19.6 |
| weekday | post | L1→L3 | 0.0 | 100 | 94.4 | 20.7 | 73.7 | **65.4** |
| weekday | L12 | L2→L1 | 0.0 | 100 | 100.0 | 67.1 | 32.8 | 16.3 |
| weekday | L12 | L1→L2 | 0.0 | 100 | 95.3 | 58.2 | 37.1 | 19.9 |
| month | post | L1→L3 | 0.0 | 100 | 96.7 | 36.7 | 60.1 | **27.8** |
| month | L12 | L1→L3 | 0.0 | 100 | 98.5 | 63.6 | 34.9 | 12.6 |
| symbol | post | L3→L1 | 0.0 | 100 | 99.7 | 72.3 | 27.4 | 0.0 |
| symbol | post | L1→L3 | 0.0 | 100 | 96.3 | 55.6 | 40.6 | 16.1 |
| symbol | L12 | L1→L3 | 0.0 | 100 | 98.3 | 61.7 | 36.4 | 17.7 |

计数：
- v1 test：72 个比较中 10 个（point 与 CI 两种标准相同）；其中 9 个也是 v1 情形 B，1 个是 matched-only（weekday post L1→L3：v1 句子上的 probe gap 为 5.5 pp，刚好超过阈值）。
- v1 中有 4 个不再满足：2 个以 loop 4 为源（匹配后 probe gap 为 23.7 / 8.1 pp）；weekday post L3→L1 的匹配 probe gap 为 18.9 pp；weekday L12 L1→L3 的 native 只有 88%，未过 90% 门槛。
- 去掉 site 重复后，确认集上的 10 个对应 6 个不同的（域，loop 对）；只看 weekday + month 为 4 个。

解读：
- **在同一 token、同一批样本上，reader 跨 loop 几乎总能读，但 editor 写不进去**。这一分离在两种 world 集合上都稳定。
- 但查询 token 本身就是类别词，Stage 9 显示输入 embedding 就能 100% 解码类别，所以跨 loop 的“可读”主要反映 token 身份一直被保留。
  在 X 之后的中性位置（Task A n1 / last），loop 内 reader 100%，跨 loop 只有 24–44%（embedding 基线 14.3%）。也就是说，**非词汇位置上“可读”本身也不跨 loop**。
- 用同样的无标签目标中心化校准 probe 和 editor 后，确认集上只剩 2/48 满足情形 B（weekday 和 month 的 post L1→L3）。其余 gap 大多被中心化消除，说明那部分是一阶分布偏移（与 §5 的输入错配一致）。
- integer：reader 迁移最差（v1 test 平均 94.2%，最差 45.1%），所以匹配情形 B 为 0（单独报告）。

---

## 5. Delta transplantation

**条件**：C0–C12 的完整定义见计划 §3。
- 核心阶梯：C2 = h_j + δ_i(h_j)，direct transfer；C3 = h_j + δ_i(h_i)，源 editor 作用于源 loop 状态；
  C4 = h_j + (h_i′ − h_i)，oracle 源 delta；C7 = C4 范数匹配到 ‖h_j′ − h_j‖，oracle；C5 = h_j′，oracle 目标 full patch。
- 其余：C6 = C3 范数匹配到 native；C12p / C12o = C3 / C4 乘验证集标量；C2ctr / C2std 为无标签校准；
  C8 随机方向、C9 其他 world 的 delta、C10 错类 delta、C11 类均值 delta。
- 6 个有序对 × 2 个 site（post-norm、loop 内 layer 12）× 3 个域。每个（域，site 组）356,400 次因果运行（weekday 7 类，207,900 次）；每个 world 集合合计 1,841,400 次。
- **与 v1 一致性检查**（v1 test worlds）：C5 与 v1 full patch 完全一致（weekday post L3 为 99.6%，v1 99.6%）；C1、C2 也与 v1 一致（weekday post L1→L3 的 C2 为 21.6%，v1 21.6%）。

### 5.1 合并 6 个有序对（确认集；v1 test 在括号内）

| 域 / site | native C1 | direct C2 | C2ctr（unlabeled-calib） | C3 transplant | C6 C3 范数匹配 | C12p C3×α（验证） | C4 oracle 源 δ | C7 C4 范数匹配 | C5 目标 patch |
|---|---|---|---|---|---|---|---|---|---|
| weekday post | 96.7 | 58.6 (59.3) | 80.1 | 85.0 (84.9) | 95.5 | 96.8 | 95.5 (95.3) | 99.7 | 99.8 |
| weekday L12 | 94.7 | 72.2 (72.2) | 76.6 | 94.6 (94.0) | 94.0 | 98.3 | 99.9 | 99.9 | 100.0 |
| month post | 98.9 | 83.1 (83.6) | 92.9 | 91.3 (90.9) | 98.1 | 99.0 | 95.8 (95.6) | 99.7 | 99.9 |
| month L12 | 99.5 | 92.7 (92.7) | 96.8 | 98.9 (98.8) | 99.1 | 99.4 | 99.9 | 99.9 | 100.0 |
| symbol post | 98.6 | 83.1 (82.4) | 95.4 | 79.5 (79.1) | 98.1 | 98.1 | 81.8 (81.7) | 98.4 | 99.0 |
| symbol L12 | 99.2 | 92.4 (92.0) | 96.1 | 99.1 (99.1) | 99.0 | 99.2 | 99.4 | 99.5 | 99.6 |

（C1、C5 是目标 loop 1–3 的均值；方法类别依次为 supervised、supervised、unlabeled-calib、supervised + 源状态、diagnostic、
supervised + validation、oracle、oracle、oracle。）

### 5.2 配对对比（确认集，pooled，pp [95% CI]）

| 域 / site | C3−C2 | C4−C3 | C5−C4 | C7−C4 | C12o−C4 | C6−C3 | C12p−C3 | C1−C12p |
|---|---|---|---|---|---|---|---|---|
| weekday post | **+26.4** [25.8, 27.1] | +10.5 [10.0, 11.0] | +4.3 [4.1, 4.6] | +4.2 | +4.1 | +10.4 | +11.7 | −0.0 [−0.3, +0.3] |
| weekday L12 | **+22.4** [21.8, 23.1] | +5.3 | +0.1 | +0.1 | +0.0 | −0.6 | +3.8 | −3.7 [−4.1, −3.3] |
| month post | +8.2 [7.7, 8.6] | +4.5 | +4.0 | +3.8 | +3.9 | +6.9 | +7.7 | −0.1 |
| month L12 | +6.2 | +1.0 | +0.1 | +0.1 | +0.1 | +0.2 | +0.5 | +0.1 |
| symbol post | **−3.5** [−4.0, −3.1] | +2.3 | **+17.2** [16.9, 17.5] | **+16.6** | +16.5 | **+18.6** | +18.5 | +0.5 |
| symbol L12 | +6.7 | +0.3 | +0.2 | +0.0 | +0.0 | −0.1 | +0.2 | −0.0 |

这些对比只是操作性诊断，**不是可加的因果分解**。v1 test 上的数值与确认集相差都在 1 pp 以内（`delta_transplant_paired_ci.csv`）。

### 5.3 按 pair 看（确认集，post-norm）

| pair | weekday C2 → C3 → C6 / C12p | weekday C4 → C7 | month C2 → C3 → C12p | month C4 → C7 | symbol C2 → C3 → C12p | symbol C4 → C7 |
|---|---|---|---|---|---|---|
| L1→L3 | 20.7 → 43.4 → 88.6 / 93.0 | 74.6 → 99.1 | 36.7 → 58.6 → 96.4 | 77.1 → 98.7 | 55.6 → 15.6 → 95.4 | 23.2 → 96.0 |
| L1→L2 | 65.1 → 83.0 → 96.3 / 96.5 | 99.3 → 100 | 96.2 → 98.5 → 99.9 | 99.8 → 100 | 85.2 → 70.3 → 99.7 | 73.8 → 99.7 |
| L2→L3 | 86.0 → 87.2 → 91.5 / 94.6 | 99.1 → 99.3 | 88.8 → 90.6 → 97.7 | 98.1 → 99.2 | 92.7 → 92.5 → 94.5 | 95.3 → 95.4 |
| L3→L1 | 44.4 → 99.0 → 98.7 / 99.0 | 100 → 100 | 82.6 → 100 → 100 | 100 → 100 | 72.3 → 99.4 → 99.4 | 99.3 → 99.7 |
| L2→L1 | 42.8 → 98.3 → 98.3 / 98.3 | 100 → 100 | 98.0 → 100 → 100 | 100 → 100 | 93.2 → 99.6 → 99.6 | 99.6 → 99.7 |
| L3→L2 | 92.6 → 99.3 → 99.3 / 99.3 | 100 → 100 | 96.4 → 100 → 100 | 100 → 100 | 99.3 → 99.7 → 99.7 | 99.6 → 99.7 |

### 5.4 计划中的情形规则（确认集；v1 test 计数相同）

| 域 / site | direct 确实失败（native − C2 ≥ 10 pp） | 情形 A | 其中 direct 确实失败 | 情形 B | 情形 C | 情形 D |
|---|---|---|---|---|---|---|
| weekday post | 4 | 3 | 2（L2→L1, L3→L1） | 1（L1→L2） | 0 | 1（L1→L3；C7 恢复 98%，C12o 恢复 99%） |
| weekday L12 | 4 | 4 | 4 | 0 | 0 | 0 |
| month post | 2 | 4 | 1（L3→L1） | 0 | 0 | 1（L1→L3；96% / 98%） |
| month L12 | 1 | 3 | 1（L1→L3） | 0 | 0 | 0 |
| symbol post | 3 | 3 | 1（L3→L1） | 0 | 0 | 2（L1→L3：98% / 98%；L1→L2：100% / 100%） |
| symbol L12 | 1 | 3 | 1（L1→L3） | 0 | 0 | 0 |

规则 A 在 C2 已经接近上限时也可能触发，所以另列“direct 确实失败”（偏离 #6）。

**对照与特异性**：
- C0（恒等）为 0%。C8（随机方向，范数 = ‖h_j′−h_j‖）≤ 0.2%；唯一例外是 symbol post，为 1.9–2.8%，同时有 21–25% 的答案变成无关 code，约等于机会水平的重新分配。
- C10（同 world 的错类 delta）成功 ≤ 0.7%，打到错类 code 的比例 `alt_hit` 见 CSV。
- C9（其他 world 的同类 delta）和 C11（edtrain 类均值 delta）在大多数对为 85–100%，但 post L1→L3 只有 16–61%，原因同样是未做范数匹配。

**编辑后本地 reader**（weekday post L1→L3，确认集）：direct 36.5%，C3 45.2%，C4 81.9%，C6 95.7%，C7 100%，native 100%。
失败编辑在写入点就读不出目标，与 v1 的结论 ④ 一致。

图：`results/pilot_v2/delta_transplant_heatmaps.{pdf,png}`、`delta_transplant_decomposition.{pdf,png}`（确认集）；
`figures/v2/delta_transplant_*_v1_test*` 为探索集。

---

## 6. Oracle semantic delta compatibility

问题：**真实反事实 delta h_i′ − h_i 本身能否作为 loop j 的更新？**（全部 oracle，只作诊断。）

| 确认集 | 结果 |
|---|---|
| C7（C4 范数匹配）| 36 个（域 × site × pair）中最低 95.4%（symbol post L2→L3），中位 99.9% |
| C5 − C7 | 最大 2.2 pp（post-norm pooled：weekday / month / symbol 为 +0.1 / +0.2 / +0.6 pp） |
| C12o（C4 × 验证 α）| 与 C7 相差 ≤ 0.1 pp（pooled） |
| C4 不做范数匹配 | 从 loop 1 出发偏低：symbol post L1→L3 23.2%、L1→L2 73.8%；weekday L1→L3 74.6%；month 77.1% |

**方向与幅度**（确认集，cos 与范数比均为 run 平均）：

| site | pair | ‖h_i′−h_i‖ / ‖h_j′−h_j‖（weekday / month / symbol） | cos(h_i′−h_i, h_j′−h_j) | cos(δ_i(h_j), h_j′−h_j)（direct） |
|---|---|---|---|---|
| post | L1→L3 | 0.61 / 0.61 / 0.45 | 0.49 / 0.54 / 0.61 | 0.20 / 0.34 / 0.51 |
| post | L1→L2 | 0.67 / 0.73 / 0.55 | 0.61 / 0.69 / 0.64 | 0.34 / 0.60 / 0.55 |
| post | L2→L3 | 0.91 / 0.83 / 0.82 | 0.73 / 0.73 / 0.82 | 0.49 / 0.61 / 0.71 |
| L12 | L1→L3 | 0.88 / 0.86 / 0.99 | 0.68 / 0.70 / 0.69 | 0.31 / 0.46 / 0.47 |

解读：
- loop 1 的真实语义 delta 在 post-norm 上更短，只有 loop 3 的 45–61%，和 loop 1 的 post-norm 状态整体更小一致。
  这是 **loop 本身的性质**，不是 editor 的问题。
- 两个 loop 的真实 delta 只有中等程度的对齐（cos 0.49–0.89），但下游计算对方向非常宽容：
  C7 编辑后的状态到 h_j′ 的相对距离 rel-L2 ≈ 1.0（与原状态 h_j 到 h_j′ 一样远），成功率仍为 99%。
  C12o 把 delta 放大到 2 倍（rel-L2 1.14）也是 99.4%。**成功不需要复现目标状态，只需要沿着一个相容的方向越过决策边界。**
- 所以情形 C（“真实 delta 跨 loop 不相容”）在任何域、任何 site 都不成立；情形 D（“幅度比方向更重要”）在从 loop 1 出发的 post-norm 对上成立。
- 方向并非无关：direct editor 的输出与 h_j′−h_j 的 cos 只有 0.20–0.51，范数却不小（‖δ_i(h_j)‖ / ‖h_j′−h_j‖ = 0.74–2.0），照样失败（weekday L1→L3 20.7%）。
  区别在于，C2 的方向错误来自 editor 读到了错误分布的输入，而 C3/C4 的方向已经足够好。
- **注意 ridge 收缩**：native editor 自己也偏短（‖δ_native‖/‖h_j′−h_j‖ = 0.79–0.95），所以对角线上 C12p 选出 α = 1.25–1.5（目标为 loop 3），
  native 也能因此提升（weekday L12 L3 从 88.7% 到 96.4%）。也就是说，“需要放大”的一部分是 RRR/ridge 的通用收缩，不全是 loop 的差异；
  但真实 delta 的长度差（0.45–0.61）是 loop 的差异。

---

## 7. Lexical controls（Stage 9）

**校准**（每域 100 个校准 world；规则预先固定）：

| 域 | 任务 | clean acc. | eligible | 最佳中性位置（loop 2 post 的 oracle patch） | 是否合格（≥ 50%） |
|---|---|---|---|---|---|
| weekday | A 中性后缀 | 100% | 100% | n1（0.0%） | 否 → **INCONCLUSIVE** |
| weekday | B 隐式查表 | 6.3%（7-way）；4-way 27%（机会 25%）；2-way 51%（机会 50%） | — | — | **INCONCLUSIVE**（模型做不了） |
| weekday | C 无 codebook（明天 / 昨天 / 后天） | 77.0%（+1 85–100%，−1 94–100%，+2 24–49%） | 68.9% | last（5.9%） | 否 → 单点中性 INCONCLUSIVE |
| month | A | 100% | 100% | n1（0.0%） | 否 |
| month | B | 0.6%（12-way）；4-way 29%；2-way 49% | — | — | **INCONCLUSIVE** |
| month | C | 71.4% | 68.6% | n1（0.0%） | 否 |

- 多位置后缀 patch（X 之后全部 token 在某个 loop 的 post-norm 一次性替换为反事实状态）：Task A 为 0–1.4%；Task C weekday 为 5.4–7.6%（≈ C0 的 5.2%），month 为 0–0.9%。
- **答案的信息在 X 之后不经过任何单个位置、也不经过单个 loop 的后缀状态**，而是由最后位置直接去 attend X（或更早的）状态。
  所以“中性 token 上的写入迁移”在这个模型和任务上无法用单点编辑检验。

**X 位置的因果测试**（300 个 test world，post-norm；loop 1–3 中 6 个有序对的平均）：

| 域 | 任务 | C1 native | C2 direct | C3 | C4 | C5 | eligible-only native / direct | 最差对（direct） |
|---|---|---|---|---|---|---|---|---|
| weekday | A | 94.5 | 76.8 | 84.7 | 95.1 | 99.2 | 同左（eligible 100%） | L1→L3：36.1（native 86.8） |
| weekday | C | 74.8 | 67.1 | 70.1 | 72.7 | 77.1 | 95.3 / 83.3 | L1→L3：50.9（eligible 58.1 vs native 90.4） |
| month | A | 98.7 | 82.3 | 91.6 | 96.5 | 99.8 | 同左 | L1→L3：34.6（native 96.5） |
| month | C | 67.0 | 62.9 | 61.3 | 63.3 | 68.7 | 95.2 / 89.3 | L1→L3：46.1（eligible 65.2 vs native 87.8） |

**reader 跨 loop 迁移**（A raw，loop 1–3）：
- X 位置：embedding 基线 100%，跨 loop 98.5–100%。
- 中性位置（Task A n1 / last）：loop 内 100%；跨 loop weekday 24–44%（embedding 基线 14.3%），month 17–33%（基线 8.3%），最差的对接近基线。
- weekday Task C last：loop 内 100%，跨 loop 29–49%。

**结论**：
- (1) 在非词汇位置，**“可读”本身就不跨 loop**，“可写”又因为没有单点中介而无法检验，所以 H-lex 只能判 **INCONCLUSIVE**。
- (2) 在词汇位置但不同任务格式下（Task A 的另一种 codebook 句式；Task C 无 codebook、需要对 X 做运算），两个域都**复现了“从 loop 1 出发写不过去”**：
  Task A 的 L1→L3 为 34.6–36.1%，native 86.8–96.5%；Task C 只算 eligible 样本时为 58–65%，native 88–90%。
  所以 v1 的现象不是 T2 模板特有的。
- (3) 情形 F（“分离消失或只是词汇性的”）**未确立**：读出一侧在 X 位置确实是词汇性的，但写入失败的结构跨任务稳定。

完整表格：`results/pilot_v2/stage9/lexical_summary.md`、`lexical_causal_results.csv`、`reader_transfer_summary.csv`。

---

## 8. Layerwise dynamics（Stage 10）

数据：WikiText（v1 的 align-val 文档，300 篇 × 16 个 token），以及 weekday / month / symbol 的 Stage-1 句子（train + val，P1 类别词与 P2）。
所有 4 × 24 层的输出、post-norm 状态和 embedding 都在 GPU 内算出统计量，只保存摘要（`results/pilot_v2/stage10/layerwise_dynamics.csv`）。
计算用 FP32，TF32 关闭；block 更新与 loop 边界 RMSNorm 分开统计。

**(1) 范数与早期层的“范数重置”**

| 语料 | loop | ‖h‖ loop 输入 | ‖h‖ layer 4 | 比值 | layer 24（pre-norm） | post-norm |
|---|---|---|---|---|---|---|
| WikiText | 1 | 1.0 | 3.0 | 3.0 | 34.2 | 23.7 |
| WikiText | 2 | 23.7 | 4.8 | 0.20 | 26.4 | 36.5 |
| WikiText | 3 | 36.5 | 6.0 | 0.16 | 23.7 | 43.2 |
| WikiText | 4 | 43.2 | 6.7 | 0.16 | 23.6 | 44.7 |

- loop 2–4 的前 4 层把输入状态缩小 4–8 倍，而逐层 cos(h_in, h_out) 仍为 0.6–0.9，即**沿原方向缩小，而不是擦除**。
- 到 layer 4–5 时，各 loop 的范数都落到 2–9。之后各 loop 的范数轨迹基本平行（图 `layerwise_norms.pdf`）。
- loop 1 没有可缩的东西，只是从 embedding 往上长。这是 loop 1 前几层与其他 loop 不同的最直接原因。

**(2) 同层跨 loop 的相似度**（loop1_gap = loop 2–4 之间的平均相似度 − 含 loop 1 的对的平均相似度）

| 指标 | 语料 | layer 1–3 | layer 4–12 | layer 13–24 | layer 12 相邻对 1–2 / 2–3 / 3–4 |
|---|---|---|---|---|---|
| update cos（中心化） | WikiText | 0.70 | 0.32 | 0.25 | 0.57 / 0.76 / 0.88 |
| update cos（中心化） | weekday P1 | 0.71 | 0.34 | 0.26 | 0.55 / 0.79 / 0.91 |
| update cos（单位范数，中心化） | WikiText | 0.71 | 0.32 | 0.25 | 同上 |
| state cos（RMS 归一化，中心化） | WikiText | 0.50 | 0.23 | 0.19 | 0.72 / 0.86 / 0.93 |

- raw vs 中心化（≤ 0.04）、原始 vs 单位范数（匹配更新范数，≤ 0.02）、原始 vs RMS 归一化（≤ 0.01）的差别都很小。所以 loop 1 的差异**不是均值或尺度造成的**。
- WikiText 与三个语义语料的结果一致，所以也**不是任务特有的**。
- **渐进收敛 vs 离散断点**：中后层（4–24）的步长比 (cos₂₃ − cos₁₂) / (cos₃₄ − cos₂₃)，中位数为 1.6（WikiText）、2.2 / 2.1 / 1.3（weekday / month / symbol P1）。
  1→2 这一步约比“几何收敛”预期大 1.3–2.2 倍，但没有出现断点。
- 前 1–3 层的大 gap 则与 (1) 的范数重置重合。

**(3) 有效秩**：WikiText 上 loop 1 的 layer 1–3 有效秩塌缩到 3–4（top-1 奇异值能量 0.84），loop 2–4 为 630–770。
对每个 token 做 RMS 归一化后回升到 453，说明塌缩主要来自少数 token 的超大激活，这些激活只在 loop 1 早期层出现。

**(4) 语义子空间角度**（类中心子空间 / 反事实 delta 子空间的平均主角，weekday P1）：
- loop 输入处 1–2 / 2–3 / 3–4 为 79° / 26° / 11°；
- layer 12 为 22° / 9° / 5°；
- layer 24 为 26° / 10° / 6°。
month、symbol 的模式相同（`semantic_delta_angles.pdf`）。

**情形 E 的判定**：**部分成立**。
- 几何上，loop 1 在所有控制下都保持不同。
- 但差异的大头是“从 embedding 出发 + 后续 loop 的早期范数重置”，中后层则是渐进收敛。
- 功能上，共享 editor 不需要 loop-1 专用参数（§11）。
- 详细表格见 `results/pilot_v2/stage10/loop1_specialization.md` 与 `loop1_gap_by_layer.csv`。

---

## 9. Jacobian causal responses（Stage 11）

设置：weekday、month；pair L1→L3、L3→L1、L2→L3；post-norm；96 个 jacdiag world。
- 用 FP32 模型副本，参数冻结，只让插入的状态 requires_grad。
- 对 m = logit(目标 code) − logit(源 code)，g_j = ∂m/∂h_j，梯度穿过真实的后续计算。不保留前缀的计算图，不做梯度裁剪。
- 7 种 delta：native、direct、源预测、源 oracle、目标 oracle、范数匹配的源 oracle、范数匹配的随机方向；α ∈ {0, .25, .5, .75, 1, 1.5, 2}。

**检查**（`results/pilot_v2/stage11/jacobian_checks.csv`）：
- 梯度全部有限；恒等插入与原始前向的 margin 最大差 0；梯度与前向 margin 一致。
- 有限差分在 ε = 0.05 / 0.5 时与 g·δ 的相关为 1.000，中位相对误差 < 1.3%；ε = 2 时相对误差 10–14%（目标 oracle 与 native 方向），非线性开始显现。
- BF16 与 FP32 的梯度 cos 为 0.998–0.999，margin 最大差 0.12 logit（weekday 上检查）。

**主要结果**（α = 1，三个 pair 合并）：

| delta | 成功率 weekday / month | cos(g, δ) | ‖δ‖ | 实际 Δm | 一阶预测 g·δ | Pearson（预测, 实际） | 符号准确率 |
|---|---|---|---|---|---|---|---|
| native δ_j(h_j) | 95.6 / 98.2 | 0.022 / 0.019 | 8.0 / 10.2 | 8.89 / 8.66 | 0.20 / 0.21 | -0.34 / -0.28 | 0.75 / 0.79 |
| direct δ_i(h_j) | 50.8 / 69.3 | 0.002 / 0.012 | 11.8 / 12.2 | 5.71 / 6.63 | 0.04 / 0.17 | -0.06 / -0.07 | 0.57 / 0.71 |
| 源预测 δ_i(h_i) | 76.2 / 83.0 | 0.023 / 0.019 | 7.8 / 9.7 | 7.48 / 7.52 | 0.19 / 0.20 | -0.27 / -0.19 | 0.75 / 0.78 |
| 源 oracle h_i′−h_i | 90.9 / 91.9 | 0.025 / 0.019 | 9.5 / 11.4 | 8.53 / 8.14 | 0.25 / 0.23 | -0.36 / -0.21 | 0.78 / 0.80 |
| 源 oracle，范数匹配 | 99.5 / 99.3 | 0.025 / 0.019 | 9.9 / 12.2 | 9.25 / 8.77 | 0.26 / 0.24 | -0.43 / -0.25 | 0.78 / 0.80 |
| 目标 oracle h_j′−h_j | 99.8 / 99.8 | 0.023 / 0.019 | 9.9 / 12.2 | 9.34 / 8.92 | 0.25 / 0.25 | -0.43 / -0.29 | 0.79 / 0.80 |
| 随机，范数匹配 | 0.0 / 0.1 | -0.000 / -0.001 | 9.9 / 12.2 | 0.18 / 0.30 | -0.00 / -0.01 | 0.50 / 0.41 | 0.75 / 0.71 |

‖g_j‖ ≈ 1.03（weekday）/ 1.04（month）。一阶预测随 α 的准确度（合并全部 delta 与 pair，weekday / month）：α = 0.25 时 Pearson 0.82 / 0.85，中位 actual/pred 1.38 / 1.43；α = 0.5 时 0.20 / 0.27（4.2 / 6.6）；α = 1 时 −0.20 / −0.13（19.8 / 19.9）。
控制 log‖δ‖ 后的解释力（α = 1，非随机 delta 合并）：R²(success ~ log‖δ‖) = 0.002 / 0.014，加入 cos(g, δ) 后为 0.026 / 0.020；偏 Spearman(success, cos ∣ log‖δ‖) = 0.09 / 0.05。

**解读**：
- (1) 下游梯度与**所有**语义 delta 几乎正交，目标 oracle 也不例外：cos(g, δ) ≈ 0.02，恰好是 d = 2048 中两个随机向量的典型 |cos|（1/√2048 ≈ 0.022）。范数匹配的随机方向平均为 0.000（正负抵消）。
- (2) α = 1 时实际 Δm 是一阶预测 g·δ 的约 15–30 倍（中位）；语义 delta 的 Pearson 为负（−0.19 到 −0.43；direct 约 −0.07），符号准确率 0.75–0.80，与随机方向的 0.71–0.75 相近。
- (3) 只有 α = 0.25 时一阶预测还可用（Pearson 0.82 / 0.85，中位 actual/pred 1.38 / 1.43）；从 α = 0.5 起迅速失效。
- (4) 路径积分梯度（8 个中点，world 0–15）的中位数与实际值一致（actual/IG ≈ 1.0，这由 completeness 保证），但逐样本 Pearson 只有 0.1–0.6，
  说明沿路径存在陡峭的非线性转变（随机方向因为近似线性，Pearson 为 1.0）。
- (5) 控制 log‖δ‖ 后，cos(g, δ) 对成功率几乎没有解释力（R² 从 0.002–0.014 升到 0.020–0.026）。
- (6) 剂量-响应曲线（图 `jacobian_dose_response.pdf`）显示两种不同的失败方式：
  - 源预测 delta 和源 oracle delta 在 L1→L3 上是**阈值右移**：α = 0.75 时成功率仅 3–8%，α = 1.5 时达 89–99%。这是幅度不足。
  - direct editor 是**低平台**：weekday L1→L3 在 α = 2 时仍只有 27%，month 为 24–36%。这是方向错误，放大救不回来。
  这与 §5（C6 / C12p 能补 C3，却补不了 C2）相互印证。

结论：**局部 Jacobian 不能解释哪些 delta 能跨 loop 生效**。响应是开关式的，由 delta 沿一条相容方向的**幅度**是否越过阈值决定。
这与 §6“幅度比方向更关键”一致。图：`results/pilot_v2/stage11/jacobian_dose_response.pdf`、`gradient_alignment.pdf`。

---

## 10. Dense Transformer references（Stage 12）

- 模型：Qwen2.5-1.5B（`8faed76`，28 层，d = 1536，在共享 HF cache 中下载一次）。只做 weekday 的 T2 codebook。
- 深度四等分：四分点（layer 7 / 14 / 21 / 28）作为“loop 边界”，四等分段中点（4 / 11 / 18 / 25）类比 loop 内 layer 12。
- 校准：clean acc. 91.4%，eligible 83.6%。
- **仅作参照**：两个模型在规模、深度、训练数据和目标上都未匹配。

有效目标为 native 和目标 patch 都 ≥ 80% 的 site。四分点 3（layer 21）和段中点 3（layer 18，native 40%）此时已经不再是查询 token 上的因果中介，所以合并时排除（偏离 #4）。

| 条件（有效目标上合并） | Ouro post | Ouro L12 | Qwen 四分点 | Qwen 段中点 |
|---|---|---|---|---|
| C1 native | 96.6 | 94.0 | 90.5 | 92.0 |
| C2 direct | 59.3 | 72.2 | 62.3 | 68.3 |
| C3 transplant | 84.9 | 94.0 | 76.2 | 81.6 |
| C4 oracle 源 δ | 95.3 | 99.9 | 80.0 | 85.8 |
| C7 范数匹配 | 99.7 | 100.0 | 82.1 | 90.3 |
| C5 目标 patch | 99.9 | 100.0 | 92.3 | 92.3 |

（Ouro 列为 v1 test worlds，与 Qwen 的测试 world 相同。）

- Qwen 里不同深度之间的 editor 直接迁移同样失败，输入错配同样是一大块（C3−C2 约 +13–14 pp）。
- 但**真实 delta 在 Qwen 的不同深度之间不如在 Ouro 的不同 loop 之间相容**：C5−C7 为 2–10 pp，Ouro ≤ 0.2 pp。
  有时甚至需要范数匹配都补不齐（四分点 Q1→Q2：C7 60.7% vs C5 92.5%）。
- 查询 token 上的 reader 在 Qwen 各深度间也是 100%，embedding 也是 100%，同样是词汇性的。
- Qwen 不同四分段的同相对层 update cos ≈ 0（−0.03 到 0.03），state cos 0.57–0.76。Ouro 同层跨 loop 的 update cos（中心化，layer ≥ 6）在 loop 2–4 之间为 0.49–0.94，含 loop 1 的对为 0.28–0.71。
  也就是说，Ouro 的不同 loop 确实比稠密模型的不同深度更像“同一个算子”。

详见 `results/pilot_v2/stage12/dense_summary.md`、图 `figures/v2/dense_vs_ouro.pdf`。

---

## 11. Shared editor experiment（Stage 13）

设置：post-norm，loop 1–3，v1 test worlds（**探索性**，没有确认集）；rank r = N−1，λ 在验证 world 上选择。
所有方法使用同一批 192 个拟合 world、同样数量的标注对：loop-specific 的每个 loop 用 1/3 的 world（按 world k mod 3 划分），共享方法合并使用。
另有 M1full（每个 loop 用全部 world，3 倍标签）作参照。

| 域 | 方法 | loop 1 | loop 2 | loop 3 | 平均 | 最差 loop | Δ 平均 vs M2 [CI] | 参数量 |
|---|---|---|---|---|---|---|---|---|
| weekday | M1 loop-specific（匹配） | 99.2 | 98.5 | 94.0 | 97.2 | 94.0 | +0.2 [−0.1, +0.6] | 86,016 |
| weekday | **M2 共享 1–3** | 99.0 | 98.4 | 93.5 | 97.0 | 93.5 | 0 | **28,672** |
| weekday | M3 共享 2–3（loop 1 未见） | **67.3** | 98.7 | 93.4 | 86.5 | 67.3 | **−10.5** [−11.1, −10.0] | 28,672 |
| weekday | M4 loop-1 专用 + 共享 2–3 | 99.2 | 98.6 | 93.5 | 97.1 | 93.5 | +0.1 | 57,344 |
| weekday | M5 共享 + 每 loop 中心化 / 缩放 | 99.0 | 97.2 | 88.7 | 95.0 | 88.7 | −2.0 | 34,819 |
| weekday | M6 共享，rank 2r（容量对照） | 100.0 | 100.0 | 98.7 | **99.6** | 98.7 | **+2.6** [2.2, 3.0] | 53,248 |
| month | M1 / M2 / M3 / M4 / M5 / M6 | — | — | — | 98.8 / 98.7 / 98.6 / 98.6 / 98.1 / 99.3 | 96.7 / 96.2 / 96.4 / 95.9 / 94.2 / 97.9 | M6 +0.6 | 147k / 49k / 49k / 98k / 55k / 94k |
| symbol | M1 / M2 / M3 / M4 / M5 / M6 | — | — | — | 98.5 / 98.5 / 95.8 / 98.5 / 98.2 / 98.7 | 96.0 / 95.9 / 91.5 / 95.9 / 95.0 / 96.5 | M3 −2.7 | 147k / 49k / 49k / 98k / 55k / 94k |

成本：每个 editor 在 CPU 上的拟合时间 ≤ 5 秒；测试共 195,300 次因果运行，用 1 张 B300 约 4.6 分钟。

解读：
- **一个在 loop 1–3 上共享训练的低秩 editor 就足够**：它与 loop-specific editor 持平，参数只有 1/3；容量翻倍后（M6）比 loop-specific 还好。
- 前提是训练数据覆盖 loop 1：只在 loop 2–3 上训练时，到 loop 1 掉 32 pp（weekday）。这说明问题在训练**分布**，不在于缺一个 loop 专用的写入子空间。
- 每 loop 中心化 / 缩放（M5）反而略差：在已覆盖所有 loop 的共享训练里，额外的归一化损失了有用的 loop 间尺度信息。
- 与 §5 一致：“不可写”主要来自 editor 只见过一个 loop 的输入分布，以及 loop 间的 delta 幅度差。

---

## 12. Confounders and negative results

**混杂与局限**
1. **读出的词汇性**：查询 token 上的 reader 跨 loop 100%，输入 embedding 同样 100%。匹配情形 B 的“可读”一侧不能当作“抽象语义坐标共享”的证据。
2. **C3 / C12p 需要同一输入在源 loop 的状态**。源 loop 在前（i < j）时，可以在同一次前向里得到。
   源 loop 在后（i > j，例如 L3→L1）时需要一次额外前向，属于诊断，不是可部署的方法。
3. **α 在验证 world 上选择**，C12p 属于 supervised + validation。一部分“需要放大”来自 ridge/RRR 的通用收缩：native 对角线也会选 α > 1（§6）。
4. **只用 T2 模板**做 Stage 8。格式依赖性（v1 已发现）只通过 Stage 9 的 Task A / C 部分复核。
5. **多重比较**：报告了数百个 CI，没有做多重校正。所有 Stage 8 以外的结论都是探索性的。
   确认集只覆盖 Stage 8，Stage 7 的确认集部分复用了它的运行。
6. Stage 13 只在 v1 test worlds 和 post-norm 上做，且是同一种 RRR 形式。
7. Qwen 参照未匹配：只有 weekday，四分点 3 不是有效中介。
8. Jacobian 用 FP32 副本，与 BF16 主实验的 margin 最多差 0.12 logit；只覆盖 3 个 pair、2 个域。
9. Stage 10 的“步长比”是描述性统计，没有统计检验。
10. symbol 域在 post L1→L3 上 C3 < C2（−3.5 pp）：源 editor 在源状态上的 delta 太短（‖δ‖/‖h_j′−h_j‖ = 0.43），反而不如 direct。说明“输入匹配”的收益依赖于幅度。

**阴性结果**
- Task B（隐式查表）在 7 / 4 / 2-way 下都在机会水平附近（两个域都是），**INCONCLUSIVE**。
- 中性后缀位置不是因果中介：单点与多点 patch 都 ≤ 8%，**INCONCLUSIVE**。
- 无标签目标中心化（C2ctr）并非总是有益：weekday L12 L3→L1 从 97.2% 降到 88.2%（确认集），L3→L2 从 96.4% 降到 89.3%。
- 每 loop 中心化 / 缩放的共享 editor（M5）不如普通共享 editor。
- 一阶 Jacobian 的解释力 ≈ 0。
- 第一次 Stage 10 作业（86389，FP64）因过慢被取消；计入 GPU 账本。

---

## 13. GPU budget and run log

**v2 新增 3.78 GPU-h**（上限 6；计划前估计约 2.3），**累计（v1 1.69 + v2）5.47 GPU-h**，全部来自 `sacct`（ElapsedRaw × GPU 数）。共 28 个 Slurm 作业：27 个完成；1 个取消（86389，第一次 Stage 10，FP64 太慢，0.132 GPU-h，已计入）；没有失败作业。

| 阶段 | 作业数 | GPU-h |
|---|---|---|
| smoke | 1 | 0.019 |
| Stage 8 验证集 α 扫描 | 3 | 0.214 |
| Stage 9 | 8 | 0.579 |
| Stage 10 | 2 | 0.391 |
| Stage 8 v1 test worlds | 3 | 0.795 |
| Stage 7 integer clean 状态 | 2 | 0.028 |
| Stage 11 | 1 | 0.857 |
| Stage 12 | 2 | 0.023 |
| Stage 8 确认集 | 3 | 0.776 |
| Stage 13 | 3 | 0.096 |
| **v2 合计** | **28** | **3.78** |

吞吐（smoke test）：weekday 约 1,070 次因果运行/秒，month 约 720 次/秒；峰值显存：Stage 8 为 4–7 GB，Stage 10 为 7.4 GB，最高的是 Stage 11（FP32 自动微分）的 33.2 GB。超出计划估计的主要是 Stage 11（0.86 GPU-h）和 Stage 8 的 month/symbol 运行（12 类，运行数多）。

- 所有 GPU 作业都通过 `sbatch` 提交到 B300q，每个作业 1 张 GPU，没有前台 `srun`；CPU 拟合与分析在登录节点以 `nice` 运行，最多 16 线程。
- 新增磁盘：`cache/pilot_v2/` 约 11 GB（上限 30 GB；其中 Stage 9 的 edtrain/test 状态约 8 GB；clean 状态只保存 8 个 site，Stage 10 只保存摘要）。
- Stage-8 逐运行 parquet（约 175 MB）不进入 git，`results/pilot_v2/stage8/RUNS_MANIFEST.json` 记录其 sha256；提交的是逐 world 的 parquet，表格可以从它重算。
- 逐作业明细（作业号、命令、状态、时长、GPU-h、峰值显存、日志路径）：`results/pilot_v2/RUN_LOG.md`、`budget_v2.json`。

---

## 14. Go/No-Go

| 方向 | 判定 | 理由 |
|---|---|---|
| 继续 LoopLens，主线改为“loop 间可写性相容到幅度为止” | **Go** | 确认集结果：C7 ≥ 95.4%（36/36）、C5−C7 ≤ 2.2 pp、C12p ≈ native；跨两类 world 集合稳定 |
| “共享 editor”作为实用结论 | **Go（需确认）** | M2 = M1，参数只有 1/3；M6 更好；目前只在 v1 test 上 |
| 把 v1 的“readable but not writable”作为主要卖点 | **有条件**：需要改写 | 匹配后成立，但读出一侧是词汇性的；非词汇位置无法单点检验 |
| “loop 1 是另一种计算” | **No-Go**（不再作为主张） | 几何差异主要来自 embedding 起点与早期范数重置；功能上共享 editor 不需要 loop-1 专用参数 |
| 立即开展架构实验 | **No-Go（暂缓）** | v2 的失败可以用分布覆盖和幅度在不改架构的情况下解释和修复；目前还没有一个需要改架构才能检验的机制假设 |

---

## 15. Recommended next experiment

**一个实验**：**无标签幅度校准 + 共享 editor 的确认运行**（预计 ≤ 1.5 GPU-h）。
1. 用一个**完全无标签**的标量，替代 C12p 的验证 α：取 loop i 与 loop j 在 WikiText（或 edtrain 无标签状态）上的语义 delta 范数比，
   或 post-norm RMS 比，作用于 C3（源 editor 在源状态上）以及只用前向可得的 i < j 方向。
   检验这个零标签方法能否在新确认 world 上达到 native 的 2 pp 以内。
2. 同时在新确认 world 上冻结测试 Stage 13 的 M2 / M6（共享 editor），加入 L12 site 与 integer 域。
3. 预先固定的成功标准：weekday / month 合并后，无标签标量版 C3 与 native 的差的 CI 上界 ≤ 3 pp；M2 − M1 的 CI 下界 ≥ −1 pp。

**如果有余力**：用多位置编辑（X 及其后全部位置，在全部 loop）重新检验非词汇位置的读写分离（为 H-lex 提供一个可检验的版本）；
用 Stage 10 的“早期范数重置”做一个小的干预实验：在 loop 2 的 layer 1–4 冻结范数缩放，看 delta 相容性是否改变。这仍是分析性实验，不涉及训练。
