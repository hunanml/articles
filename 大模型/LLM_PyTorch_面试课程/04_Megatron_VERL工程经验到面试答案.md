# Megatron / VERL 工程经验 → 面试答案

> 目的：先完成白板题，再用 1～2 句真实工程语境证明“做过、测过、踩过坑”。工程经验不能替代正确实现；未经验证的数字、规模和因果关系不能说成事实。

## 1. 使用原则

标准回答结构：

1. **理论/代码**：先回答题目本身，写清公式与 shape。
2. **工程插入句**：说明相同不变量在生产系统中如何出现。
3. **证据**：指标、实验对照、故障或测试。
4. **边界**：区分自己直接负责、团队共同完成和仅了解的部分。

推荐句式：

> “白板版本我先用最直接的实现保证正确性。类似的不变量在我做的 Megatron [模块] 中也出现过；当时主要约束是 [约束]，我通过 [改动/测试] 验证 [结果]。生产版本还会额外考虑 [并行/显存/容错]。”

不要在开始写代码前讲五分钟项目背景；工程插入应出现在正确实现之后或 trade-off 追问中。

## 2. 事实等级

| 等级 | 可以怎么说 |
|---|---|
| A：代码、提交、实验报告可验证 | 直接陈述，并准备解释实现与测试 |
| B：参与过但数字记不清 | 说设计和方向，不给精确百分比 |
| C：团队项目、并非本人主导 | 明确“团队做了……，我负责……” |
| D：推测或课程示例 | 只能作为假设分析，不能包装成经历 |

当前课程可从 Megatron 代码验证的内容包括：RL sequence packing、packed position/loss mask、`PackedSeqParams`、按 bin 加载、sequence count、packing efficiency、跨 rank 分布统计等。VERL 多目标 RL 与 256×A100 的个人归属和指标未在当前材料中验证，下面保留为待填写模板。

## 3. 课程题 → 工程经验插入句

### 3.1 Attention mask / packed sequence

**题目**：实现 causal attention 或 padding mask。

**先答代码**：每个 query 对 key 维做 softmax；causal mask 禁止未来 token；packed sequence 还必须防止不同样本之间互相 attention。

**工程插入句**：

> “我在 Megatron 的 RL sequence packing 路径里处理过同类问题。多个变长 trajectory 放进同一 bin 后，单纯下三角 causal mask 不够，还需要用 cumulative sequence lengths 描述每个子序列边界，并为每段重置 position、对齐 loss mask，避免样本间信息泄漏。”

**可继续追问的点**：

- `cu_seqlens` 描述每段的起止位置；
- token、position、loss mask 和 advantage/logprob 必须保持同一映射；
- next-token loss 相对输入错一位；
- 正确性测试应比较 packed/unpacked loss 或 logprob；
- 空 bin 可用于保证分布式 rank 迭代次数一致。

### 3.2 Tensor reshape / packed batch reconstruction

**题目**：拆头、并头或恢复原始 sequence。

**工程插入句**：

> “这种 reshape 不只是语法问题。我在 packing 数据路径中需要维护 sequence-to-bin、start offset 和原始长度映射；任何一个 offset 错位都会让 token、advantage、old/ref logprob 对不上，所以我习惯先写 shape/offset ledger，再做 round-trip 测试。”

### 3.3 KV cache

**题目**：给 attention 增加 KV cache。

**工程插入句模板**：

> “我会先用动态 concat 证明 full/cached parity，再讨论生产版本。结合我在 Megatron 大规模训练中处理显存和并行状态的经验，cache 需要纳入每层、每 rank 的内存预算，并避免每步重新分配；如果是服务场景，我会优先考虑预分配 paged/static cache、请求取消和 prefix 生命周期。”

不要暗示训练 packing 就等同于推理 KV cache；两者共同点是 shape、边界和内存管理，不是同一功能。

### 3.4 GQA

**题目**：把 MHA 改成 GQA。

**正确插入方式**：

> “GQA 先保证 $H_q\bmod H_{kv}=0$，每组 query heads 共享 K/V。工程上它直接降低 KV 参数和推理 cache/带宽；在 tensor parallel 下，我还会检查 Q heads、KV heads 如何分片以及每个 rank 是否能整除，而不会只看单卡 shape。”

**禁止直接使用的示例**：

> “我们把 `num_kv_heads=4`，显存省 35%，all-reduce 模式变了。”

除非这是你的真实配置与实测，否则不能说。原因：

- cache 理论缩放主要由 $H_{kv}/H_q$ 决定，但总显存还包含权重、激活和 allocator；
- 是否改变 all-reduce 取决于具体 tensor-parallel 切分和实现，不能由 `num_kv_heads` 单独推出；
- 应替换为真实的 `Hq/Hkv`、上下文长度、batch、dtype、测量口径和通信变化。

**可填写版本**：

> “在 [模型/实验] 中，$H_q=[ ]$、$H_{kv}=[ ]$、上下文 [ ]、dtype [ ]。相对 MHA，[KV cache/峰值显存] 从 [ ] 到 [ ]，吞吐/延迟从 [ ] 到 [ ]；并行侧改变的是 [具体 collective 或分片]，证据来自 [profiler/log]。”

### 3.5 RoPE

**题目**：实现 RoPE，支持 cached decode。

**工程插入句**：

> “在 Megatron 的 packed/variable-length 路径中，position id 和 sequence boundary 是独立的一等数据；这和 cached RoPE 的核心约束相同——不能用张量局部下标冒充绝对位置。我的验证方式会包含 position reset、不同 chunk 切分以及 full/cached parity。”

### 3.6 RMSNorm / LayerNorm / 混合精度

**题目**：五分钟实现 norm。

**工程插入句**：

> “白板实现里我会在最后一维归一化，并用 float32 accumulation。大规模混合精度训练中，这类局部数值选择会影响 NaN、梯度和重跑成本，所以除了和框架 reference 对齐，我还会检查 fp16/bf16 的 finite gradient。”

### 3.7 Cross entropy、mask 与 sample accounting

**题目**：实现 `label_smoothing + ignore_index`。

**工程插入句**：

> “我在 RL packed batch 中遇到过类似的 reduction 语义：padding、prompt token 和 generation token 不应等权进入 loss；除了 loss mask，还要正确统计有效 token 和真实 sequence 数，否则训练日志、吞吐和 scheduler 都会失真。”

可继续说：next-token logprob 要 shift；all-ignore 返回可微 0；分布式 reduction 需要明确按 token 还是按 sequence 加权。

### 3.8 SwiGLU / Transformer block

**题目**：实现 SwiGLU。

**工程插入句**：

> “Megatron 风格的 FFN 不只是 `Linear-ReLU-Linear`；SwiGLU 有 gate/up/down 三个投影。白板上先保证逐元素门控和残差 shape，工程上再考虑 tensor-parallel column/row split、通信位置以及 fused kernel。”

### 3.9 DataLoader / sequence packing 优化

**题目**：如何提高变长 batch 利用率？

**60 秒答案**：

> “问题不是 DataLoader 本身慢，而是变长 RL trajectory pad 到固定长度造成无效 attention/MLP 计算。我会按长度把 sequence 装入固定 token budget 的 bin，保存 sequence-to-bin、start、length、position、loss mask 和 `cu_seqlens`。正确性上防止跨 sequence attention，并验证 packed/unpacked logprob/loss；性能上看 actual tokens / capacity、tokens/s、峰值显存和 rank 间 bin 不均衡。分布式场景还要保证各 rank 相同迭代数，并避免每 step 重建 metadata 或 host-to-device copy。”

**对应 STAR 模板**：

- Situation：trajectory 长度分布 [填写 P50/P95]，padding 浪费 [填写]。
- Task：在不改变 objective 的前提下提高 token 利用率。
- Action：bin packing、packed metadata、边界 mask、sample accounting、分布式均衡、缓存 metadata。
- Result：packing efficiency [ ]→[ ]，throughput [ ]→[ ]，峰值显存 [ ]→[ ]，数值 parity [误差]。

## 4. VERL 多目标 RL → 面试答案

由于当前没有简历/代码证据，下面是结构模板，必须填入你的真实算法与指标。

### 4.1 “你如何组合多个 reward？”

> “我们有 [目标 A/B/C]，原始尺度分别是 [ ]。直接固定加权会让 [某目标] 主导，因此我先做 [归一化/clip/rank/whitening]，再使用 $r=\sum_i w_i r_i$ / [真实方法]。权重由 [离线 sweep/约束/Lagrangian/业务优先级] 决定，并监控每项 reward、KL、entropy、长度和最终业务指标，避免总 reward 上升掩盖单项退化。”

准备回答：

- reward 是否 token-level 或 sequence-level；
- 是否共享 baseline/advantage；
- 不同 reward 方差和延迟如何处理；
- reward hacking、长度偏置、Pareto 冲突如何发现；
- train/inference 分布差异如何评估。

### 4.2 “如何 debug RL 不稳定？”

按层排查：

1. 数据与 mask：prompt/response 边界、padding、packing parity；
2. 概率：old/current/ref logprob 对齐、token shift、ratio 分布；
3. objective：advantage、clip fraction、KL、entropy、reward 分项；
4. 数值：NaN/Inf、grad norm、mixed precision；
5. 分布式：跨 rank sample count、straggler、collective hang；
6. 系统：rollout/update 版本一致性、队列陈旧度、checkpoint 恢复。

工程插入句：

> “我不会只看 aggregate reward；我会把数据语义、概率比、objective 和分布式系统四层指标拆开，以最小 batch 做 reference parity，再放大规模。”

## 5. 256×A100 recipe → 面试答案

只有在规模确为本人项目时才使用“256×A100”。推荐回答结构：

> “规模本身不是重点。我负责的是 [明确边界]。recipe 由模型/优化器状态、activation、sequence length、rollout 并发和网络拓扑共同决定；我先根据内存选 DP/TP/PP/CP/[FSDP]，再用 profiler 判断 compute、communication、input 还是 rollout bottleneck。扩到 256 卡时重点监控 MFU/tokens-s、collective 时间、straggler、OOM/NaN、样本吞吐与恢复时间。”

必须准备真实数字：

| 项目 | 你的真实值 |
|---|---|
| 模型规模、sequence length | [填写] |
| 256 卡是否单集群、节点数 | [填写] |
| DP/TP/PP/CP/EP 配置 | [填写] |
| global/micro batch | [填写] |
| 精度、重计算、ZeRO/FSDP | [填写] |
| rollout 与训练资源比例 | [填写] |
| 主要瓶颈与 profiler 证据 | [填写] |
| 吞吐/MFU/step time 改善 | [填写] |
| 最大故障与恢复方案 | [填写] |

### 常见追问

- 为什么不是更大的 TP？网络拓扑与小 GEMM/通信 trade-off。
- 如何保证 global batch 语义？梯度累积、有效 token/sample accounting。
- 某 rank 慢怎么办？分解 dataloader、kernel、collective、负载长度分布。
- 如何复现？锁定代码、容器、数据、seed、recipe 和 topology。
- 如何容错？checkpoint 频率、异步保存、job retry、数据消费状态。

## 6. 30 秒、90 秒、3 分钟项目版本

### 30 秒

> “我做过 Megatron RL 的变长 sequence packing/data path，重点不是简单拼接，而是保持 attention boundary、position、loss/logprob 和 sample accounting 一致，并处理分布式负载均衡。这让我在白板写 attention/cache 时会先定义 shape 和不变量，再用 packed/unpacked 或 full/cached parity 验证。”

### 90 秒

按“问题 → 约束 → 改动 → 正确性 → 性能 → 反思”各一句。数字必须使用真实测量。

### 3 分钟

增加：替代方案、失败实验、分布式放大后出现的新瓶颈、下一版设计。

## 7. 面试前证据表

每个简历 bullet 都填完再使用：

| 简历陈述 | 本人职责 | baseline | 改动 | 指标口径 | 结果 | 正确性证据 | 最大坑 |
|---|---|---|---|---|---|---|---|
| Megatron DataLoader/packing | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| VERL 多目标 RL | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| 256×A100 recipe | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |

## 8. 红线

- 不编造百分比、卡数、head 配置或生产事故。
- 不把团队成果全部说成个人成果。
- 不把理论推导说成实测结果。
- 不把 packing、KV cache、GQA 混成同一项优化。
- 不只报吞吐；同时说明正确性、质量和测量口径。
