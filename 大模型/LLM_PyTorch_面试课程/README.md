# LLM 理论与 PyTorch 编码面试课程

> 目标：为 60 分钟 LLM theory specific coding interview 做针对性准备。重点不是背 API，而是能够把公式翻译成形状正确、数值稳定、可测试的 PyTorch 代码，并清晰解释思路。

## 课程产出

完成后应能在无网络环境下：

1. 说清 Transformer 前向传播中每个张量的形状。
2. 在 20～30 分钟内实现 MHA/GQA + RoPE + KV cache。
3. 在 5～10 分钟内实现 LayerNorm/RMSNorm 和 SwiGLU。
4. 实现带 label smoothing、`ignore_index` 的 cross entropy。
5. 正确处理 causal/padding mask、RoPE offset、cache 和 device/dtype。
6. 解释训练与推理的差异，包括 teacher forcing、KV cache 和采样。
7. 用小规模测试定位 shape、mask、cache、梯度和数值稳定性问题。
8. 把 Megatron/VERL/大规模 RL 经验压缩成可信的 30～90 秒面试答案。
9. 将文本 LLM 能力迁移到 Voice AI：audio token、流式 cache、打断、长音频和端到端延迟。
10. 系统回答优化器、初始化、正则化、混合精度、并行、微调和推理等深度学习/大模型基础题。
11. 对真实项目和论文进行数据、模型、实验、系统、失败案例和反事实层面的深挖。
12. 熟练完成 reshape、broadcast、gather、mask、segment reduction、采样和 autograd 等 Tensor 操作。
13. 面向无编码技术二面，深入解释 ML 基础、端到端训练、数据治理、模型监控以及 prefill/KV cache 的系统取舍。
14. 从 MDP、Bellman、价值学习推导到 policy gradient、PPO/GRPO，能实现并验证 Q target、advantage、概率比、clipping 与 response mask。

## 准备优先级

- **P0，决定是否通过（60%）**：PyTorch 模块实现、shape manipulation、调试、沟通和时间管理。
- **P1，高频区分项（30%）**：Attention + RoPE + KV cache、GQA、label-smoothed CE。
- **P2，快速拿分（10%）**：Norm、SwiGLU、最小训练步骤。
- **其次，能讨论即可**：FlashAttention、采样、分布式、量化、MoE。

完整的邀请函逐条映射和不漏项清单见 `03_要求覆盖与优先级.md`。

## 文件说明

| 文件 | 用途 |
|---|---|
| `01_课程讲义.md` | 7 天冲刺计划、理论、实现模式和调试方法 |
| `02_模拟面试.md` | 基础场与高频综合场两套 60 分钟模拟面试 |
| `03_要求覆盖与优先级.md` | 面试要求、重点层级、覆盖矩阵与最终清单 |
| `04_Megatron_VERL工程经验到面试答案.md` | 课程题到真实工程经历的插入句、STAR 模板和证据表 |
| `05_Retell_Voice_AI业务语境.md` | Audio tokenization、流式推理、低延迟、长音频与电话系统设计 |
| `06_章节小测试.md` | 13 组限时小测试，覆盖理论、shape、调试、工程和 Voice AI |
| `07_章节小测试答案.md` | 独立答案、评分点与错误边界 |
| `08_深度学习基础与项目论文深挖.md` | 深度学习/大模型基础知识地图，项目与论文深挖模板 |
| `09_项目论文模拟追问.md` | 25 分钟项目深挖、20 分钟论文评审和 Tensor 快速编码 |
| `10_第二次技术面试课程.md` | 无编码二面课程、prefill/KV cache、端到端训练、监控与 60 分钟模拟 |
| `micro_quiz_problem.py` | 每题 3～8 分钟的 PyTorch 微型编码骨架 |
| `micro_quiz_solution.py` | 微型编码参考实现 |
| `test_micro_quiz_solution.py` | 微型题自动测试；可切换 import 测自己的实现 |
| `interview_problem.py` | 候选人版题目骨架，练习时只打开此文件 |
| `solution.py` | 参考实现，完成练习后再看 |
| `test_solution.py` | 无 pytest 依赖的单元测试 |
| `advanced_interview_problem.py` | RoPE、GQA、KV cache、Norm、SwiGLU、Loss 综合题 |
| `advanced_solution.py` | 高频综合题参考实现 |
| `test_advanced_solution.py` | cache parity、loss parity 等高级测试 |
| `tensor_operations_problem.py` | 20 道 PyTorch Tensor 操作专项题 |
| `tensor_operations_solution.py` | Tensor 专项参考实现 |
| `test_tensor_operations_solution.py` | Tensor 专项自动测试 |
| `second_interview_problem.py` | Prefill、chunked prefill、静态 KV cache 候选人版骨架 |
| `second_interview_solution.py` | 第二次技术面试动手实践参考实现 |
| `test_second_interview_solution.py` | Prefill/decode parity、容量与静态 cache 测试 |
| `bpe_problem.py` | BPE 候选人版：pair 统计、非重叠合并、规则训练与编码 |
| `bpe_solution.py` | BPE 动手题参考实现 |
| `test_bpe_solution.py` | 词频加权、确定性 merge、停止条件与编码测试 |
| `rl_problem.py` | LLM 强化学习候选人版：log-prob、return、GRPO advantage 与 PPO loss |
| `rl_solution.py` | 强化学习练习参考实现 |
| `test_rl_solution.py` | PPO 裁剪、terminal return、mask 与组内 advantage 测试 |
| `速查表.md` | 面试前 15 分钟复习 |

## 推荐学习路径

### 7 天版本（每天 1.5～2 小时）

- Day 1：张量、广播、矩阵乘法、autograd。
- Day 2：LayerNorm、RMSNorm、SwiGLU，训练到 5～10 分钟写完。
- Day 3：MHA、causal/padding mask 与 softmax 边界。
- Day 4：RoPE、KV cache，以及 full/cached decode parity。
- Day 5：GQA/MQA、cache trade-off；填写 Megatron/VERL 工程证据表。
- Day 6：cross entropy、训练/推理；学习 Voice AI tokenization、延迟和打断。
- Day 7：完成高频综合模拟，追加 10 分钟工程经历与 Retell 业务追问。

### 项目/论文强化版本（额外 3 天）

- Day 8：深度学习与大模型基础知识地图；完成 Tensor 操作第 1～10 题。
- Day 9：Tensor 操作第 11～20 题；选择一个真实项目填写全部深挖问题。
- Day 10：选择一篇真正读过的论文，完成三层阅读、批判性评审和项目/论文模拟面试。

### 强化学习专项（额外 1 天）

- 上午：学习 `10_第二次技术面试课程.md` 第 4.5 节，手推 Bellman、Q-learning、REINFORCE、advantage、PPO clipping 和 KL。
- 下午：完成 `rl_problem.py`，运行测试并做三项故障注入。
- 晚上：用 90 秒比较 SFT、DPO、PPO、GRPO，并口述 reward hacking 的发现与回滚方案。

### 3 天压缩版本

- Day 1：Norm/SwiGLU + 基础 MHA，完成 `interview_problem.py`。
- Day 2：RoPE/KV cache/GQA + smoothed CE；填写三条工程经历的真实数据。
- Day 3：完成高级题；精读 Retell 小册并做业务追问模拟。

## 如何练习

1. 先读 `03_要求覆盖与优先级.md`，再阅读讲义，不看参考答案。
2. 第一轮完成 `interview_problem.py`，建立基础 attention 熟练度。
3. 第二轮完成 `advanced_interview_problem.py`：主问题限时 30 分钟，快题各 5～15 分钟。
4. 先写 shape，再写最小正确代码，最后写测试。
5. 完成后对照参考实现并运行：

```bash
python test_solution.py
python test_advanced_solution.py
```

6. 用自己的话回答 `02_模拟面试.md` 中的 trade-off 追问。
7. 为每个项目 bullet 完成“本人职责、baseline、改动、指标、正确性、最大坑”，禁止用示例数字代替事实。
8. 最后用 Voice AI 追问检查：audio token rate、300ms 延迟预算、barge-in、长上下文和电话可靠性。
9. 完成 `tensor_operations_problem.py`，再运行 `test_tensor_operations_solution.py` 检查 Tensor 操作。
10. 使用 `09_项目论文模拟追问.md` 对每个真实项目和至少一篇论文进行连续追问；基础题必须连接项目证据和适用边界。
11. 完成 `bpe_problem.py`，运行 `test_bpe_solution.py`，并解释教学实现与 byte-level 生产 tokenizer 的差异。

## 每日小测试节奏

每天学习一个主题后，立即完成对应的 `06_章节小测试.md`：

1. 先限时作答，不查看答案。
2. 口头题必须录音或真正说出来，shape 题必须落笔。
3. 再完成 `micro_quiz_problem.py` 中对应函数。
4. 将 `test_micro_quiz_solution.py` 的 import 临时改为 `micro_quiz_problem`，运行测试。
5. 最后查看 `07_章节小测试答案.md`，记录错因。

评分：每组 10 分，8 分通过；6～7 分次日重做；低于 6 分回看讲义。不要在同一天重复到“记住答案”，至少间隔 24 小时复测。

推荐映射：

| 学习日 | 小测试 |
|---|---|
| Day 1 张量/autograd | 第 1、2 组 |
| Day 2 Norm/SwiGLU | 第 3 组 |
| Day 3 MHA/mask | 第 4、10 组 |
| Day 4 RoPE/cache | 第 5、6 组 |
| Day 5 Transformer/GQA/工程经历 | 第 7、11 组 |
| Day 6 loss/推理/Voice AI | 第 8、9、12 组 |
| Day 7 综合模拟 | 第 13 组 |

## 面试时的标准工作流

1. **澄清接口**：输入输出 shape、mask 语义、是否需要 dropout/KV cache。
2. **写出形状**：在注释中记录每一步 shape。
3. **先做正确版本**：不要一开始追求 fused kernel 或极致性能。
4. **构造最小测试**：shape、未来信息隔离、全零输入、梯度。
5. **再讨论优化**：SDPA/FlashAttention、KV cache、混合精度。

判断实现是否可靠的优先级：正确性 > 可读性 > 测试 > 性能优化。
