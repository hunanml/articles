前向将Tensor组成计算图，然后反向传播将上一层的梯度乘以本节点的局部梯度作为上游节点的梯度。

分支路径的梯度为什么相加？
由多元函数的链式法则得到∂L/∂x = ∂L/∂u * ∂u/∂x + ∂L/∂v * ∂v/∂x所以如果一个变量通过多条路径影响L则梯度要从分支相加

线性层Y=XW^T+b的输入梯度、权重梯度和bias梯度是什么？
假设∂L/∂Y=G，其形状与Y的形状一样[B,O]. ∂L/∂W的形状与W形状一样[O, D]，另外从数学上∂L/∂W=∂L/∂Y * ∂Y/∂W = f(G,X), X的形状是[B, D],所以∂L/∂W=∂L/∂Y * ∂Y/∂W = G^TX
∂L/∂X的形状与X一样[B, D],数学上∂L/∂X=∂L/∂Y * ∂Y/∂X = g(G, W),G的形状[B, O], W的形状[O, D],所以∂L/∂X=∂L/∂Y * ∂Y/∂X = GW
∂L/∂b = ∂L/∂Y * ∂Y/∂b。 看某一个bj，Yij = Sigma_k(xik * wkj) + bj, Yj = Sigma_i(Sigma_k(xik * wkj)+bj),因为∂Yj/∂bj=1.  ∂L/∂b = G.sum(dim=0)

根据上面∂L/∂W=G^TX, ∂L/∂X=GW,这两个的计算量都是OBD所以是2*OBD，因为backward是forward的计算量的两倍。不过这是线性层推导出来的，attention怎么推导

计算这层参数的梯度的时候需要上游回传的梯度，这个上游回传的梯度在上游就是输入梯度

叶子张量就是用户创建的参数。
.grad默认累加是因为可以做梯度累加。每次循环之前要zero_grad

requires_grad是说明tensor需要梯度，detach()是指定某个变量不反向，no_grad()关闭梯度计算和激活值的存储节省开销，inference_mode()是比较激进的只用于纯推理

model.eval()只改变dropout和batchnorm等行为

in-place改变激活值会影响梯度反传

梯度积累的时候每个micro batch的loss/K，K是micro batch的数量（这是在每个micro batch一样大的情况下）。在LLM中正常应该按照有效tokens数对梯度加合然后再除以有效tokens数量。
正常micro batch的loss是sigma(loss)/micro_batch_size, 总的loss应该是sigma(sigma（loss_micro_batch）/micro_batch_size*micro_batch_size)/global_batch_size=sigma(loss_global_batch) / global_batch_size, 其中micro_batch_size/global_batch_size=1/K


SGD是一个mini batch中计算梯度 theta(t+1) = theta(t) - lr * g(t)
Momentum给梯度一个动量m(t) = beta * m(t-1) + (1 - beta) * g(t), m(t)不修正。 theta(t+1) = theta(t) - lr * m(t)
Adam计算一阶和二阶动量m(t) = beta1 * m(t-1) + (1 - beta1) * g(t) v(t) = beta2 * v(t-1) + (1 - beta2) * g(t)^2。 m(t)和v(t)要修正避免偏向于0。m'(t) = m(t)/(1-beta1^t), v'(t) = v(t)/(1-beta2^t)。theta(t+1) = theta(t) - lr * m'(t)/（sqrt(v'(t)）+epsilon)
AdamW在Adam的基础上增加了一个独立的weight decay, theta(t+1) = theta(t)* (1 - lr*weight_decay) - lr * m'(t)/(sqrt(v't(t))+epsilon)


warmup的作用在从小学习率开始增大，防止在训练初期梯度过大，动量估计不准的时候导致训练发散。
cosine decay通过衰减学习率让优化可以找到更优点不至于反复震荡无法找到更优点
gradient clipping防止梯度爆炸，通常作用在backward()之后optimizer.step()之前

batch size增大，学习率lr也要调大，因为batch size变大相同的总训练样本steps会减小，另外batch size平均梯度的噪声和方差变小可以使用更大的学习率lr。一般的线性缩放指的是LR_new/B_new = LR_old/B_old

AdamW optimizer state要存梯度的一阶与二阶动量所以是参数数量的2倍。

Xavier初始化依赖激活接近线性且关于0对称，适合tanh或者sigmoid等激活，Kaiming初始化依赖relu等会将一半的输出置0的激活假设。

fan_in和fan_out保护什么？fan_in保护输出的var，fan_out保护梯度的var
直观原因是：

$$
\operatorname{Var}(Y)\approx fan_{in}\operatorname{Var}(W)\operatorname{Var}(X)
$$

$$
\operatorname{Var}\left(\frac{\partial L}{\partial X}\right)
\approx fan_{out}\operatorname{Var}(W)
\operatorname{Var}\left(\frac{\partial L}{\partial Y}\right)
$$

Xavier 使用 $fan_{in}$ 和 $fan_{out}$ 的折中，以同时兼顾前向激活与反向梯度的方差。

BF16 相比 FP16 有什么训练优势？FP16 为什么常需 loss scaling？BF16 指数位比 FP16 多，动态范围接近 FP32，更不容易发生上溢和下溢，但尾数位较少、精度低于 FP16。FP16 的小梯度容易下溢为 0，因此将 loss 乘以缩放因子，反向传播后再将梯度除以该因子。


2.3 归一化、激活与残差
LayerNorm沿着dim=-1的维度统计，RMSNorm也是沿着dim=-1， BatchNorm沿着dim=[B,T]的维度统计；BatchNorm训练的时候更新统计值，比如用移动平均更新。推理的时候固定。

RMSNorm 为什么不减均值？为什么不能只回答“更快”？现在模型中有线性层和残差层而且研究发现尺度不变对于训练稳定性更加重要。

为什么归一化 reduction 常用 FP32 accumulation？因为reduction设计sum或者mean，sum可能会得到很大的数值为了防止溢出要使用FP32，另外sum，方差，均方根需要多次累加容易积累舍入误差

Pre-Norm 与 Post-Norm 的公式和梯度路径有何区别？将 Attention 或 MLP 统一记为子层 $F$，归一化记为 $N$。

Pre-Norm 是先归一化，再进入子层，最后与残差相加：

$$
y=x+F(N(x))
$$

一个 Transformer Block 中两条子层可写为：

$$
h=x+\operatorname{Attention}(N_1(x))
$$

$$
y=h+\operatorname{MLP}(N_2(h))
$$

其梯度为：

$$
\frac{\partial y}{\partial x}
=I+J_FJ_N
$$

其中恒等项 $I$ 来自残差分支。梯度可以沿残差主路径直接传播，不必经过 Norm 和子层，因此深层网络通常更容易训练。多层 Pre-Norm 可写成：

$$
x_L=x_0+\sum_{l=0}^{L-1}F_l(N_l(x_l))
$$

Post-Norm 是先进入子层并与残差相加，再归一化：

$$
y=N(x+F(x))
$$

一个 Transformer Block 中两条子层可写为：

$$
h=N_1(x+\operatorname{Attention}(x))
$$

$$
y=N_2(h+\operatorname{MLP}(h))
$$

其梯度为：

$$
\frac{\partial y}{\partial x}
=J_N(I+J_F)
$$

虽然残差产生了 $I$，但整个梯度仍必须经过 Norm 的 Jacobian。堆叠多层后会反复相乘：

$$
\frac{\partial L}{\partial x_0}
=\frac{\partial L}{\partial x_L}
\prod_{l=0}^{L-1}\left[J_{N_l}(I+J_{F_l})\right]
$$

因此 Post-Norm 深层训练更容易出现梯度不稳定，通常更依赖初始化、warmup 和残差缩放。

核心记忆：

```text
Pre-Norm:  x -> Norm -> F -> +x
Post-Norm: x -> F -> +x -> Norm
```

Pre-Norm 的残差主路径接近恒等映射，优化更稳定；Post-Norm 每个子层输出都被归一化，但反向梯度必须逐层经过 Norm。Pre-Norm 并不保证最终效果一定更好，只是通常更容易训练深层 Transformer。

ReLU、GELU、SiLU 和 SwiGLU 有何差异？
ReLU小于0为0，大于0时线性激活；
GELU(x) = xPhi(x),Phi(x)是标准正态分布的累积分布函数，可以理解为超过正3倍标准差这个值接近1，在负轴上不为0，仍然有小的负梯度。
SiLu/Swish=x * sigmoid(x), sigmoid(x)的作用与GELU的Phi(x)的作用很接近。
SwiGLU是将线性层与激活整合了：down_proj(silu(gate_proj(x)) * up_proj(x))

SwiGLU 的 gate、up、down 投影 shape 是什么？
gate [B, T, H] -> [B, T, intermediate_size], up [B, T, H] -> [B, T, intermediate_size], down [B, T, intermediate_size] -> [B, T, H]

SwiGLu的参数量为3*H*intermediate_size，正常的FFN的参数量2*H*intermediate_size_ffn两边相等需要intermediate_size = 2/3*intermediate_size_ffn

Dropout常放在哪些位置？dropout放在三个地方：attention score加droput随机消除一些query key的关系；还有就是attention输出经过out_proj映射之后h = x + Dropout(W_o* Attention(N(x))); 还有加载FFN的down_proj之后 y = h + Dropout(FFN(N(h))), 训练时按照1/(1-p)放到输出，推理时不启用。

3. LLM 架构问题
3.1 Tokenization 与输入
BPE、WordPiece 和 Unigram 的基本思想是什么？

Vocabulary 增大会如何影响序列长度、embedding/LM head 参数量和多语言能力？Vocabulary增大会增加更长的组合的token出来会让序列长度变短、embedding/LM head的参数量增加，对多语言能力我觉得可能存在可以从多语言预料中构建出更多tokens，表现应该更好；值得一提的是大词表中会出现很多低频率的词会导致训练不充分。

BOS、EOS、PAD、UNK 分别有什么作用？BOS用于表示文档的开始，EOS用于表示文档什么时候结束，学习这个token会让模型学会怎么停止；PAD是当文本序列不够长的时候填充用的不需要loss也不参与attention、UNK是当出现词表中不存在的词是用的一个替代token，但是bbpe不会出现这种情况是因为bbpe把每个字节的取值都加到词表中了。

padding和packing是两个东西。packing是把多个序列组装到一起

packing的文本序列来自两个独立的文本，不隔离样本attention会让后面的文本attention到前面无关的文本。

为什么 attention score 除以 sqrt(D_h)? 这个应该是影响softmax的极化程度避免计划集中到少量值上，进一步原因是S = q_T k = Sigma_Dh(qi * ki), Var(S) =  Var(Sigma_Dh(qi * ki)) = Var(sigma_Dh(xi)),由于qi和ki独立，所以xi之间也相互独立，所以Var(sigma_Dh(xi)) = sigma_Dh(Var(xi)), Var(xi) = E[qi^2 * ki^2] - E[qi*ki]^2. 由于qi与ki相相互独立E[qi * ki] = E[qi] * E[ki] = 0, Var(xi) = E[qi^2 * ki^2] = E[qi^2]*E[ki^2]而且有qi，ki的均值为0，方差为1可以得到E[qi^2] = E[ki^2] = 1. 所以Var(xi)=1， 所以Var(S) = Dh * 1，为了让Var(S') = 1, 所以S'=S/sqrt(Dh)

RoPE 作用于哪些张量？为什么在每个 head 内旋转？作用与Q，K张量。
Q，K旋转就影响来距离之间的score，V旋转物理意义不对吧。

FlashAttention 主要通过分块计算（tiling）、online softmax 和算子融合来降低显存占用与 HBM IO。普通 Attention 会物化完整的 $S=QK^T$ 和 softmax 概率矩阵，它们的 shape 都是 $[T,T]$；FlashAttention 将 $Q、K、V$ 分块搬到片上 SRAM，在块内依次完成 $QK^T$、mask、softmax 和与 $V$ 的乘法。online softmax 通过维护每一行当前的最大值、归一化因子和输出累积量，在遍历不同 $K、V$ 块时得到与普通 softmax 等价的精确结果，因此不需要把完整的 $[T,T]$ 中间矩阵写入 HBM。

FlashAttention 没有改变精确 Attention 的渐近计算复杂度，仍为 $O(T^2D_h)$，不是稀疏或近似 Attention；但 attention 中间结果的显存占用从 $O(T^2)$ 降低到约 $O(T)$，并显著减少慢速 HBM 与片上 SRAM 之间的数据搬运。反向传播还会重计算部分中间结果，所以实际 FLOPs 甚至可能增加，但由于 Attention 常受内存带宽限制，减少 IO 后整体运行速度反而更快。FlashAttention-2/3 还进一步优化了并行任务划分、GPU 利用率和非矩阵乘法操作。

CNN、RNN/LSTM 和 Transformer 的归纳偏置、并行性和长依赖能力有何区别？

- CNN 的归纳偏置是局部性和平移等变性，通过共享卷积核提取局部模式。单层感受野有限，需要增加层数、扩大卷积核或使用 dilation 才能建模长距离关系。卷积在位置之间可以并行，计算和内存通常较规则，对图像、局部时序模式和端侧小模型很有效。
- RNN 按时间顺序递归更新隐藏状态，天然假设序列顺序和历史状态重要。参数共享且适合流式处理，但训练时后一个位置依赖前一个位置，难以沿时间维并行；普通 RNN 还容易梯度消失或爆炸。LSTM/GRU 通过门控改善长依赖，但信息仍需逐步穿过长链路。
- Transformer 的归纳偏置相对较弱，self-attention 允许任意两个位置直接交互，长距离信息路径长度为 $O(1)$，训练时所有 token 可并行，因此更适合大规模预训练。但标准 attention 的时间和中间矩阵复杂度随序列长度近似为 $O(T^2)$，通常需要更多数据才能学到 CNN/RNN 已经内置的局部性和顺序结构。

什么情况下不应选择 Transformer？

当任务的数据量很小，而局部性、平移等变性或已知时序结构很强时，CNN、RNN 或传统模型可能以更少数据获得更好的泛化。超长序列使二次 attention 成本不可接受、端侧设备的显存和功耗严格受限、业务要求极低单样本延迟，或者任务可以被规则、树模型、线性模型等可靠解决时，也不应因为 Transformer 流行就强行使用。流式场景中若状态可以用固定大小递归更新，RNN、SSM 或专用流式架构可能比不断增长的 KV cache 更合适。最终应根据质量、延迟、吞吐、显存、成本和维护复杂度共同选择，而不是只比较离线精度。

为什么更大模型不一定是特定业务的最佳方案？

更大模型通常提升通用能力，但边际收益会递减，同时增加训练和推理成本、首 token 延迟、显存、能耗与部署复杂度。特定业务的输入分布和输出空间可能很窄，小模型经过高质量领域数据微调、蒸馏或 RAG 后就能达到目标；大模型还可能带来更高的幻觉风险、更难稳定控制的输出格式和更大的合规风险。业务应比较端到端效用，例如任务成功率、P95 延迟、每次请求成本、可用性和安全性，在满足质量门槛的模型中选择总成本最低者，而不是默认选择参数最多者。

如何在 prompt、RAG、微调和重新预训练之间选择？

应按成本和改动范围从小到大逐级选择，并先判断问题缺的是指令、知识、行为还是基础能力：

- Prompt：模型已有能力和知识，只是任务描述、输出格式或示例不足时优先使用。成本最低、迭代最快，但上下文占用较多，稳定性上限有限。
- RAG：缺少的是私有、长尾或经常更新的事实知识，而且答案需要引用来源时使用。知识可实时更新，不必把事实写入参数；效果取决于切分、召回、排序和生成链路。
- 微调：需要稳定改变输出风格、格式、工具调用方式或领域行为，且有足够高质量示例时使用。SFT/LoRA 更适合学习“如何回答”，不应把频繁变化的事实主要依赖微调记忆。
- 继续预训练或重新预训练：模型缺少大量领域语言、表示能力，现有 tokenizer 或基础能力不适合目标数据，且拥有大规模无标注语料和充足算力时考虑。通常先做领域继续预训练；只有数据规模、算力、合规或架构/tokenizer 需求足以支撑时，才从头重新预训练。

实际系统经常组合使用，例如领域继续预训练获得基础能力，SFT 约束行为，RAG 提供最新知识，prompt 定义当前任务。

如何证明架构收益不是参数量、训练 token 或 kernel 差异带来的？

需要做受控实验和消融，而不能只比较两个最终 checkpoint。首先设置参数量匹配实验，使模型可训练参数量接近；再设置计算量匹配实验，使训练 FLOPs、token 数、batch size、优化器、学习率调度、数据顺序和训练步数一致。使用相同 tokenizer、数据预处理、精度、硬件和软件栈，并尽量为双方使用同等级优化的 kernel，分别报告理论 FLOPs、实际吞吐、显存和 wall-clock 时间。

然后只替换目标架构组件，其余部分保持不变，并增加参数量、数据量和计算预算的 scaling curve，而不是只比较单个规模。至少使用多个随机种子，报告均值、方差或置信区间，并在相同验证集和下游任务上评估。还应做组件消融，例如去掉新增模块、替换回基线模块，确认收益随目标设计出现和消失。只有在参数、数据、计算预算和工程实现都受到控制后仍有稳定提升，才能把收益主要归因于架构本身。

4. 训练、损失与推理问题
4.1 训练目标
训练 loss 下降但生成质量变差，有哪些原因？

首先要区分下降的是训练 loss 还是验证 loss，并确认生成质量的评价方式。训练 loss 是 teacher forcing 下真实 next token 的平均交叉熵，而生成是模型以自身输出作为后续输入的自回归过程；更低的 token-level loss 不一定意味着事实性、指令遵循、长程一致性和用户偏好更好。常见原因包括：

- 过拟合：训练 loss 继续下降，但验证 loss 和下游生成指标变差。模型可能记忆训练样本或模板，泛化能力下降。应查看 train/validation 曲线，使用独立业务集做 checkpoint 选择，并考虑 early stopping、正则化或增加数据多样性。
- 训练目标与业务指标错位：交叉熵对所有目标 token 求平均，可能主要通过学好标点、高频词和固定格式而下降，却没有提升推理、事实正确率或任务成功率。SFT 还只学习单个参考答案，不代表它是所有合理回答中的最优答案。需要同时评估任务成功率、事实性、格式正确率、安全性和人工偏好。
- 数据质量或分布问题：重复、噪声、错误答案、低质量合成数据或训练数据与线上分布不一致，都可能让模型更好地拟合错误模式。数据配比失衡还可能造成能力偏移，例如领域微调提升领域 loss，却损害通用能力。
- 灾难性遗忘或过度微调：学习率过大、训练轮数过多、领域数据过窄，会使模型偏离预训练或 SFT 模型，出现语言能力、通用知识或指令遵循退化。可减小学习率和训练步数，混入通用 replay 数据，使用参数高效微调，或加入相对参考模型的 KL 约束。
- Teacher forcing 与自由生成存在分布差异：训练时每一步都看到正确前缀，生成时一旦早期选错 token，后续就在未见过的错误前缀上继续预测，误差会累积。只看 teacher-forced loss 无法完全衡量长序列自由生成质量。
- 解码配置不合适：temperature、top-p、top-k、重复惩罚、长度惩罚、停止条件或最大生成长度变化，都可能让同一个 checkpoint 的生成质量明显变化。比较 checkpoint 时必须固定 prompt 模板、随机种子和解码参数，并同时检查 greedy 与 sampling 结果。
- 训练与推理链路不一致：tokenizer、chat template、BOS/EOS、position id、attention mask、RoPE scaling、量化方式或 KV cache 实现不一致，会导致 loss 正常而实际生成异常。应对相同输入比较训练路径和推理路径的 logits，并检查 prefill 与逐 token decode 是否一致。
- Loss/mask 计算错误：把 prompt、padding、跨样本 packing token 或本应忽略的位置计入 loss，可能产生看似下降但没有业务意义的优化方向。需要检查 label shift、`ignore_index`、有效 token 数归一化和样本边界 mask。
- 概率校准和多样性退化：模型可能对少数模式越来越自信，使 NLL 下降，但生成变得模板化、重复或缺乏多样性。应监控 entropy、重复率、distinct-n、输出长度和概率校准，而不只看平均 loss。

排查顺序可以是：先固定评测集、prompt 和解码配置，比较 train loss、validation loss 与业务指标；再抽样检查数据和 loss mask；随后做旧模型与新模型的逐 token logits、prefill/decode parity 对比；最后通过学习率、训练步数、数据配比和 checkpoint 消融定位是优化问题、数据问题还是推理链路问题。

4.2 训练流程与资源
zero_grad放在每个global batch梯度累加开始之前，也就是每个global batch执行完optimizer.step()之后。

DPO的目标函数是什么？

4.5 从强化学习基础到 LLM RL

### 1. 基本概念

强化学习中，agent 在状态 $s_t$ 根据策略 $\pi(a_t\mid s_t)$ 选择动作 $a_t$，环境返回奖励 $r_t$ 和下一状态 $s_{t+1}$。

- reward $r_t$：某一步得到的即时反馈。
- return $G_t$：从时刻 $t$ 开始的累计折扣奖励。
- policy $\pi(a\mid s)$：在状态 $s$ 下选择动作 $a$ 的概率。
- trajectory：一条完整的状态、动作和奖励序列。

本文统一采用执行 $a_t$ 后得到 $r_t$ 的下标约定：

$$
G_t=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots
=\sum_{k=0}^{\infty}\gamma^k r_{t+k}
$$

因此：

$$
G_t=r_t+\gamma G_{t+1}
$$

$\gamma\in[0,1]$ 是折扣因子，越小越重视近期奖励。

### 2. 状态价值、动作价值和 Advantage

状态价值是从状态 $s$ 出发，之后始终按照策略 $\pi$ 行动时 return 的期望：

$$
V^\pi(s)=\mathbb E_\pi[G_t\mid S_t=s]
$$

动作价值额外指定当前先执行动作 $a$：

$$
Q^\pi(s,a)=\mathbb E_\pi[G_t\mid S_t=s,A_t=a]
$$

二者关系为：

$$
V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)
$$

Advantage 表示某动作比该状态下策略的平均动作好多少：

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
$$

$A>0$ 时应提高动作概率，$A<0$ 时应降低动作概率。

真实采样回报 $G_t$ 是随机变量，价值函数是其条件期望：

$$
G_t=V^\pi(s_t)+\epsilon_t,
\qquad
\mathbb E[\epsilon_t\mid s_t]=0
$$

因此单次 $G_t$ 通常不等于 $V^\pi(s)$，但多次采样的平均值会逼近它。

增量更新写成：

$$
V(s)\leftarrow V(s)+\alpha[G-V(s)]
$$

等价于：

$$
V_{new}(s)=(1-\alpha)V_{old}(s)+\alpha G
$$

固定 $\alpha$ 是指数移动平均；取 $\alpha=1/N(s)$ 时，严格等价于所有历史 return 的算术平均。

### 3. Bellman 方程

由 $G_t=r_t+\gamma G_{t+1}$ 可得 Bellman expectation equation：

$$
V^\pi(s)
=\mathbb E_\pi[r_t+\gamma V^\pi(s_{t+1})\mid s_t=s]
$$

最优状态价值和动作价值定义为：

$$
V^*(s)=\max_\pi V^\pi(s),
\qquad
Q^*(s,a)=\max_\pi Q^\pi(s,a)
$$

由于最优策略在下一状态仍应采取最优动作：

$$
V^*(s)=\max_a\sum_{s'}P(s'\mid s,a)
\left[R(s,a,s')+\gamma V^*(s')\right]
$$

$$
Q^*(s,a)=\sum_{s'}P(s'\mid s,a)
\left[R(s,a,s')+\gamma\max_{a'}Q^*(s',a')\right]
$$

Bellman 最优算子 $T$ 是一个“输入价值函数，输出更新后价值函数”的函数：

$$
(TV)(s)=\max_a\sum_{s'}P(s'\mid s,a)
[R(s,a,s')+\gamma V(s')]
$$

其中 $TV$ 是更新后的整张价值表，$(TV)(s)$ 是更新后状态 $s$ 的价值。最优价值是不动点：

$$
TV^*=V^*
$$

当 $\gamma<1$ 时，$T$ 是压缩映射：

$$
\lVert TV-TU\rVert_\infty
\leq\gamma\lVert V-U\rVert_\infty
$$

所以更新误差会不断缩小，并收敛到唯一不动点 $V^*$。

### 4. 已知环境模型：Value Iteration 与 Policy Iteration

如果转移概率 $P(s'\mid s,a)$ 和奖励函数 $R(s,a,s')$ 已知，可以精确计算 Bellman 方程中的期望，这类方法称为动态规划。

#### 4.1 Value Iteration

初始化 $V_0(s)=0$，反复进行 Bellman 最优更新：

$$
V_{k+1}(s)=\max_a\sum_{s'}P(s'\mid s,a)
[R(s,a,s')+\gamma V_k(s')]
$$

$V_k(s)$ 可以理解为从状态 $s$ 出发，未来规划 $k$ 步时的最优期望回报。每次更新将最优规划范围增加一步；当 $k\to\infty$ 时得到 $V^*$。

得到 $V^*$ 后：

$$
Q^*(s,a)=\sum_{s'}P(s'\mid s,a)
[R(s,a,s')+\gamma V^*(s')]
$$

$$
\pi^*(s)=\arg\max_aQ^*(s,a)
$$

也可以直接迭代 $Q$：

$$
Q_{k+1}(s,a)=\sum_{s'}P(s'\mid s,a)
[R(s,a,s')+\gamma\max_{a'}Q_k(s',a')]
$$

#### 4.2 Policy Iteration

Policy Iteration 交替执行策略评价和策略改进。

**Policy Evaluation**：固定当前策略 $\pi$，计算始终按照它行动时的价值：

$$
V^\pi(s)=\sum_{s'}P(s'\mid s,\pi(s))
[R(s,\pi(s),s')+\gamma V^\pi(s')]
$$

若有 $n$ 个状态，将价值写成向量、策略下的转移写成矩阵：

$$
P^\pi_{ij}=P(s_j\mid s_i,\pi(s_i))
$$

并定义策略下的期望即时奖励：

$$
R^\pi(s_i)=\sum_{s'}P(s'\mid s_i,\pi(s_i))R(s_i,\pi(s_i),s')
$$

所有状态的 Bellman 方程可合并为：

$$
V^\pi=R^\pi+\gamma P^\pi V^\pi
$$

因此：

$$
V^\pi=(I-\gamma P^\pi)^{-1}R^\pi
$$

也可以通过 $V_{k+1}=R^\pi+\gamma P^\pi V_k$ 迭代求解，实际大规模问题通常不显式求逆。

**Policy Improvement**：在每个状态尝试所有动作，当前先执行新动作，之后仍遵循旧策略：

$$
Q^\pi(s,a)=\sum_{s'}P(s'\mid s,a)
[R(s,a,s')+\gamma V^\pi(s')]
$$

然后更新策略：

$$
\pi_{new}(s)=\arg\max_aQ^\pi(s,a)
$$

Policy Improvement Theorem 保证：

$$
V^{\pi_{new}}(s)\geq V^\pi(s)
$$

若策略无法继续改变，则它满足 Bellman optimality equation，因此已经是最优策略。

### 5. 未知环境模型：Monte Carlo 与 Temporal Difference

真实问题通常不知道 $P$ 和 $R$ 的完整模型，只能通过交互获得样本：

$$
(s_t,a_t,r_t,s_{t+1})
$$

因此无法对全部 $s'$ 精确求期望，需要用样本估计价值。

#### 5.1 Monte Carlo

等待完整 episode 结束，再从后向前计算真实 sampled return：

$$
G_t=r_t+\gamma G_{t+1}
$$

用它更新：

$$
V(s_t)\leftarrow V(s_t)+\alpha[G_t-V(s_t)]
$$

MC 不 bootstrap，偏差较小，但必须等待 episode 结束，且完整 return 的方差较大。

#### 5.2 Temporal Difference

TD 观察一步后就构造 target：

$$
y_t^{TD}=r_t+\gamma(1-d_t)V(s_{t+1})
$$

其中 $d_t=1$ 表示真正终止，此时未来价值为 0。TD error 为：

$$
\delta_t=y_t^{TD}-V(s_t)
=r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t)
$$

更新为：

$$
V(s_t)\leftarrow V(s_t)+\alpha\delta_t
$$

TD 使用当前的 $V(s_{t+1})$ 估计未知的后续回报，这叫 bootstrap。它可以在线更新、方差通常较低，但会引入价值估计偏差。

注意：真正完成任务的 terminal 不 bootstrap；仅因时间上限截断的 trajectory 通常仍应 bootstrap。

### 6. 从 Policy Evaluation 到 Control：SARSA 与 Q-learning

MC/TD 首先解决给定策略的价值估计。为了改进策略，需要学习能比较不同动作的 $Q(s,a)$。

#### 6.1 SARSA

SARSA 使用当前行为策略（如 $\epsilon$-greedy）实际采样出的五元组：

$$
(S_t,A_t,R_t,S_{t+1},A_{t+1})
$$

target 为：

$$
y_t^{SARSA}=r_t+\gamma(1-d_t)Q(s_{t+1},a_{t+1}),
\qquad a_{t+1}\sim\pi
$$

更新：

$$
Q(s_t,a_t)\leftarrow Q(s_t,a_t)
+\alpha[y_t^{SARSA}-Q(s_t,a_t)]
$$

$a_{t+1}$ 是 $\epsilon$-greedy 实际选中的动作，可能是随机探索动作。因此 SARSA 学的是未来继续执行这个含探索策略时的价值。

#### 6.2 Q-learning

Q-learning 仍用 $\epsilon$-greedy 和环境交互，获得真实的 $(s_t,a_t,r_t,s_{t+1})$，但 target 假设下一步选择当前价值最大的动作：

$$
y_t^Q=r_t+\gamma(1-d_t)\max_{a'}Q(s_{t+1},a')
$$

$$
Q(s_t,a_t)\leftarrow Q(s_t,a_t)
+\alpha[y_t^Q-Q(s_t,a_t)]
$$

它是 Bellman optimality equation 的采样版本：动态规划对所有下一状态精确求和，Q-learning 使用实际采到的 $s_{t+1}$ 逐步逼近期望。

#### 6.3 On-policy 与 Off-policy

- 行为策略 $\mu$：实际与环境交互、产生数据的策略。
- 目标策略 $\pi$：正在评价或优化的策略。

若 $\mu=\pi$，称为 on-policy；若可以 $\mu\ne\pi$，称为 off-policy。

- SARSA：$\epsilon$-greedy 采样，也学习该 $\epsilon$-greedy 策略，是 on-policy。
- Q-learning：$\epsilon$-greedy 采样，但通过 `max` 学习 greedy 目标策略，是 off-policy。

区别不是策略是否随机，而是产生数据的策略与学习目标策略是否相同。

### 7. 从价值方法过渡到 LLM Policy Gradient

LLM 中：

- $s_t=(x,y_{<t})$：prompt 与已生成前缀；
- $a_t=y_t$：下一个 token；
- $\pi_\theta(a_t\mid s_t)$：LLM 的 softmax 分布；
- trajectory：完整回复；
- reward：reward model、规则或验证器给出的回复评分。

文本状态近乎无限，动作空间是整个词表，无法维护 tabular $Q(s,a)$。而 LLM 本身已经是参数化策略，因此直接最大化期望回报：

$$
J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[R(\tau)]
$$

轨迹概率为：

$$
P_\theta(\tau)=\prod_t\pi_\theta(a_t\mid s_t)
$$

利用 log-derivative trick：

$$
\nabla_\theta P_\theta(\tau)
=P_\theta(\tau)\nabla_\theta\log P_\theta(\tau)
$$

得到 Policy Gradient：

$$
\nabla_\theta J
=\mathbb E_{\pi_\theta}\left[
\sum_tQ^\pi(s_t,a_t)
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\right]
$$

直观上，高回报动作提高 log-prob，低回报动作降低 log-prob。

### 8. REINFORCE 与 Baseline

无法枚举全部 trajectory，因此 REINFORCE 用当前策略采样完整 trajectory，并用 Monte Carlo return 估计 $Q^\pi$：

$$
L_{REINFORCE}
=-\mathbb E\left[\sum_tG_t\log\pi_\theta(a_t\mid s_t)\right]
$$

REINFORCE 的 $G_t$ 来自 rollout 中实际 reward 的从后向前累加，不是价值网络预测出来的。

为了降低方差，可以减去不依赖当前动作的 baseline：

$$
L=-\mathbb E\left[
\sum_t(G_t-b(s_t))\log\pi_\theta(a_t\mid s_t)
\right]
$$

baseline 不改变期望梯度，因为：

$$
\mathbb E_{a\sim\pi}
[b(s)\nabla_\theta\log\pi_\theta(a\mid s)]=0
$$

常见 baseline 包括平均 return、同一 prompt 多个回答的平均 reward 和状态价值 $V(s_t)$。若 $b(s_t)=V^\pi(s_t)$，则 $G_t-V^\pi(s_t)$ 是 sampled advantage。

### 9. Actor-Critic

Actor 是策略 $\pi_\theta(a_t\mid s_t)$；critic 估计状态价值 $V_\phi(s_t)$。

Actor 使用 advantage 更新：

$$
L_{actor}=-\mathbb E_t
[\log\pi_\theta(a_t\mid s_t)\hat A_t]
$$

Critic 可以拟合完整 Monte Carlo return：

$$
L_V=\mathbb E_t[(V_\phi(s_t)-G_t)^2]
$$

也可以拟合一步 TD target：

$$
y_t^{TD}=r_t+\gamma(1-d_t)V_{old}(s_{t+1})
$$

$$
L_V=\mathbb E_t[(V_\phi(s_t)-y_t^{TD})^2]
$$

TD error $\delta_t=y_t^{TD}-V_{old}(s_t)$ 不是 critic 的目标；$y_t^{TD}$ 才是目标。

在 LLM 中通常只有序列结束时得到任务奖励 $R_{seq}$。若生成 token 下标为 $0,\ldots,T-1$，可定义：

$$
r_t=
\begin{cases}
r_t^{KL},&t<T-1\\
r_t^{KL}+R_{seq},&t=T-1
\end{cases}
$$

其中采样形式的逐 token KL penalty 常写为：

$$
r_t^{KL}=-\beta
[\log\pi(a_t\mid s_t)-\log\pi_{ref}(a_t\mid s_t)]
$$

Critic 不创造 reward，只预测这些 reward 最终累积成的 return。

### 10. GAE

完整 Monte Carlo advantage：

$$
\hat A_t^{MC}=G_t-V(s_t)
$$

偏差较小但方差大。一步 TD advantage：

$$
\hat A_t^{TD(0)}=\delta_t
=r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t)
$$

方差较小但过度依赖 critic。GAE 将多个未来 TD error 加权组合：

$$
\hat A_t^{GAE}
=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}
$$

- $\lambda=0$：退化为一步 TD，低方差、较依赖 critic。
- $\lambda\to1$：接近 MC advantage，低偏差、高方差。

GAE 将终局 reward 更稳定地传播到前面的 token，并为 critic 构造 return target：

$$
\hat G_t=\hat A_t^{GAE}+V_{old}(s_t)
$$

$$
L_V=\mathbb E_t[(V_\phi(s_t)-\hat G_t)^2]
$$

### 11. PPO

PPO 在 Actor-Critic 基础上限制新策略相对 rollout 旧策略的更新幅度。

Rollout 由 $\pi_{old}$ 生成，定义新旧策略对已采样动作的概率比：

$$
\rho_t(\theta)
=\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{old}(a_t\mid s_t)}
=\exp(\log\pi_\theta-\log\pi_{old})
$$

乘概率比的原因是数据来自旧策略，但优化的是新策略。由重要性采样：

$$
\mathbb E_{a\sim\pi_\theta}[f(a)]
=\mathbb E_{a\sim\pi_{old}}
\left[\frac{\pi_\theta(a\mid s)}{\pi_{old}(a\mid s)}f(a)\right]
$$

未裁剪的代理目标为：

$$
J^{PG}(\theta)=\mathbb E_t[\rho_t(\theta)\hat A_t]
$$

PPO clipped objective 为：

$$
J^{clip}(\theta)=\mathbb E_t\left[
\min\left(
\rho_t\hat A_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t
\right)
\right]
$$

Actor 最小化：

$$
L_{PPO-actor}=-J^{clip}
$$

当 $\hat A_t>0$ 时，提高好动作概率，但不鼓励提高过多；当 $\hat A_t<0$ 时，降低差动作概率，但不鼓励降低过多。不能简单写成 `clip(ratio) * advantage`，因为正负 advantage 的裁剪方向不同。

完整 loss 常写为：

$$
L_{total}=L_{PPO-actor}+c_vL_V-c_e\mathcal H(\pi_\theta)
$$

- critic loss $L_V$：学习 value。
- entropy $\mathcal H$：防止探索过早坍缩。
- clipping：限制相对 rollout 旧策略的单轮更新。
- reference KL：限制策略长期偏离 SFT/reference model。
- GAE：在 advantage 的偏差与方差之间折中。

PPO 可将同一批 rollout 切成 minibatch 训练有限个 epoch，但仍近似 on-policy；策略变化后，旧数据不能无限复用。Clipping 也不是严格 KL 约束，因此仍需监控 approximate KL、clip fraction、entropy、reward 和最终任务指标。

### 12. 算法演化主线

```text
已知 P 和 R
	-> Dynamic Programming
	-> Value Iteration / Policy Iteration

未知 P，只有交互样本
	-> Monte Carlo：完整 return
	-> TD：reward + bootstrap value
	-> SARSA / Q-learning：一边估计 Q，一边改进策略

LLM 状态与动作空间巨大，模型本身已是 policy
	-> Policy Gradient：直接最大化期望回报
	-> REINFORCE：用 sampled return 估计策略梯度
	-> Actor-Critic：critic 作为 baseline，降低方差
	-> GAE：折中 MC 与一步 TD
	-> PPO：概率比 + clipped objective，限制单轮策略更新
```
