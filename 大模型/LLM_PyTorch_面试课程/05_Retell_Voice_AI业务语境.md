# Retell / Voice AI 业务语境小册

> 目标：把纯文本 LLM 编码能力映射到实时电话语音系统。重点不是背论文数字，而是能从 tokenization、流式状态、延迟、打断、长上下文、可靠性与评测完整推导系统设计。

## 1. 先判断系统范式

### 1.1 级联 pipeline

```text
电话音频 -> streaming ASR -> text LLM/tools -> streaming TTS -> 电话音频
```

优点：组件可替换、文本可观测、工具调用成熟、易做合规与调试。

代价：每级都有排队/网络/首包延迟；文本中间层可能丢失情绪、重音和非语言声音；turn segmentation 容易造成机械感。

Retell 的公开文档将 STT、LLM、TTS 和新兴 S2S 都视为 building blocks，并强调 orchestration：噪声/回声、endpointing、turn-taking、interruption、backchannel、telephony、fallback、测试和监控。

### 1.2 端到端 Speech-to-Speech

```text
音频 token/feature -> speech-text model -> 音频 token -> codec decoder
```

优点：可保留韵律和非语言信息，天然支持重叠语音/全双工的潜力。

代价：训练数据和计算更大；工具调用、安全审计、文本可解释性与可控性更难；audio token rate 高，cache 和解码压力大。

Moshi 将用户与模型语音建模为并行 stream，支持 full-duplex；论文报告理论 160ms、实际 200ms。LLaMA-Omni 使用 speech encoder、adaptor、LLM 和 streaming speech decoder，并报告最低 226ms 响应延迟。这些是论文系统结果，不是 Retell SLA。

### 1.3 面试中的判断

Retell 是生产 voice agent 平台，不应把问题简化成“选一个端到端模型”。合理回答通常是：根据可控性、工具调用、语言覆盖、延迟、成本和可观测性，在 pipeline、S2S 或混合架构间选择，并设计 fallback。

## 2. Audio tokenization：从波形到 LLM vocab

### 2.1 三种表示不要混淆

1. **ASR acoustic feature/encoder state**：mel/filterbank 或 speech encoder 连续表示，最终预测文本 token。
2. **Semantic token**：偏语音内容/音素语义，弱化声学细节。
3. **Neural codec token**：离散重建音频所需的 acoustic code，保留说话人、韵律和环境。

SoundStream 使用 fully convolutional encoder/decoder + residual vector quantizer，并支持流式低延迟实现。EnCodec 同样是 streaming encoder-decoder 与量化 latent。VALL-E 把 codec 离散码当作条件语言模型 token，使用短音频 prompt 做 zero-shot TTS。

### 2.2 RVQ 如何映射到 vocab

设 codec 每秒产生 $F$ 帧，每帧有 $Q$ 个 codebooks，每个 codebook 大小 $K$：

```text
codes shape: [B, T_frames, Q]
each code: integer in [0, K)
```

映射方案：

- **独立 vocab/head**：每个 codebook 一个 embedding/output head；保留并行 stream，词表小。
- **带 offset 的统一 vocab**：`token_id = codebook_id * K + code`；实现简单，vocab 约为 $QK$。
- **时间交错 flatten**：把同一帧的 $Q$ 个码顺序展开；序列长度约变成 $FQ$，attention/cache 显著增加。
- **分层生成**：先生成 semantic/coarse token，再并行或非自回归生成 fine acoustic token。

SoundStorm 接收 AudioLM semantic tokens，用双向 attention 和 confidence-based parallel decoding 生成 codec tokens；论文报告 30 秒音频在 TPU-v4 上约 0.5 秒。它说明 fine acoustic token 不一定要全部自回归串行生成。

### 2.3 Token rate 是系统设计第一变量

若每秒 $F$ 帧、$Q$ 个串行 codebooks，则自回归 token rate 近似：

$$
R=FQ\quad\text{tokens/s}
$$

30 秒音频 token 数：

$$
T=30FQ
$$

标准 attention 成本随 $T^2$ 增长，KV cache 随 $T$ 线性增长。因此回答长音频问题前，先问 sample rate、hop/frame rate、codebook 数、并行还是 flatten、上下文保留策略。

## 3. 低于 300ms：先定义延迟口径

“300ms”可能指：

- 用户停止说话到系统开始播放音频；
- 用户仍在说话时的增量响应；
- 首个文本 token；
- 首个 TTS audio chunk；
- 网络端到端 P50/P90/P99。

必须先澄清。级联系统粗略预算：

$$
L_{E2E}=L_{endpoint}+L_{ASR}+L_{LLM\,TTFT}+L_{TTS\,first\,chunk}+L_{network/jitter}
$$

这些项可以 pipeline overlap，不能总是假设完全串行。优化优先级：

1. streaming ASR interim result；
2. context-aware endpointing，避免固定静音等待；
3. LLM prompt/cache、continuous batching、较小 fast model；
4. LLM 边生成短 clause，TTS 边合成；
5. 小 audio chunk 与 jitter buffer；
6. region affinity、warm connection、provider fallback。

Retell 文档公开支持查看 estimated latency 和 per-call P50/P90/P99 end-to-end latency，并建议按 ASR/LLM/TTS 组件排查；这意味着面试回答应强调尾延迟和逐组件 observability，而不是只报平均 tokens/s。

## 4. 流式 KV cache 设计

### 4.1 每通电话的状态

```text
session_id
ASR partial/final transcript
conversation state / tool state
text LLM KV cache
(optional) audio model KV cache
currently generated text/audio
cancellation generation id
```

核心不变量：不同 call 隔离；每个 chunk position 单调；cache dtype/device/head layout 一致；断线/结束后释放；打断后不能继续播放已失效 generation 的音频。

### 4.2 Prefill 与 decode

- system prompt、工具 schema、稳定历史可做 prefill/prefix reuse；
- 新 transcript 或 audio chunk 做增量 decode；
- GQA/MQA 降低 KV cache；
- static/paged cache 避免每 token `cat`；
- continuous batching 提高吞吐，但 scheduler 必须兼顾 deadline，不能让长请求拖慢实时 call。

### 4.3 Barge-in / interruption

用户在 agent 说话时打断，不只是停止 TTS：

1. VAD/ASR 检测有效 speech，区分背景音和 backchannel；
2. 立即停止或淡出当前播放；
3. 取消旧 LLM/TTS generation，用 generation id 丢弃晚到 chunk；
4. 记录“用户实际听到哪里”，不能把未播放完的 agent 文本全部加入历史；
5. 将新用户 speech 接入正确会话状态；
6. 重新生成，避免旧异步任务污染 cache/输出。

Retell 公开文档强调 configurable interruption sensitivity、context-aware turn-taking、background noise handling 和 backchannel。这些是 voice AI 区别于普通 chat serving 的核心。

### 4.4 Cache 回滚还是重建？

- 若模型已生成但音频未播放，文本 cache 可能包含用户没听到的内容；
- 简单可靠方案：从最后 committed turn/prefix 重新 prefill；
- 高性能方案：保存 checkpoint/page boundary，回滚未 committed token；
- 必须定义 commit point：生成、送入 TTS、进入 jitter buffer，还是确认播放。

这是非常有区分度的面试讨论点。

## 5. 长 audio context（>30 秒）

### 5.1 不应把全部原始 audio token 永久放进全注意力

可组合：

- 最近窗口保留高分辨率 audio token；
- 旧音频转 transcript、speaker/event summary 或低频 semantic token；
- sliding-window/local attention；
- chunk-level encoder + global memory token；
- 检索过去事实，而非把整通电话放进 prompt；
- tool/CRM state 结构化保存。

### 5.2 Attention pattern 选择

| 方法 | 优点 | 风险 |
|---|---|---|
| Full attention | 信息完整、实现简单 | audio token 下二次成本过高 |
| Sliding window | 稳定内存和延迟 | 丢失远距离依赖 |
| Local + global token | 兼顾局部声学与全局语义 | 训练和 mask 更复杂 |
| Chunk encoder + text LLM | 降低 LLM token rate、可观测 | 可能丢韵律/非语言信息 |
| Summary/RAG memory | 长通话可扩展 | summary 错误会累积 |

电话 agent 常见需求是记住姓名、时间、订单号和承诺，不必保留每个声学细节。把业务事实结构化通常比无限扩 context 更可靠。

## 6. 电话业务还会考什么

### 6.1 Telephony 不是普通 WebSocket demo

需要考虑：

- SIP/RTP、codec negotiation、窄带电话音质；
- jitter、packet loss、one-way audio、回声；
- DTMF、voicemail、IVR、call transfer；
- inbound/outbound、并发与 calls-per-second；
- 录音、隐私、数据保留、合规；
- provider outage 与 TTS/ASR fallback。

Retell 公开支持 SIP/custom telephony、DTMF、transfer、voicemail/IVR、实时监控、post-call analysis、alerting 和 simulation/batch test。

### 6.2 Reliability 与评测

离线：

- ASR：WER/实体召回、噪声/口音/电话 codec 分桶；
- TTS：自然度、speaker similarity、首包和实时因子；
- 对话：任务成功、工具正确率、幻觉、安全；
- turn-taking：false interruption、overlap、endpoint delay。

在线：

- E2E latency P50/P90/P99；
- ASR/LLM/TTS 分段延迟；
- interruption 与 overlapping speech rate；
- call completion/disconnection reason；
- tool failure、fallback rate、成本/分钟；
- 用户任务完成与转人工率。

测试层级：纯文本 playground → 模拟 persona/function mock → web audio → 真实电话 → 小流量 A/B → 生产告警与 post-call QA。

## 7. 将课程编码题改成 Voice AI 题

### 题 1：Streaming attention cache

在现有 GQA+RoPE cache 上增加：

- `session_id` 隔离；
- chunk 长度大于 1；
- max cache length / sliding window；
- generation cancellation；
- full/chunked parity 测试。

### 题 2：Audio codebook embedding

输入 `[B,T,Q]` codec ids，实现每 codebook embedding 后求和或 concat，并解释两者参数量和信息交互差异。

### 题 3：Masked multi-stream CE

同时预测 text stream 与 $Q$ 个 audio codebooks：

- 不同 vocab/head；
- padding/延迟 pattern mask；
- loss 权重；
- `ignore_index`；
- 按有效 token 正确 reduction。

这直接连接课程中的 label-smoothed CE 与多目标 RL。

### 题 4：Barge-in state machine

给定 ASR partial、VAD、LLM token 和 TTS chunk 事件，设计状态机，保证旧 generation 的晚到结果不会播放。

## 8. 高频系统设计问答

### Q1：如何做到低延迟又不抢话？

不能只降低 endpoint threshold。需要 context-aware endpointing、ASR partial、预测性 prefill、可取消 generation；用 false cutoff 与 endpoint latency 的曲线选工作点，并按噪声/语言分桶。

### Q2：为什么不用纯 S2S？

S2S 可改善韵律和双工，但企业电话还需要工具调用、审计、可控流程、多语言 provider、fallback 和合规。可采用混合方案：S2S 负责自然交互，文本/结构化 side channel 负责工具与审计。

### Q3：长通话 cache OOM 怎么办？

先用 GQA/paged cache；然后把旧 audio 降采样成 semantic/text summary，保留最近高分辨率窗口；业务事实进入结构化 memory；按 session 设置硬配额和降级策略。

### Q4：如何处理用户打断？

检测 speech 后取消旧 generation/TTS，按实际播放 commit point 修正历史，再从稳定 cache checkpoint 继续或重建。用 generation id 防止异步晚到 chunk 污染输出。

### Q5：如何定位 99 线延迟？

给每个 call 建 trace：endpoint、ASR partial/final、LLM request/first token、tool、TTS request/first chunk、playback。按 provider、region、模型、prompt 长度、并发、语言分桶，不只看平均值。

## 9. 与个人工程经验的连接句

- **Packing → audio context**：“我做过变长 sequence packing，知道 token 利用率优化必须同时维护边界、position 和 loss 语义；audio 多 stream/chunk 也会采用同样的 offset ledger 和 parity 测试。”
- **大规模 recipe → voice serving**：“训练侧我习惯把 compute、communication、input 和 straggler 分开；voice serving 里对应 ASR、LLM TTFT、TTS 首包、网络和 endpointing 的分段 trace。”
- **多目标 RL → voice quality**：“voice agent 不是单指标优化，任务成功、延迟、打断、自然度、成本和安全会冲突；我会保留分项指标和约束，而不是只优化一个加权总分。”

## 10. 面试前 15 分钟清单

- [ ] 能区分 ASR text token、semantic token、codec token。
- [ ] 能从 $F,Q$ 推导 audio token rate 与 context 长度。
- [ ] 能画 pipeline 和 S2S 两种架构。
- [ ] 能拆 E2E latency，并说明 P99 与 overlap。
- [ ] 能解释 per-call KV cache、GQA、static/paged cache。
- [ ] 能设计 barge-in cancellation 与 commit point。
- [ ] 能给出 >30 秒 audio context 的压缩/窗口方案。
- [ ] 能覆盖 SIP、噪声、DTMF、transfer、fallback、监控和合规。
- [ ] 能提出离线、模拟、真实电话和线上指标。

## 11. 参考资料

- Retell AI Documentation：orchestration、latency、interruptions、telephony、testing、monitoring。
- SoundStream: An End-to-End Neural Audio Codec, 2021。
- High Fidelity Neural Audio Compression（EnCodec）, 2022。
- Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers（VALL-E）, 2023。
- SoundStorm: Efficient Parallel Audio Generation, 2023。
- Moshi: a speech-text foundation model for real-time dialogue, 2024。
- LLaMA-Omni: Seamless Speech Interaction with Large Language Models, 2024/2025。

论文延迟只代表各自实验设置，不应当作 Retell 或你的系统实测。
