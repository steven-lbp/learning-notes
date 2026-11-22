# DeepSeek V4.1 Flash

DeepSeek V4.1 Flash 通过跨层共享全局 KV 降低缓存占用和长输入的 Prefill 成本。预训练从图文混合数据和 64K 稀疏注意力起步。

DeepSeek V4.1 Flash uses cross-layer global KV sharing to reduce cache storage and long-input prefill costs. Pre-training starts with mixed text and image-text data and sparse attention at 64K.

- [1 模型结构](#1-模型结构)
  - [1.1 整体骨架](#11-整体骨架)
  - [1.2 核心注意力：一份全局池如何供多层使用](#12-核心注意力一份全局池如何供多层使用)
  - [1.3 缓存为什么变小](#13-缓存为什么变小)
  - [1.4 KV 共享为什么能加快 Prefill](#14-kv-共享为什么能加快-prefill)
- [2 预训练](#2-预训练)
  - [2.1 视觉编码器先单独训练](#21-视觉编码器先单独训练)
  - [2.2 预训练数据从哪里来](#22-预训练数据从哪里来)
  - [2.3 样本怎么拼成训练序列](#23-样本怎么拼成训练序列)
  - [2.4 训练日程和耗时](#24-训练日程和耗时)
  - [2.5 参数更新与并行训练](#25-参数更新与并行训练)
- [3 后训练](#3-后训练)
  - [3.1 可验证的任务数据](#31-可验证的任务数据)
  - [3.2 RL 训练方案](#32-rl-训练方案)
  - [3.3 异步训练系统](#33-异步训练系统)
    - [3.3.1 Rollout 调度](#331-rollout-调度)
    - [3.3.2 跨 checkpoint 恢复](#332-跨-checkpoint-恢复)
    - [3.3.3 跨版本样本的训练](#333-跨版本样本的训练)
  - [3.4 多教师全词表 OPD](#34-多教师全词表-opd)

## 1 模型结构

V4.1 的主线是**跨层共享全局 KV**。少数 Full 层建立全局缓存，各层用自己的 Q 和局部 SWA 更新 Hidden State。这个结构既减少缓存副本，也让长输入的 Prefill 可以省去后半段的大量计算。

V4.1 shares global KV across layers. A few Full layers build the global caches, while each layer uses its own Q and local SWA to update the hidden state. This reduces cache copies and lets long-input Prefill skip much of the computation in the second half.

### 1.1 整体骨架

模型依次执行 **20 层 Causal Encoder → 20 层 Decoder → LM Head**。两部分都遵守因果约束；Decode 时，当前 Token 穿过全部 40 层。关键连接是：**Decoder 的全局 KV 从最终 Encoder 输出生成，而局部 SWA 仍从各层自己的输入生成。**

![整体架构：20 层 Causal Encoder 与 20 层 Decoder，以及 Full、Reindex、Reuse 的层排列](images/deepseek-v4.1-flash-layers.svg)

先执行左列 Encoder，再执行右列 Decoder；每列自上而下。`→` 表示层执行顺序与 Hidden State 传递，`×N` 表示串行执行 N 个独立 Block。Reuse 沿用最近 Full / Reindex 选出的 Top-512 编号；图中箭头不表示全局 KV 的来源。

全模型的 **4 份全局 KV 来源**分别位于 Encoder 第 3、9、15 层和 Decoder 第 21 层，各组内共享；40 层各自保留局部 SWA。前两层只做 SWA，之后 38 层同时读取局部与全局 KV。每个 Block 还包含 MoE。

The model runs **20 Causal Encoder layers → 20 Decoder layers → LM Head**. Both halves obey causality; each Decode token traverses all 40 layers. **Decoder global KV is projected from the final Encoder output, while local SWA is generated from each layer's own input.**

Run the Encoder column first, then the Decoder column, top to bottom within each. `→` shows execution order and hidden-state flow; `×N` denotes N sequential, independent blocks. Reuse inherits Top-512 indices from the latest Full / Reindex. The arrows do not indicate global-KV ownership.

The **four global KV sources** are Encoder layers 3, 9, 15 and Decoder layer 21, shared within their groups. All 40 layers maintain independent local SWA windows. The first two layers use SWA only; the other 38 read both local and global KV. Every block also contains MoE.

### 1.2 核心注意力：一份全局池如何供多层使用

固定当前 Token，看它穿过 Decoder 的实际第 21–28 层。**左侧是共享的全局 KV 池，右侧是每层独立的 128 条 SWA，中间是逐层更新的 Hidden State。** 例中有 10000 个可见位置，因此 Decoder 全局池有 10000 条记录。

![Full 建池并选择，Reuse 沿用选择，Reindex 在同一池中重选；各层用自己的 Q 和 SWA 更新 Hidden State](images/deepseek-v4.1-flash-cache-reuse-overview.svg)

沿中间主线看：Full 建池并选出 Top-512 编号 I_A；后续 Reuse 同时复用池和 I_A。Reindex 共用这个池，用自己的 Indexer 重选 I_B，随后 Reuse 沿用 I_B。**三种层都用自己的主 Q，对“512 条所选全局 KV + 本层 128 条 SWA KV”共同做 Attention，再经输出投影、残差路径和 MoE 更新 Hidden State。**

这里有三个容易混淆的边界：**Full 也做稀疏 Attention；Top-512 是读取量，未选条目继续保存；Reuse 仍执行本层计算。** 局部与全局可以覆盖相同的 Token 位置，两路表示共同参加一次 Attention 归一化。

长上下文时，Decoder 的首个 Full 层还建立一个较大的候选池，后续 Reindex 只在其中重选 Top-512。候选池最多由 `2048 个块 × 8 个位置 = 16384 个位置` 组成，用来减少重复索引的计算；它与最终读取的 512 条不是同一数量。

Hold the current token fixed through actual Decoder layers 21–28. **The left is one shared global KV pool, the right is each layer's own 128-entry SWA window, and the middle is the evolving hidden state.** This example has 10000 visible positions and 10000 Decoder global entries.

Follow the central path: Full creates the pool and selects Top-512 indices I_A; following Reuse layers share both. Reindex shares the pool but runs its own Indexer to select I_B, which subsequent Reuse layers inherit. **All three modes use their own main Q to attend jointly to 512 selected global entries and 128 layer-local SWA entries, then update the hidden state through output projection, residual processing, and MoE.**

Three distinctions matter: **Full still uses sparse Attention; Top-512 counts entries read while unselected entries remain cached; Reuse still performs layer computation.** Local and global entries may cover overlapping token positions and participate in one Attention normalization.

For long contexts, the first Decoder Full layer also builds a larger candidate pool, restricting later Reindex searches. Up to `2048 blocks × 8 positions = 16384 positions` can enter this pool, reducing repeated indexing work; the final read remains Top-512.

### 1.3 缓存为什么变小

#### 1.3.1 少存全局条目，也少存跨层副本

沿用 **10000 个 Token 位置**的例子。Encoder 的每个全局来源把相邻两个位置的投影聚成一条，Decoder 的来源按 1:1 保存。**压缩改变 KV 记录数，原始 Token 位置数仍为 10000。**

| 缓存 / Cache | 保存数量 / Stored entries | 共享范围 / Sharing scope |
| --- | --- | --- |
| Encoder 全局 KV / Global KV | `3 个来源 × 每份 5000 条` / 3 sources × 5000 | 每份供本组 Full 与后续 5 个 Reuse 层使用 / Each serves its Full layer and next 5 Reuse layers |
| Decoder 全局 KV / Global KV | `1 个来源 × 10000 条` / 1 source × 10000 | 第 21–40 层共用 / Shared by layers 21–40 |
| 局部 SWA / Local SWA | `40 层 × 每层 128 条` / 40 layers × 128 | 各层独立维护 / Independent per layer |

每条全局记录包含 **512 维主 KV + 128 维 indexer K**。主 KV 的同一份 512 维数据直接充当 K 和 V，64 个主 Query heads 共同读取；既不为每个 head 复制，也不另存一份 V。512 维已包含 64 维 RoPE 分量。

Keep the same **10000 token positions**. Each Encoder global source pools adjacent pairs into one entry; the Decoder source stores one per position. **Compression changes KV-entry counts while preserving the original 10000 token positions.**

Each global record contains **512-dimensional main KV and a 128-dimensional indexer key**. The same main vector serves as K and V for all 64 query heads, without per-head copies or a separate V copy. Its 512 dimensions already include 64 RoPE dimensions.

#### 1.3.2 FP4 再减少每条记录的字节数

全局主 KV 和 indexer K 都量化为 FP4；量化 scale 也占空间。局部 SWA 使用 FP8。

| 全局记录的数据 / Global record data | 数值 / Values | Scale | 合计 / Total |
| --- | --- | --- | --- |
| 主 KV / Main KV | `512 × 0.5 = 256 B` | `512 / 16 × 1 = 32 B` | 288 B |
| indexer K | `128 × 0.5 = 64 B` | `128 / 32 × 1 = 4 B` | 68 B |
| 每条记录 / Per record | 320 B | 36 B | **356 B** |

按原始 Token、跨全模型摊销，全局缓存约为 **890 Bytes/Token**：

```math
B_{\mathrm{global}}(T)=\left(3\left\lfloor T/2\right\rfloor+T\right)\times356
\approx T\times(3/2+1)\times356=890T\ \mathrm{Bytes}
```

T=10000 时，全局缓存为 `25000 × 356 = 8,900,000 B`。这个口径只包含全局主 KV 与 indexer K；局部 SWA、索引管理、未满压缩组的临时状态、模型权重和运行激活另计。

**权重与缓存的区别：** 投影矩阵、Norm 的 γ、Indexer 等模块参数是训练得到的模型权重；主 KV、indexer K、SWA KV 是随输入产生的缓存数据。Q 和 Attention 权重用于当前计算，通常不存入历史 KV Cache。

Global main KV and indexer K use FP4, including additional storage for quantization scales. Local SWA uses FP8.

As shown in the formula above, amortized per original token across the model, global caching costs approximately **890 Bytes/Token**.

For T=10000, global caching occupies `25000 × 356 = 8,900,000 B`. This counts only global main KV and indexer K; local SWA, index management, partial compression groups, model weights, and runtime activations are additional.

**Weights versus caches:** projection matrices, Norm gains, and Indexer parameters are learned model weights. Main KV, indexer K, and SWA KV are input-dependent cached data. Queries and Attention weights serve current computation and are normally absent from historical KV caches.

### 1.4 KV 共享为什么能加快 Prefill

![V4.1 Prefill 的两条路径：全部 10000 个位置生成全局 KV，末尾 128 个位置继续跑后 20 层](images/deepseek-v4.1-flash-prefill.svg)

#### 1.4.1 全局 KV 在第 20 层输出后就能准备好

沿用 10000 个输入 Token 的例子，假设没有可复用的缓存。**全部 10000 个位置都算到第 20 层。** 第 21 层的 Full 用这些位置的 H₂₀ 投影出 10000 条全局 KV，供第 21–40 层共用。

这与第 1.2 节图中的共享关系是同一件事。**后半段所需的历史全局 KV 只依赖 H₂₀**，所以准备这份缓存时，可以跳过旧位置在后半段的 Attention 和 MoE。最后一个输入位置仍需算到第 40 层，用它的最终 Hidden State 预测第一个输出 Token。

For a 10,000-token prompt with no reusable cache, **all 10,000 positions run through layer 20**. The Full layer at 21 projects their H₂₀ states into 10,000 global KV entries shared by layers 21–40.

This is the sharing shown in Section 1.2. **The second half's global KV depends only on H₂₀**, so building it can skip Attention and MoE in the second half for older positions. The final input position still runs through layer 40, and its hidden state predicts the first output token.

#### 1.4.2 用末尾 128 个位置准备各层的 SWA

全局 KV 准备好后，后半段还要建立各层自己的 SWA。**单层窗口是 128，但精确计算所需的历史会跨层向前延伸。** 例如第 22 层在位置 `9873` 做 SWA 时，正常窗口会使用位置 `9872` 的 KV，而这条 KV 来自第 21 层在 `9872` 的输出。这样就依赖了末尾 128 个位置之外的层计算。

部署时，**SWA Bounded Replay** 让位置 `9873–10000` 继续跑后 20 层，并将每层的局部窗口截在这段后缀内。较早的位置仍可通过全局 KV 被选中。这样能用短后缀准备各层的局部缓存，得到的是近似状态。进入 Decode 后，每步只处理一个新位置，复用已有窗口并写入当前 KV。

The Decoder still needs a separate SWA cache at each layer. **The window spans 128 positions per layer, and the dependencies of exact computation reach further back across layers.** At position `9873`, layer 22 would normally read the local KV at `9872`, which depends on the layer 21 output at that earlier position.

With **SWA Bounded Replay**, positions `9873–10000` traverse the last 20 layers and each SWA window is clipped to that suffix. Earlier positions remain accessible through global KV. This prepares approximate local caches from a short suffix. Each Decode step then processes one new position and updates its windows incrementally.

| 阶段 / Phase | 前 20 层的计算位置 / Positions through layers 1–20 | 后 20 层的完整计算位置 / Positions through all of layers 21–40 |
| --- | --- | --- |
| Prefill，预测第一个输出 Token / Predict the first output token | `1–10000` | `9873–10000` |
| 首次单步 Decode，预测第二个输出 Token / Predict the second output token | `10001` | `10001` |

## 2 预训练

### 2.1 视觉编码器先单独训练

DeepSeek-ViT 先用约 **470 亿图文对**做 SigLIP 对比学习。图文对来自网页图片和对应的替代文本，图片按原宽高比缩到最多约 **224 × 224**。随后把 ViT 接到一个临时的 **4B MoE 语言模型**上，用约 **236B Token** 做自回归训练。第二阶段使用约 **544 × 544 至 1344 × 1344** 的图像分辨率，通过图像描述、图表和 OCR 数据学习细节。完成后保留 ViT，接入 V4.1 的语言主干。

主干从预训练开始就混合使用纯文本和图文样本。图文样本里的图片先经 ViT 和视觉投影器转换成视觉向量，再放到文本序列对应的图像位置。最初冻结 ViT 主体，最后的归一化层与视觉投影器保持可训练，等主干进入学习率衰减阶段再解冻 ViT。

DeepSeek-ViT first uses SigLIP contrastive learning on about **47 billion image–text pairs** from web images and their alt text. Images are resized to at most about **224 × 224** while preserving aspect ratio. The ViT is then attached to a temporary **4B MoE language model** for autoregressive training on about **236B tokens**. This stage uses image resolutions from about **544 × 544 to 1344 × 1344** and learns fine visual details from captions, charts, and OCR data. The resulting ViT is retained and connected to the V4.1 language backbone.

The backbone mixes text-only and multimodal examples from the start. The ViT and vision projector turn an image into vectors placed at the corresponding image positions in the text sequence. Most of the ViT is initially frozen, while its final normalization layer and the vision projector remain trainable. The ViT is unfrozen when the backbone enters learning rate decay.

### 2.2 预训练数据从哪里来

**纯文本。** V4.1 补入了较新的开源仓库、代码提交、库和框架。筛选还考虑样本带来的新增信息。低质量机器翻译和只改写已有内容的低信息量模型输出，即使字面上不同，也可能被视为隐式重复而过滤掉。

**图文。** DeepSeek 从 Common Crawl 扩充多模态网页来源。网页图片及其替代文本先按图文相关性筛选，再按图像语义去重。交错图文主要来自网页和 PDF。先筛选和去重文档，再取回图片并按文档内容组成图文序列，最后用 SmolVLM 做质量评分。语料还补充 OCR、视觉定位、图像配代码和电脑操作轨迹等专项数据。

两路数据合并时，重叠内容保留图文版本。最终**纯文本样本与多模态样本贡献的 Token 数约为 7:1**。

**Text-only data.** V4.1 adds recent open-source repositories, commits, libraries, and frameworks. Filtering also considers how much new information a sample adds. Low-quality machine translations and low-information model rewrites can count as implicit duplicates even when the wording differs.

**Multimodal data.** DeepSeek uses Common Crawl to broaden its coverage of multimodal webpages. Web images and their alt text are filtered for relevance, then deduplicated by image semantics. Interleaved data comes mainly from webpages and PDFs. The pipeline filters and deduplicates documents before retrieving images, assembles the surviving material into image–text sequences, and uses SmolVLM for quality scoring. Specialized sources add OCR, visual grounding, image–code pairs, and computer-use trajectories.

When the two pipelines produce overlapping samples, the merged corpus keeps the multimodal version. **Text-only and multimodal samples contribute tokens in an approximately 7:1 ratio.**

### 2.3 样本怎么拼成训练序列

超长文档在混合数据之前按固定规则切段。短样本用 **best-fit packing** 填入同一条训练序列，优先找能贴合剩余空间的样本。以 **64K** 序列为例，放入 **40K、20K、3K** 三个样本后，还剩 **1K**。如果这一段空位最终没填上，就用 padding 补齐。报告给出的整体 padding 比例最多为 **0.01%**。

拼接后仍保留样本边界。**样本级注意力掩码**让预测只能使用同一样本中的上下文。这样多个短样本可以共用一条 64K 序列，每个样本仍按自己的上下文训练。

Ultra-long documents are split deterministically before mixing. **Best-fit packing** fills each training sequence with shorter samples that fit the available space. In a **64K** sequence, packing samples of **40K, 20K, and 3K** leaves **1K** slots. Any slots left empty after packing are padded. The report puts the overall padding rate at **0.01%** or less.

Sample boundaries are preserved after packing. A **sample-level attention mask** restricts each prediction to context within the same sample. Short examples can share one 64K sequence while training on their own context.

### 2.4 训练日程和耗时

主干预训练累计处理 **45T Token**，其中 **1T 是 1 万亿**。每步是一次优化器更新，整套集群每步合计处理 **100.6M Token**。全局 batch 可以拆成多个 micro-batch 计算，再汇总梯度做一次更新。以固定的全局 batch 估算，主干共跑了约 **44.7 万步**。下表中的 **64K / 1M** 表示单条训练序列长度。

The backbone processes **45T tokens** in pre-training, with **1T equal to one trillion**. Each step is one optimizer update, and the cluster processes a global batch of **100.6M tokens** per step. The batch can be split into micro-batches whose gradients contribute to one update. The fixed batch size gives about **447,000 steps**. The **64K / 1M** figures below are per-sequence lengths.

| 训练进度 / Progress | 安排 / Schedule |
| --- | --- |
| 起步 / Start | 稀疏注意力从 **64K** 序列长度直接开训。 / Sparse attention starts at a **64K** sequence length. |
| 前 **2,000** 步 / First **2,000** steps | 学习率线性升到 **2.6 × 10⁻⁴**，随后保持至 28T。 / Linearly warm up to **2.6 × 10⁻⁴**, then hold through 28T. |
| **28T** Token | 开始余弦衰减，解冻 ViT 主体并以较小学习率联训。 / Start cosine decay and unfreeze the ViT for joint training at a lower learning rate. |
| **34T** Token | 训练序列长度从 **64K 扩到 1M**。 / Extend the training sequence length from **64K to 1M**. |
| **40T–45T** Token | 学习率降至 **2.6 × 10⁻⁵** 后保持，直至预训练结束。 / Hold the learning rate at **2.6 × 10⁻⁵** until the end of pre-training. |

实际训练天数还取决于集群的平均单步耗时。用 **44.7 万步**演算，连续训练时平均每步 **10 秒**约需 **52 天**，平均 **20 秒**约需 **104 天**。报告给出了累计 Token 数和全局 batch，实际耗时未披露。

Elapsed time depends on the cluster's average step time. At **447,000 steps**, a continuous run would take about **52 days** at **10 seconds per step**, or **104 days** at **20 seconds per step**. These are illustrative calculations. The report gives token counts and batch size, and leaves elapsed time unspecified.

### 2.5 参数更新与并行训练

线性层的矩阵用 **Muon** 更新，Q 和 K 的权重按 Attention Head 分开做 Muon 更新。归一化等非矩阵参数用 **AdamW**。Engram、词嵌入与预测头用带 **Sinkhorn 平衡**的动量更新，Engram 的学习率另乘 **5**。

CSA2 的共享状态可能跨流水线阶段。比如第 21 层产生的共享 KV 供另一阶段的第 25 层读取，训练框架会沿已有的点对点通信传送需要的中间状态，并把梯度传回生产阶段。共享 Indexer 在相关阶段可以有轻量副本，由同一个参数归属阶段汇总梯度并更新。框架按 micro-batch 管理共享状态，供前向、重算和反向使用，最后一个使用者完成后释放。

Linear weight matrices use **Muon**, with separate Muon updates per attention head for Q and K weights. Normalization and other non-matrix parameters use **AdamW**. Engram, token embeddings, and the prediction head use momentum updates with **Sinkhorn balancing**, with a **5×** learning rate for Engram.

CSA2 shared state can cross pipeline stages. If layer 21 produces global KV for layer 25 on a different stage, the training framework sends the required intermediate state through its existing point-to-point path and returns gradients to the producing stage. Lightweight Indexer replicas can run on the participating stages, with one parameter-owning stage aggregating gradients and updating the weights. Shared state is tracked per micro-batch across forward execution, recomputation, and backward propagation, then released after its last consumer.

[技术报告第 4 节 / Technical report §4](https://arxiv.org/html/2609.19969v1#S4)

## 3 后训练

V4.1 沿用 **SFT → RL → OPD**。RL 以可验证的交互任务为数据单位，通过异步训练持续采集长轨迹。最后用多教师全词表 OPD 整合各领域能力。报告公开了 RL 和 OPD 的具体安排，SFT 只说明了所处阶段。

V4.1 follows **SFT → RL → OPD**. RL uses verifiable interactive tasks as its data unit and collects long trajectories with asynchronous training. Multi-teacher, full-vocabulary OPD then consolidates capabilities across domains. The report details RL and OPD and identifies SFT's place in the pipeline.

### 3.1 可验证的任务数据

一条 Agent 训练任务由**题目、初始环境和验证器**组成。题目规定目标，环境给出可重复执行的起点，验证器根据执行结果提供奖励。编码任务的验证通常覆盖两组测试。**Fail-to-pass** 测试在起始版本失败、完成任务后通过，用于验证新增行为。**Pass-to-pass** 测试在修改前后均应通过，用于检查回归。

编码任务取自困难或模型表现不佳的真实 coding session，以及公开 GitHub 仓库。构造流程选定会话节点或 commit，准备容器、依赖和测试，再由多个 Agent 试做。独立质检根据执行轨迹检查环境、题意、测试和难度，修复后的任务重新验证。后续 RL 产生的轨迹也用于复核。通用 Agent 任务则从真实工作流和失败反馈中重建工具接口和任务状态。**任务难度和正确性**还用于训练造题模型。

An agent training task consists of a **problem, an initial environment, and a verifier**. The problem defines the goal, the environment provides a reproducible starting point, and the verifier supplies a reward based on execution results. Coding tasks typically use two kinds of tests. **Fail-to-pass** tests fail on the starting version and pass after the task is completed, verifying the new behavior. **Pass-to-pass** tests should pass before and after the change, catching regressions.

Coding tasks draw on difficult or unsuccessful real coding sessions and public GitHub repositories. The construction pipeline selects a session point or commit, prepares a container, dependencies, and tests, then has several agents attempt the task. Independent review checks the environment, wording, tests, and difficulty against the trajectories. Repaired tasks go through verification again, and later RL trajectories inform further review. General agent tasks reconstruct tool interfaces and task state from real workflows and failure reports. **Task difficulty and correctness** also provide training signals for the task builder.

### 3.2 RL 训练方案

**多框架训练。** V4.1 同时增加 RL 步数和训练覆盖的 Agent 框架。实验包括在 DeepSeek Harness Minimal 下扩展到 **1M 上下文**、在多个 Claude Code 版本之间联合训练，以及联合使用 OpenCode、Pi 和 DeepSeek Harness 的不同模式。沙箱运行对应的框架和工具，worker 将交互转换成统一轨迹交给训练器。部分实验合并不同 RL run 的 checkpoint，用合并权重初始化下一轮 RL。

**推理档位。** 系统提示传入标量 **effort**，采样按**题目和 effort 的组合**分组，奖励在组内减去均值。长度惩罚按推理 Token 数增长并设有上限，单位 Token 的惩罚系数随 effort 升高而指数下降。同一套权重由此学习在不同档位下投入不同的推理预算。报告给出了分组与奖励设计，完整的 GRPO 策略损失配置未披露。

**Multi-harness training.** V4.1 scales both RL steps and the range of agent harnesses. Experiments extend the context to **1M** with DeepSeek Harness Minimal, train jointly across Claude Code versions, and train jointly across OpenCode, Pi, and several DeepSeek Harness modes. A sandbox runs the harness and tools, and a worker converts interactions into a common trajectory format for the trainer. Some experiments merge checkpoints from different RL runs to initialize another run.

**Reasoning effort.** A scalar **effort** is included in the system prompt. Rollouts are grouped by **prompt and effort level**, and rewards are centered within each group. The length penalty grows with the number of reasoning tokens up to a cap, and its per-token coefficient decreases exponentially with effort. A single checkpoint learns to allocate different amounts of reasoning at different effort levels. The report specifies the grouping and reward design and leaves the full GRPO policy loss configuration unspecified.

### 3.3 异步训练系统

Agent rollout 的耗时差异很大，长任务可能拖住同批生成。V4.1 按样本补充并发，并允许未完成的 rollout 跨权重更新继续执行。**同一批 GPU 分时执行生成与训练**。沙箱和 worker 在 GPU 训练池之外的 DSec 上运行，任务环境可以保存状态后恢复。

Agent rollout durations vary widely, and long tasks can hold up a batch. V4.1 replenishes concurrency based on completed samples and lets unfinished rollouts span weight updates. **Generation and training alternate on the same GPUs.** Sandboxes and workers run on DSec outside the GPU training pool, where task environments can save state and later resume.

#### 3.3.1 Rollout 调度

每道题有自己的 GRPO 采样组大小。调度器累计已完成样本释放出的空位，达到下一题所需的组大小便发题。空位可以来自不同题组，奖励仍在原组内计算。训练器有独立的更新条件。已完成样本满足这个条件时，系统在 Token 边界暂停进行中的生成，更新权重并加载新 checkpoint，再恢复 rollout。

Each prompt has an assigned GRPO group size. The dispatcher counts slots freed by completed samples and launches the next prompt when enough slots are available for its group. Slots can come from several groups, while rewards are computed within the original groups. The trainer has a separate update condition. When enough usable samples are ready, the system pauses active generation at token boundaries, updates the weights, loads the new checkpoint, and resumes the rollouts.

#### 3.3.2 跨 checkpoint 恢复

恢复 rollout 会延续两类状态。**任务状态**包含已发生的工具调用、返回结果和环境改动，决定接下来看到的上下文和可操作的现场。**生成状态**包含已经物化的历史 KV Cache，用于从暂停位置继续解码。

设暂停前的固定前缀为 *P*，历史 KV 由旧权重 θ₀ 计算。切换到 θ₁ 后，新位置用 θ₁ 计算 Q、K、V，其中 Q 可以读取 θ₀ 留下的历史 K、V。KV Cache 存的是投影后的张量，更新 W_K、W_V 不会让这些历史值随之刷新。

**省掉的计算是对固定前缀 *P* 的重新 Prefill。** 重做时，用 θ₁ 读取原始提示和已记录的上下文 Token（包括工具交互）来刷新 KV。重算一般会得到不同的 KV，后续动作概率也可能改变。V4.1 接受历史 KV 与当前权重之间的差异来继续生成。用 θ₁ 从任务起点重新采样则会产生一条独立轨迹，可能走向不同的工具调用路径。

A resumed rollout carries forward two kinds of state. **Task state** includes recorded tool calls, their results, and changes to the environment. It determines the context and environment the agent can act on next. **Generation state** includes the materialized historical KV cache used to continue decoding at the paused position.

Let *P* be the fixed prefix at the pause, with historical KV computed under old weights θ₀. After switching to θ₁, new positions compute Q, K, and V under θ₁, and their queries can read historical keys and values saved under θ₀. The cache stores projected tensors, so updating W_K and W_V leaves the saved values in place.

**This skips re-prefill of the fixed prefix *P*.** Re-prefill would use θ₁ to refresh KV from the original prompt and the recorded context tokens, including tool interactions. The recomputed KV would generally differ and could change the probabilities of later actions. V4.1 accepts the discrepancy between historical KV and current weights to resume generation. Resampling from the start under θ₁ would produce a separate trajectory that could take a different tool path.

#### 3.3.3 跨版本样本的训练

完整 rollout 形成一条训练样本，包含实际发生的轨迹及其验证结果。训练前向沿记录的上下文重新计算已采样动作的概率。**MoE 路由回放**按 Token 顺序拼接各段采样时用过的专家选择，并在训练前向沿用这些选择。

异步采样需要处理两种偏差。**策略滞后**来自旧 checkpoint 生成的 Token，调度器限制 off-policy 样本比例，loss mask 将过旧 Token 本身的损失项置零。已记录的 Token 仍可构成后续位置的上下文。**长度偏差**来自短轨迹更早完成，系统可以按数据集限制并发，也可以舍弃部分启动阶段过早返回的短样本。

A completed rollout provides a training sample containing the recorded trajectory and verification result. The training forward pass evaluates sampled actions in their recorded context. **MoE routing replay** concatenates the expert choices from each rollout segment in token order and uses them in the training forward pass.

Asynchronous sampling introduces two kinds of skew. **Policy lag** comes from tokens generated by earlier checkpoints. Scheduling limits the share of off-policy samples, and a loss mask zeros the individual loss terms for excessively stale tokens. Recorded tokens can still provide context at later positions. **Length bias** arises because shorter trajectories finish sooner. The system can cap concurrency by dataset and discard some short samples that finish early at startup.

### 3.4 多教师全词表 OPD

最终 OPD 使用 **40 多个教师模型**。学生生成轨迹，训练器按领域选用教师，在学生实际访问的前缀上使用教师的**全词表下一 Token 分布**做监督。不同领域的教师可以来自不同训练阶段，也可以采用不同模型架构。

OPD 同样采用异步采样。训练期间可以调整数据配比、各数据集并发上限和启用的教师，旧配置下已发出的样本可以在新配置生效后继续完成。

The final OPD run uses **more than 40 teachers**. The student generates trajectories, and the trainer chooses teachers by domain. At prefixes the student actually visits, the teacher supplies a **full-vocabulary next-token distribution** as supervision. Teachers may come from different training stages and use different architectures.

OPD also samples asynchronously. The data mixture, per-dataset concurrency limits, and active teachers can change during training. Samples dispatched under an earlier configuration can finish after the new configuration takes effect.

[技术报告第 5 节 / Technical report §5](https://arxiv.org/html/2609.19969v1#S5)
