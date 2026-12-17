# M1 报告

- 姓名/学号：涂友杰 / 525033910022；

  GitHub 仓库 https://github.com/TMOP2200/Lab5-LLM-Lab.git ； 代码 commit `077a98b`（ `077a98bbeab575879578dafc636c28c4b3ea9211`）；

  环境 Windows 11 + uv、CPython 3.13.15、PyTorch 2.11.0+cpu，全程 CPU 运行。

- 验收命令与结果：

  验收命令为：

  ```
  uv run python -m lab_tools.check m1
  ```

  结果为：49 passed, 0 failed，覆盖 A1–A4， C1–C2 及训练→保存→加载→编解码全链路。

- 语料、目标/实际词表大小、前几轮合并：

 语料是 tokenizer_lab_data/tiny.txt，包含英文短句、中文的「你好，世界！你好，语言模型。」、一个 emoji、<|endoftext|>，还有 aaaa aaa aa a. banana banana bandana。

 目标/实际词表大小：目标词表 280，实际也是 280。

 前几轮合并：h+e→he(10)、t+he→the(7)、a+n→an(7)、a+t→at(6)、a+a→aa(6)、" +the"→" the"(5)、l+o→lo(3)、l+lo→llo(3)、he+llo→hello(3)。括号里是每个 pair 被选中合并时的频次。

- `aaa` 的统计与合并为何不同：`aaa` 里面有两个相邻的 `aa`。统计的是重叠计数，所以 `Word((a,a,a),3)` 对 (a,a) 贡献为 2×3=6；合并的时候是一轮不重叠合并，从左到右碰到 `aa` 就跳一格，所以 `aaa` 只变成 `(aa,a)`。

- tie-break 与编码 merge rank 的含义：训练选 pair 的时候，频次相同就按 bytes 元组的字典序取大的进行操作。编码的时候用训练得到的 merge rank，rank 越小越先组合，不再看频次。

- 中文、emoji、特殊 token 的编码解码记录：`你好，hello world!🙂` 被编码成 12 个 token，解码完全还原。`你好`(278) 被合成一个 token 了，`，`(273) 和 `hello`(266) 各是单 token；`world` 是 " w"(270)+o(111)+rl(279)+d(100) 四个子词；`!`(33)；emoji 是 4 个 UTF-8 字节（240/159/153/130，即 F0 9F 99 82）。高频的 `hello` 合成单 token，但`world` 没合成，emoji 只出现一次所以字节没有被合成。<|endoftext|>你好<|endoftext|> 编码成 [256, 278, 256]，其中 <|endoftext|> 对应 256，整体匹配成单 token，不参与 BPE 合并。

- 为什么 roundtrip 不能独立证明编码正确：decode 只执行「查词表 → 拼接全部 bytes → 一次 UTF-8 解码」的流程，只要词表无损、ID 映射正确，任何编码器都能 roundtrip 还原。roundtrip 验证的是字节流的无损性，而非合并规则的正确性。

- 选做 B 版：两版一致性、重复计时、资源条件与解释：

两版一致性：在 `tinystories_sample.txt`上，A 版和 B 版各自完成 243 次合并，`compare` 逐轮核对 pair 与频次，结果 `equal: true`。

重复计时三次，交替运行顺序消除缓存影响）：

| 轮次 | naive (s) | incremental (s) | 加速比 |
|---|---|---|---|
| 1 | 0.305 | 0.0237 | 12.9× |
| 2 | 0.308 | 0.0241 | 12.8× |
| 3 | 0.305 | 0.0238 | 12.8× |

资源条件：Intel Core i9-14900HX，16GB 内存，纯 CPU 训练（无 GPU）。

解释：A 版每轮合并后对全部 pre-token 重新统计 pair 频次（每轮 O(全部语料)）；B 版用 `build_index` 建pair → 包含该 pair 的 word 集合的索引，每轮只对受影响的 word 做 `update_counts`/`update_index` 局部更新，把每轮工作量从全量重扫降到只碰受影响的词，所以样本上快约 12.8 倍，且结果与 A 版逐轮一致。


- 选做原规模训练：TinyStories 10K / OWT 32K 的数据来源与实际规模、缓存校验和、训练版本、模型文件路径、目标/实际词表大小：

| 项 | TinyStories 10K | OWT 32K |
|---|---|---|
| 数据来源 | HuggingFace `roneneldan/TinyStories`，`TinyStoriesV2-GPT4-train.txt` | HuggingFace `stanford-cs336/owt-sample`，`owt_train.txt` |
| 实际规模 | train 2.23GB（本地 2.1G）、valid 22.5MB | train 4.3G(.gz) → 12G、valid 107M(.gz) → 277M |
| 缓存校验和| `6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443` | `bbeb7f291a981ecfd5cf44b84d0f654b9e96c53dff99f2556b7d2cccaf8c1918` |
| 训练版本 | incremental（B 版） | incremental（B 版） |
| 模型文件路径 | `var/m1/tinystories-B-10k.json`（本地） | `var/m1/owt-B-32k.json`（并行智算平台） |
| 目标/实际词表 | 10,000 / 10,000 | 32,000 / 32,000 |


- 选做原规模训练：预分词/缓存读取/BPE 训练/整条命令耗时、峰值内存及测量方法、实际 CPU 型号与预分词进程数：

| 项 | TinyStories 10K | OWT 32K |
|---|---|---|
| CPU 型号 | AMD EPYC 7402（并行智算平台，10 vCPU） | AMD EPYC 7402（并行智算平台，10 vCPU） |
| 内存 | 32GB | 32GB |
| 预分词进程数 | 2（`--workers 2`） | 8 块顺序处理（分块脚本，因为 12G 单次读入会 OOM） |
| 预分词耗时 | 211.3s（整条 3:33） | 整条 36:03 |
| 缓存读取耗时 | 0.047s | 6.89s |
| BPE 训练耗时 | 5.47s（整条 5.69s） | 823.3s（整条 13:51） |
| 峰值内存 | 预分词 5.2 GiB、训练 119 MB | 预分词 7.60 GiB、训练 9.34 GiB |

测量方法：耗时用 CLI 的 `input_seconds`（预分词/缓存读取）与 `training_seconds`（BPE）区分；整条命令耗时与峰值内存用 `/usr/bin/time -v` 的 `Elapsed` 和 `Maximum resident set size` 测量。注意：TinyStories 预分词是多进程（workers=2），`time -v` 的 RSS 只测主进程、非各进程精确总和；OWT 预分词是单进程分块，RSS 准确。

- 选做语料分析：最长普通 token（bytes 长度及解释）、两种词表差异、验证文档压缩率与跨语料表现：

最长普通 token：TinyStories 10K 为 `" accomplishment"`（15 bytes，带前导空格，id 7160），是干净英文单词；OWT 32K 为 `ÃÂ` 重复 32 次（64 bytes，id 25822），是网页抓取的 mojibake（UTF-8 被二次错误编码），BPE 把重复乱码合并成超长 token。

两种词表差异：TinyStories 是规范童书语料，token 短而干净；OWT 是网页抓取文本，含大量编码乱码，产生超长无意义 token。

验证文档压缩率（各取 10 篇完整验证文档，UTF-8 字节数 ÷ token 数）：

| 文档 × 词表 | bytes/token |
|---|---|
| TinyStories × TinyStories | 4.04 |
| TinyStories × OWT | 3.90 |
| OWT × OWT | 4.51 |
| OWT × TinyStories | 3.41 |

跨语料表现：换词表后压缩率都下降，且不对称。TinyStories 文档换 OWT 词表仅降 3.5%（32K 词表更大，能覆盖童书词）；OWT 文档换 TinyStories 词表降 24%（10K 词表小，缺乱码和丰富词汇，被拆成更多 token）。


# M2报告

- 代码 -commit 和测试结果：

  commit：`077a98b`（ `077a98bbeab575879578dafc636c28c4b3ea9211`）（T1~T6）和 `d3127a8`（ `d3127a8d09b362f60bfa7343255cc9d072ab834a`）

  测试结果：
  ```
  uv run python -m lab_tools.check m2
  ```
  
  68 passed, 0 failed

- 张量形状

  | 环节 | 输入形状 | 输出形状 | 哪个维度的含义发生变化 |
  |---|---|---|---|
  | Embedding | [B,T] | [B,T,D] | 最后一维：token ID → D 维词向量|
  | Q/K/V 投影与拆头 | [B,T,D] | [B,H,T,Dh] | 最后一维 D 拆成 H×Dh |
  | attention 分数和 softmax | [B,H,T,Dh] | [B,H,T,T] | 最后一维 Dh → T |
  | 合头、输出投影 | [B,H,T,Dh] | [B,T,D] | H×Dh 合并回 D|
  | FFN | [B,T,D] | [B,T,D] | 最后一维先 D → F 再 F → D |
  | LM head | [B,T,D] | [B,T,V] | 最后一维 D → V |

-Parameter、buffer、ModuleList 各有什么作用？

 nn.Parameter：注册可学习权重，会被 .parameters() 找到、被优化器更新、被 .to(device) 搬运、被 state_dict() 保存。
 register_buffer：注册「非可学习、但随设备移动」的张量。
 ModuleList：把多个子模块按列表注册，让它们被 .parameters()、.to(device)、state_dict() 正确找到。

-为什么因果 mask 包含对角线？为何 softmax 沿 key 维度？

 含对角线：位置 i 允许关注 j≤i。给定位置 i 的输入，模型预测的是下一个 token，当前位置的输入是已知输入，不是目标；若不含对角线，位置 i 无法看到自己的输入，缺少信息。
 softmax 沿 key 维：每个 query 对 K 个 key 求相似度得到权重，这 K 个权重要在 key 这一维上归一化，所以沿最后一维（key 维）做 softmax。

-pre-norm 残差的两步数据流；模型为什么返回 logits？

 两步数据流：y = x + Attention(RMSNorm₁(x))，z = y + FFN(RMSNorm₂(y))。pre-norm 就是先做归一化，再做注意力和前馈计算，最后把原始输入加回去。
 返回 logits：训练和生成两个环节会各按各的方式处理原始分数。

-修改未来输入后的因果性检查；各参数是否有有限梯度？

 因果性：改掉位置 i 之后的未来输入，位置 i 及之前的输出完全不变。
 有限梯度：backward 后每个参数的 .grad 都是有限值，并且没有 inf/nan，说明前向反向数值稳定。

 
-填写指定配置的参数量，并列出 QKV、QKᵀ、对 V 加权、O 投影、FFN 的矩阵形状与 FLOPs。说明 T 变长时变化最大的部分。无需运行大模型。

 参数量 = 2VD + L(4D² + 3DF + 2D) + D

 | 操作 | 矩阵形状 | FLOPs |
 |---|---|---|
 | QKV | 3 × [B,T,D] @ [D,D] | 6BTD² |
 | QKᵀ | [B,H,T,Dh] @ [B,H,Dh,T] | 2BT²D |
 | 对 V 加权 | [B,H,T,T] @ [B,H,T,Dh] | 2BT²D |
 | O 投影 | [B,T,D] @ [D,D] | 2BTD² |
 | FFN | w1/w3 [B,T,D]@[D,F]，w2 [B,T,F]@[F,D] | 6BTDF |

 QKᵀ 和 对 V 加权 两项，各 2BT²D，随 T 平方增长；其余（QKV/O/FFN）都只随 T 线性增长。

# M3 报告

-代码 commit、测试结果
 
 代码 commit 866eec7（866eec7912b591fdbe07547da2792df2d399e289）；
 
 测试代码和结果：
 ```
 uv run python -m lab_tools.check m3
 ``` 
 77 passed, 0 failed。

- 大 logits 下的交叉熵与梯度检查：

 交叉熵：直接算 exp(z) 在 z 很大时会溢出成 inf，损失会变成 nan。稳定做法是每行先减最大值 m=max(z)，再算 log(Σ exp(z−m)) − (z_target−m)，在不改变结果的情况下让最大项变成 exp(0)=1、其余 ≤1，永远不会溢出。

 梯度检查：给参数加一个极小扰动 ε，看损失变化量除以 ε，算出"手算梯度"，再跟 backward() 自动算出的梯度对比。两者几乎相等，说明反向传播实现正确。

- AdamW 一步手算与运行值：
 
 用测试 test_adamw_hand_calculation 的实际参数：p=1.0、g=2.0、lr=0.1、β1=0.9、β2=0.99、eps=0.01、weight_decay=0.2、t=1。

 手算：

 $m_1 = \beta_1 m_0 + (1-\beta_1) g_1 = 0.9 \times 0 + 0.1 \times 2.0 = 0.2$

 $v_1 = \beta_2 v_0 + (1-\beta_2) g_1^2 = 0.99 \times 0 + 0.01 \times 2.0^2 = 0.04$

 $\alpha_1 = \frac{\eta\sqrt{1-\beta_2^1}}{1-\beta_1^1} = \frac{0.1\sqrt{1-0.99}}{1-0.9} = \frac{0.1\times0.1}{0.1} = 0.1$

 $\theta_1 = \theta_0(1-\eta\lambda) - \frac{\alpha_1 m_1}{\sqrt{v_1}+\epsilon} = 1.0(1-0.1\times0.2) - \frac{0.1\times0.2}{\sqrt{0.04}+0.01} = 0.98 - \frac{0.02}{0.21} = 0.8848$

 运行值：m=0.2、v=0.04、p=0.98−0.1×0.2/0.21。

- SGD 不同学习率的现象，附 toy_results.json：

 lr=1.0 收敛太慢（经历 10 步， loss 才降到 21.74）；lr=10.0 稳定收敛（降到 3.53）；lr=100.0 出现震荡（第一步时 loss 不减少）；lr=1000.0 直接发散（loss 爆炸到 2.4×10¹⁸）。数据见 toy_results.json。

- AdamW toy loss 是否下降： 下降

- warmup/cosine 边界值，附 schedule.svg：
 
 warmup 起点：t=0：lr=0
 warmup 终点，cosine 起点：t=10：lr=0.001
 cosine 终点：t=100：lr=0.0001

![图1：schedule](image.png)

- 裁剪前后的全局梯度范数与方向：

 以测试 test_global_clipping 为例：两个参数的梯度分别是 [3.0] 和 [4.0]，max_norm=2.5。裁剪前：全局范数为 5。裁剪后：范数为 2.5 = max_norm。方向：裁剪前后方向不变，都为 [3,4]。

- 为什么 backward 前需要清零；哪些变量是优化器状态？

 为什么清零：loss.backward() 是把梯度累加到每个参数的 .grad 上。如果不清零，上一步的梯度会跟这一步的混在一起，使得参数更新出错。所以每次更新前清零。

 哪些变量是优化器状态：t（从 1 开始的步数）、m（一阶矩）、v（二阶矩）。

- P 个 FP32 参数的参数/梯度/m/v 内存，以及估算未包含什么： 内存分别占 4P bytes；未包含激活值，临时张量以及缓存，框架运行时的开销等。

# M4

## 实现与版本

- 代码来源 commit：`ae1d8f8`。

- 主要修改（M4 相关 3 个文件）：
 `training_lab_code/data.py`：S1 `get_batch`
 `training_lab_code/student.py`：S2 `train_step`、S3 `weighted_validation_loss`
 `generation_lab_code/sampling.py`：G1 `last_logits`、G2 `temperature_probabilities`、G3 `nucleus_keep`

- 排错记录：
 正式数据准备：没有找到`manifest.json`、`tokenizer.json`、`train.npy` 和 `valid.npy`等文件，使用 Tiny Stories 自行处理。本地 16G 跑 TinyStories 2.1G 预分词报 `MemoryError`，改到平台（32G）完成；OWT 12G 单次读入会 OOM，故 M4 正式训练用 TinyStories 2.1G（配合 `m4_pilot.json` 的 vocab 10000）。

## 正确性

- 阶段验收结果；输入/目标错一位的例子。

 `check m4` 86 passed，S1–S3、G1–G3 全部通过。`get_batch`（S1）给定起点 s、长度 T，输入 `x = data[s:s+T]`，目标 `y = data[s+1:s+T+1]`，目标比输入错开一位，即 next-token 预测。例：token 数组 `[a,b,c,d,e]`、T=3、s=0 时，`x=[a,b,c]`、`y=[b,c,d]`，位置 i 的目标是位置 i+1 的 token。

- 固定 batch 过拟合初始/最终 loss。

 `verify_training` 用固定 batch 反复训练，loss 5.7094 → 0.0005。

- 连续训练与恢复训练的差异，恢复了哪些状态。

 连续训练 40 步，与训练 20 步 → 保存 → 恢复 → 再训练 20 步的 valid loss 逐位一致。恢复的状态：模型权重、优化器状态、随机数生成器状态。

- 梯度累积与一次大 batch 的对照。

 S2 中每个 microbatch 的 loss 除以 microbatch 数再反向传播、梯度累加，最后更新一次，数学上等价于 `batch_size × gradient_accumulation` 的一次大 batch，但是能省显存。

- 一个实际排查的问题、证据与修复。

 本地 16G 内存跑 TinyStories 2.1G 预分词报 `MemoryError`（证据：`_process_chunk` 的 `stream.read(...).decode` 处 MemoryError traceback），修复为改到平台（32G）分块处理。

## 短训练

- 数据/tokenizer 标识、模型配置、训练 token 数、精度、耗时、验证范围、曲线；说明实际配置与选择原因。

 数据/tokenizer：自建四文件包 `var/course_data`（manifest.json + tokenizer.json + train.npy 1.1G + valid.npy 11M），tokenizer 为 TinyStories 10K（vocab 10000），原始数据 HuggingFace `roneneldan/TinyStories`。

 模型配置：`configs/m4_pilot.json`（vocab 10000、context 256、d_model 256、4 层、8 头、d_ff 704、SwiGLU + RMSNorm + RoPE）。

 训练 token 数：4,096,000（500 步 × 8192 tokens/步）。精度 fp32。耗时 44.9s（wall），吞吐 91,263 tokens/s，峰值显存 769 MB。

 验证范围：每 100 步 eval 一次，前部固定窗口（eval_batches=64 × eval_batch_size=8 × eval_context_length=256）。

 曲线：`var/m4_submission/curve.svg`，valid loss 3.71 → 2.79，perplexity 16.35。

 选择原因：用 TinyStories 2.1G 而非 M1 的 OWT 12G（12G 单次读入会 OOM）；pilot 配置是文档给的示例规模（500 步 / 4M tokens），足够观察收敛。

![图2：m4_curve](image-1.png)

## 生成

- 固定 prompt、随机种子、temperature/top-p、生成记录；解释最后位置 logits、EOS 与上下文截断。

 固定 prompt："Once upon a time"；随机种子 42；temperature=1.0；top_p=0.9；max-new-tokens=128。

 生成记录（m4_pilot）："Once upon a time, there was a big moon who lived in a lazy castle. The yard wanted to find fun friends, but he knew the alligator would be curious.<|endoftext|>"

 解释：采样取最后位置的 logits（G1 `last_logits` 返回 [B,V]），按 temperature 缩放 + top-p 核采样（G2/G3）；生成到 `<|endoftext|>`（EOS）停止；长 prompt 只保留最近 context_length 个 token（滑动窗口，位置从 0 重新编号）。


## 流程理解

- 说明一段训练或生成核心代码，以及验证时确认的一个不变量。

 说明 `train_step`（S2）核心代码：zero_grad → 逐个 microbatch `forward_loss` → 每个 `loss/len(batches)` 反向传播 → `clip_gradients`（全局范数裁剪）→ `optimizer.step`（只更新一次）。

 验证时确认的不变量：恢复训练后 valid loss 与连续训练逐位一致（4.7188560962677），说明模型权重、优化器状态和随机状态都在 checkpoint 中完整恢复。

# M5 

## 实现与版本

- 代码 commit：`451260e`。

- 修改内容：M5 是纯配置实验，无模型/训练代码改动。新增三个候选配置——`m5_lr_0.003.json`（max_lr 0.001→0.003）、`m5_no_warmup.json`（max_lr 0.003 + warmup_steps 0）、`m5_warmup_300.json`（max_lr 0.003 + warmup_steps 300）。基线沿用仓库已有的 `configs/m5_baseline.json`。

- 正确性检查记录：M5 复用 M1–M4 的代码（无代码改动），代码正确性由前四阶段的 `check` 保证（M1 49、M2 68、M3 77、M4 86 全部 passed）。M5 阶段运行 `check m5` 回归 M1–M4，91 passed，代码测试通过；`check m5 --submission` 将在打包实验产物后运行，核查研究证据。

## 假设与计划

- 研究问题、动机、预期影响、主指标；修改什么、保持什么；按相同 token 数还是相同运行时长比较；记录具体设置。

 实验一：学习率调优
 研究问题：在 40M tokens 训练量下，把学习率从 0.001 提到 0.003 能否收敛到更低的验证 loss？
 动机：基线 lr=0.001 是保守默认，小模型（约 8.3M 参数）在 40M tokens 下仍欠拟合，更高的 lr 可能更快收敛。
 预期影响：lr=0.003 更快收敛、相同训练量下达到更低验证 loss；若发散则说明 0.001 已接近稳定上限。
 修改什么：`max_lr`（0.001 → 0.003）。

 实验二：warmup 调优（在 lr=0.003 之上）
 研究问题：lr=0.003 较激进，warmup 长度（0 / 100 / 300）对最终 loss 有什么影响？有没有比 100 更优的 warmup？
 动机：warmup 帮激进学习率平稳起步；试探更短（0）或更长（300）的 warmup 能否进一步优化。
 预期影响：warmup=100 可能已是最优；过短（0）初期震荡、过长（300）拖慢早期收敛，两者都可能略差。
 修改什么：`warmup_steps`（100 → 0 与 100 → 300 两个方向各跑一次）。

 两实验共同设置
 主指标：验证 loss（同时报 perplexity）。
 保持什么：同一份数据/tokenizer（`var/course_data`）、随机种子 42、模型结构、验证窗口（前部固定窗口）；每个实验只改一个变量。
 比较方式：按相同训练 token 数比较（各 40,960,000 tokens、5000 步）。
 具体设置：基线 `configs/m5_baseline.json`；候选 `configs/m5_lr_0.003.json`、`configs/m5_no_warmup.json`；fp32、RTX 4090。

## 配置与结果

| 运行 | 改动 | 参数量 | 训练 tokens | 时间 | 验证 loss | 吞吐 | 峰值显存 |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | lr=0.001, warmup=100 | 8,333,568 | 40,960,000 | 445.4s | 1.856 | 91,962/s | 769 MB |
| candidate | lr=0.003, warmup=100 | 8,333,568 | 40,960,000 | 445.4s | 1.747 | 91,961/s | 769 MB |
| warmup_300 | lr=0.003, warmup=300 | 8,333,568 | 40,960,000 | 718.0s | 1.758 | 57,044/s | 769 MB |
| no_warmup | lr=0.003, warmup=0 | 8,333,568 | 40,960,000 | 391.0s | 1.762 | 104,764/s | 769 MB |

数据/tokenizer：`var/course_data`（TinyStories 10K 自建四文件包，vocab 10000）。验证窗口：前部固定（eval_batches=64 × eval_batch_size=8 × eval_context_length=256）。种子：42。曲线：`curve.svg`（tokens 横轴）+ `time_curve.svg`（wall_seconds 横轴）。无失败或提前停止的试跑。峰值显存是 CUDA allocated memory，非整张 GPU 总占用。时间列的差异——391s/445s/718s——可能是重新开机后的 GPU 竞争/时序噪声，warmup 本身不改变前向反向计算量，吞吐不应受影响，以 loss 为主要指标。

![图3：curve_time](image-2.png)

![图4：curve_tokens](image-3.png)

## 生成比较

相同 prompt "Once upon a time"、temperature=1.0、top_p=0.9、seed=42、max-new-tokens=128。

baseline（lr=0.001）：
"Once upon a time, there was a big playground. Many kids went to play in the park. One day, a girl named Lily saw a hose in the park. She was very happy. She wanted to play on the slide, but she knew it was not his. Lily saw a boy named Tim. Tim asked, "Can I play with the hose too?" Lily said, "Yes, you can try it!" Tim took the hose and started to play with it. He saw it having fun, but he did not want to be close. Tim decided to go around the park with the hose. He pushed the hose into the air and"

candidate（lr=0.003）：
"Once upon a time, there was a big other kids who liked to play with her. One day, her mom and dad were in the house. The kids were playing with her toys when they heard a loud noise. They did not know what was happening. A little girl named Amy went to the wall and saw a tiny mouse. The mouse was hiding in the furniture. Amy and her mom were very surprised. They all came out and played with the mouse. They ran around and had fun and were very happy. Then, Amy's mom, dad, heard the noise and came running out. The noise was coming from the air! Amy and"

warmup_300（lr=0.003, warmup=300）：
"Once upon a time, there was a big tunnel. In the tunnel, there were many beautiful colors. Many animals lived near the tunnel. One day, a little girl named Lucy went on a walk. She saw a new animal. The animal was just one animal. Lucy was very excited. Lucy wanted to talk to the new animal. She said, "Hello, little animal. What are you doing?" The little animal did not know either. Lucy thought for a moment. Then, she asked, "Who are you?" The animal told her that it was an animal from the other cats. Lucy was a little scared, but she liked the"

no_warmup（lr=0.003, warmup=0）：
"Once upon a time, there was a big parrot named Polly. Polly was a very serious parrot. She could do big things like flying. One day, Polly saw her friend Tim. Tim was sad. riger had a question. "Why are you sad?" he asked. Polly told him about her wish. "I lost my toy," said Polly. They looked everywhere for it. Then, they found a toy under a bush. They both wanted to find the toy. They looked under the bush and behind the bushes. Finally, they found the toy near the bush. Polly was so happy! Polly and Tim played with the toy car and had"

观察：四条都是连贯的 TinyStories 风格，但各有小瑕疵——baseline 有代词逻辑问题（"it was not his"）、candidate 有语法错误（"a big other kids"）、warmup_300 有轻微重复（"The animal was just one animal"）和怪异搭配（"animal from the other cats"）、no_warmup 有断裂词（"riger"）和代词不一致（Polly 先 she 后 he）。128 token 内四条没有明显质量高下之分。

 ## 解释与局限

- 证据是否支持假设：lr 实验支持——lr=0.003 最终 loss 1.747 vs 0.001 的 1.856（-5.9%），且全程每一步都更低，说明基线 0.001 确实偏保守。warmup 调优的预期（100 已经距离最优较近）得到验证——warmup=0（1.762）、warmup=300（1.758）都比 100（1.747）略差。

- 混杂因素：只有一个种子（42），结果含随机波动；验证 loss 方差未估计；warmup_300 的时间（718s）是重新开机后的 GPU 竞争，非 warmup 的真实影响。

- 单种子 + 短训练能/不能说明什么：能说明 lr 的 5.9% 差异较大、相对可信；不能说明 warmup 那 0.6%~0.9% 的差异是真实效应还是噪声，也不能保证 40M tokens 下的最优 lr 在更长训练下不变。

- 无收益也如实报告：warmup 调优未带来提升。

- 下一步最有价值的实验：加第二个种子验证鲁棒性；扫 lr（0.002、0.005）找最优；更长训练看 0.003 的优势是否持续。
