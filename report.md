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


- 选做原规模训练：TinyStories 10K / OWT 32K 的数据来源与实际规模、缓存校验和、训练版本、模型文件路径、目标/实际词表大小：

- 选做原规模训练：预分词/缓存读取/BPE 训练/整条命令耗时、峰值内存及测量方法、实际 CPU 型号与预分词进程数：

- 选做语料分析：最长普通 token（bytes 长度及解释）、两种词表差异、验证文档压缩率与跨语料表现：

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

- 裁剪前后的全局梯度范数与方向：

 以测试 test_global_clipping 为例：两个参数的梯度分别是 [3.0] 和 [4.0]，max_norm=2.5。裁剪前：全局范数为 5。裁剪后：范数为 2.5 = max_norm。方向：裁剪前后方向不变，都为 [3,4]。

- 为什么 backward 前需要清零；哪些变量是优化器状态？

 为什么清零：loss.backward() 是把梯度累加到每个参数的 .grad 上。如果不清零，上一步的梯度会跟这一步的混在一起，使得参数更新出错。所以每次更新前清零。

 哪些变量是优化器状态：t（从 1 开始的步数）、m（一阶矩）、v（二阶矩）。

- P 个 FP32 参数的参数/梯度/m/v 内存，以及估算未包含什么： 内存分别占 4P bytes；未包含激活值，临时张量以及缓存，框架运行时的开销等。