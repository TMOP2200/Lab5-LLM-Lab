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

- 选做 B 版：未完成。 
- 选做原规模训练：未完成。
- 选做语料分析：未完成。
