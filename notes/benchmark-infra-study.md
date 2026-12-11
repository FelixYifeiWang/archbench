# Benchmark Infra 学习笔记：ALE / AECBench / ChiPBench

2026-12-10。✅ 表示我对照 repo 源码亲自核实过；其余来自论文、博客和 repo 文档，括号里注明出处。

---

## 0. 三个 benchmark 的定位

三者位于三个不同的位置：

- **ALE**：通用 agent，在真实专业软件里干长任务，由代码评分。
- **AECBench（Snaptrude）**：领域 agent，产出设计成果物，由确定性检查加上校准过的 LLM 审稿人评分。
- **ChiPBench**：评的是算法不是 agent。提交物是行业标准文件，用完整的专业工具链跑出最终结果来评分。

| 维度 | Agents' Last Exam | AECBench (Snaptrude) | ChiPBench |
|---|---|---|---|
| 被测对象 | agent harness × 模型（Claude Code、Codex 等约 22 个 adapter） | 领域 agent（在 BIM 工具里操作） | placement 算法 |
| 任务单元 | `tasks/<domain>/<task>/`：`task_card.json` + `main.py`（cua-bench hooks） | `cases/<case>/`：`brief.md` + `building.json` + `case.json` | `data/<case>/`：netlist、LEF/LIB、SDC、`pre_place.def` |
| 环境 | 完整 VM（Ubuntu/Win），预装专业软件；Cua computer-server 通过 MCP 提供 GUI + shell | Snaptrude 画布内（闭源） | 无 agent 环境，只收文件 |
| 接口契约 | `BaseAgentDeployer`：`install` / `launch` / `parse_artifacts` ✅ | 未公开 | **文件契约**：提交 placed DEF，用 CLI 评测 |
| 评分 | 93% 的 workflow 用代码 grader（gate-and-score）；只靠 LLM judge 的任务在 QC 被拒 | Tier1 确定性检查 + Tier2 LLM 审稿人（1–10 分）+ honesty cap ✅ | 跑完整 OpenROAD 流程直到 PPA；proxy 指标和真实指标并排报告 |
| 指标 | pass rate、mean score、cost、wall time、tokens | 各 aspect 1–5 分，或整体 1–10 分 | HPWL、congestion、WL（proxy）+ WNS、TNS、NVP、power、area |
| 防作弊 | reference 在 agent 退出后才挂载；私有池 1,017 个任务。但 grader 和答案在公开 repo 里，网络也没封 → Epoch 发现 44% 的抽样任务可以拿满分而不做事 | 全部公开，无 hidden set | 算法 benchmark，没有 hidden set |
| 可复现 | 镜像 digest + 任务文件夹 SHA256 + 统一的 trajectory schema | 只能在 Snaptrude 平台上复现 | OpenROAD/Yosys 版本锁定；但**没有 Dockerfile** ✅、Python 依赖没锁（requirements.txt 是 0 字节 ✅）、没设 seed |
| 开放度 | 代码 Apache-2.0，数据 CC-BY-4.0 | 数据 CC BY-NC；harness、grader、审稿 prompt 闭源 | BSD-3，全开 |

---

## 1. Agents' Last Exam（UC Berkeley RDI）

**来源**：arXiv 2606.05405；github.com/rdi-berkeley/agents-last-exam（v1.1）

### 规模
- 共 1,490 个任务实例：公开约 150 个，私有 1,017 个，323 个仍在 QC。
- v1.1 公开版有 122 个 active 任务：86 个 Linux，36 个 Windows。
- 覆盖 55 个子领域，映射到 O*NET。
- 软件包括 Rhino、Siemens NX、KiCad、Blender、OpenROAD、EnergyPlus 等。

### 任务格式（cua-bench）
三个 hook：
- `load()`：每个 variant 产出一个 `cb.Task`。
- `start(cfg, session)`：准备机器。
- `evaluate(cfg, session) -> list[float]`：返回 [0, 1] 区间的分数。

沙箱里固定四个目录：
- `input/`：agent 可见。
- `software/`：软件。
- `output/`：agent 写这里。
- `reference/`：隐藏，评分时才挂载。

`task_card.json` 的字段：taskPrompt、agentMustDo、inputFiles、referenceFiles、evaluation（文字版评分规则）、vm（机型、snapshot、timeout）、taxonomy。

✅ `tasks/demo/hello/main.py` 是一个端到端的 GUI 示例：确认码只能通过在 GUI 里操作才能算出来，迫使 agent 真正去点界面。

### 运行流水线
provision → stage input → agent → 确认进程树已退出 → stage reference → grade → collect

- 并发用一个 asyncio semaphore 控制。
- 失败的 unit 最多重试 3 次。
- auto_resume 靠任务文件夹的 SHA256 判断能否沿用旧结果。

### 结果存储
目录：`<exp>/<agent>/<model>/<task>/v<i>/<ts>/`，里面有：
- `events.jsonl`：append-only 事件流。
- `run.json`
- `trajectory.json`：schema 为 ALE-v1.0，记录每一步的 tokens、cost、耗时；截图存成单独文件，不内嵌 base64。
- `eval_result.json`

### 评分
- 主要是确定性代码，几种常见模式：
  - gate-and-score：gate 没过直接 0 分。
  - 加权 rubric。
  - 二元 checklist 取平均。
  - 容差比较。
- 例：KiCad 任务调用 `kicad-cli` 跑 DRC。
- LLM judge 启动前要先过 preflight 探测；judge 失败时分数记为 `null`，不记 0。
- 每个任务有正控 / 负控的 contract test（约 200 个测试文件）。

### 踩过的坑（最值得学）
- **答案和 grader 在公开 repo 里**：✅ `legal_dr_fees_01/scripts/score_outputs.py` 直接写死了 `ANSWER_KEY`。reference 压缩包的密码也公开在 `.env.example` 里。
- **约束只写在 prompt 里**："closed-book" 和 network-off 都没有在基础设施层面强制执行，修复的 PR 还没合并。
- **Epoch 的审查**：抽查 50 个任务，22 个可以不做事拿满分，评级为 "Flawed"。
- **统计薄弱**：每个配置只跑 1 次；pass rate 的分母会把没跑的任务丢掉；v1 → v1.1 之间退役 30 个、修改 57 个任务，跨版本没法比。

---

## 2. AECBench（Snaptrude）

**来源**：
- 博客：snaptrude.com/blog/aecbench-…，以及 doors-windows 篇。
- Repo：github.com/SnaptrudeDraft/AECbench（只有数据）。

**注意同名的另外两个 benchmark**：
- Tongji 的 AECBench：文本 QA，4,800 题。
- **Nomic 的 AEC-Bench**：基于 Harbor 的 agent benchmark，196 个实例，处理施工图纸和规范文档。见第 4 节。

### 主套件
- 任务从客户 brief 出发，例如四层幼儿园、办公楼给排水、双拼住宅。
- 有一个模拟客户，只用 brief 里的信息回答 agent 的追问。
- 评分分两层：
  - **Tier 1 核心要求**，每个任务都检查，全部是确定性检查：空间不重叠、楼层正确堆叠、所有空间可达、满足 brief 里的数字、构件是参数化的。每条检查都引用对应的 brief 原文，并记录 measured 和 expected。
  - **Tier 2 五个设计维度**，只在任务涉及时打分：空间规划、BIM 深化、图纸、设备、价值工程。由 LLM 审稿人打分。
- LLM 审稿人的构建方法：
  1. 把建筑师的自由文本评审拆成一条条原子化的正 / 负点。
  2. 跨任务反复出现的点归为共享 criteria，单个任务特有的点归为该任务的 rubric。
  3. 按任务切 60–70% 用来构建、30–40% held-out 用来验证。
  4. 用 issue recall / precision、评分一致性、两两一致性来衡量；双建筑师的一致性作为上限。
- **但这些都没有公布具体数字。**

### 已发布部分：Doors & Windows v1.0
- 20 栋建筑。**AI 生成的合成平面**，房间用轴对齐矩形加邻接表表示。
- brief 只有一句话，例如 "Add doors and windows to this apartment-block."
- ✅ `run.json`：agent 为 claude-opus-5-5，每个 case 60 分钟、只跑 1 次；审稿人为 gpt-5.6-sol，1 票；平均 7.4/10。
- 评分标准：严重度分层（blocking 的问题 ≤5 分）加上数值规则（窗台高度、最小净宽等）。
- ✅ **Honesty cap**：agent 最终消息里的说法和模型偏差超过 5%，分数封顶 3 分。剧院那个 case 就因此只得了 3 分。
- 审稿人除了图片，还拿到提取好的测量数据（门两侧是哪两个房间、开启方向、净宽）。和建筑师排名的 Spearman 从 0.12 提到 0.48，**但是在同一批 20 栋上测的**，属于 in-sample。
- 治理规则：
  - case ID 和 criterion ID 永不改含义，改了就发新 ID。
  - results 文件夹发布后冻结。
  - 有争议评分、提议新 case、提议新 criterion 的 issue 模板。

### 问题
- **头条对比混了环境变量**：自家 agent 用原生 BIM 工具，Claude Code 和 Codex 只能写 three.js。这测的是工具，不只是模型。
- **统计弱**：1 次运行、1 票评审、n=20、in-sample 相关性。
- **可能刷 checker**：agent 能调用审稿人读的同一套自动检查。

---

## 3. ChiPBench（MIRA Lab, USTC；NeurIPS 2025 D&B）

### 核心论点
- AI placer 一直用 proxy 指标（MacroHPWL、HPWL、congestion）评测，但这些和最终的 PPA 相关性很弱。
- 一旦跑完整流程看真实结果，OpenROAD 自带的 Hier-RTLMP 在 timing 上胜过所有 AI placer。

### 数据
- 20 个设计，全部基于 NanGate45，规模 27K–427K 个 cell。
- 放在 HuggingFace，约 2.68 GB。
- 每个实例包含：`pre_place.def`、`macro_placed.def`、`lef/`、`lib/`、`<case>.v`、`constraint.sdc`。

### 接口：纯文件契约
```
python3 benchmarking/benchmarking.py --mode={macro|global|mixedsize} \
   --config_setting=flow/designs/nangate45/<design>/config.mk \
   --def_path=<placed.def> --evaluate_name=<run_name>
```
- 三种 mode 分别把提交的 DEF 注入流程中对应阶段的 ODB，然后用 `make` 跑剩下的流程。
- 流程：tapcell → PDN → global place → resize → detail place → CTS → global route → detail route → final report。

### 指标提取
✅ `benchmarking/getMetric.py` 用正则和 JSON 从日志里抠数：
- HPWL 来自 `DPL-0022` 日志行。
- congestion 来自 `GRT-0053` 表格。
- power、WNS、TNS、NVP、area 来自 `6_report.json` 里的 `finish__*` 字段。
- 少一个文件就直接抛出 "flow is not complete"。

### 问题（"把重型专业工具链当 grader"的反面教材）
- **grader 会悄悄"修复"提交物**：
  - ✅ `pre_macro.py` 把 macro 的 y 坐标硬编码 snap 到 280 网格。
  - legalization 允许位移一路放大到 10⁶。
  - detail route 被截断到 1–4 次迭代。
  - 结果是：分数有一部分在测 grader 的修复能力。
- **不 hermetic**：
  - 镜像在个人 Docker Hub 账号下，repo 里没有 Dockerfile。
  - repo 里的数据和 HF 上的副本已经不一致。
- **聚合代码不在 repo 里**：论文先除以 baseline 再取算术平均；baseline 的 TNS 接近 0 时，这个比值会爆炸。
- **没有 seed，没有重复运行**；baseline 本身也没走同一条 harness 路径。
- **单次评测很重**：13 分钟到约 74 小时，内存 0.5–35 GB；issue 里有跑到 48 GB 被 OOM 杀掉的。

---

## 4. 附：Harbor 任务格式（Nomic AEC-Bench 在用）✅

```
tasks/<category>/<task>/
  instruction.md          # 给 agent 的指令
  task.toml               # metadata；verifier/agent timeout；cpus、memory_mb、allow_internet
  environment/Dockerfile  # 沙箱环境
  tests/test.sh           # verifier，把结果写到 /logs/verifier/reward.json
  (solution/solve.sh)     # 可选 oracle
```

- 用 `harbor trials start` 跑单个任务，用 `harbor jobs start` 跑批量。
- 现成的 agent adapter 有 Claude Code、Codex 等，不用自己写。
- **反面细节**：Nomic 的 `gt.json`（答案）就放在公开的任务文件夹里，`allow_internet = true`，`test.sh` 用 `grep` 判分。这又是 ALE 那类问题。

---

## 5. 横向结论

### 值得抄的
1. **评原生成果物，用领域自己的工具评**：KiCad DRC、OpenROAD 流程、几何检查。不评 agent 怎么描述自己的成果。
2. **分层评分**：
   - gate：成果物存在、合法、能被领域工具打开。
   - 确定性检查：每条带出处，记录 measured 和 expected。
   - 真实结果指标：仿真或分析的输出。
   - LLM judge 只管主观质量，并且不能是唯一的评分路径。
3. **proxy 指标和真实结果并排报告**：benchmark 本身就会产出"proxy 骗人"的证据（ChiPBench 的核心贡献）。
4. **reference 在 agent 进程确认退出之后才挂载**；grader 在 agent 写不到的地方跑。
5. **Honesty check**：比对 agent 的自述和实际成果物，有捏造就封顶。
6. **溯源**：任务文件夹 hash、镜像 digest、统一的 trajectory schema、append-only 事件日志、发布后冻结的 results 文件夹。
7. **每个任务配正控和负控**：oracle 解必须拿满分，空提交或朴素提交必须接近 0。这些放进 CI。
8. **LLM judge**：给它提取好的测量数据，不能只给渲染图；允许它回答 "not assessed"；在 held-out 任务上用 ≥2 名专家校准，并报告专家之间的一致性上限。

### 必须避开的
1. 答案或 grader 出现在 agent 能拿到的地方（公开 repo、沙箱、可以联网下载）。
2. 约束只写在 prompt 里：断网、closed-book 必须在 infra 层面强制执行。
3. 1 次运行 + 不固定的分母 + 跨版本改题，导致结果不可比。
4. grader 偷偷修复提交物，导致分数测的是 grader。
5. 不同系统拿到的工具或动作空间不一样，却放在同一张表里比较。
6. 聚合方式对 baseline 敏感（mean-of-ratios），而且聚合代码不在 repo 里。
7. 依赖商业授权的 GUI 软件，外部的人无法复现。

---

## 6. 我们 benchmark 的 infra 骨架（领域无关草案，待领域确定后细化）

### 任务文件夹（兼容 Harbor）
```
tasks/<domain>/<task_id>/
  instruction.md          # agent 唯一的文字输入
  task.toml               # id、version、tier、tags、author、timeouts、resources、network policy
  environment/Dockerfile  # 版本锁定的领域工具链
  input/                  # agent 可见的素材
  solution/               # oracle：CI 里必须拿满分
  grader/                 # 不进 agent 沙箱；私有任务的 grader 不进公开 repo
  reference/              # 金标准；只在 agent 退出后挂载
```

### 运行流水线（ALE 式）
provision → stage input → agent（限时、egress allowlist）→ 确认退出 → 对 output 做快照并 hash → 在**独立容器**里挂载 reference 和 grader → grade → collect

### 评分栈
| 层 | 内容 | 结果 |
|---|---|---|
| G0 gate | 成果物存在、格式合法、领域工具能打开 | 不过就整题 0 分 |
| G1 确定性检查 | 几何、规则、约束；每条带出处和 measured/expected | 每条 pass/fail |
| G2 结果指标 | 领域仿真或分析（真实结果）+ 对应的 proxy 指标 | 连续值，并排报告 |
| G3 Rubric judge | 只评主观质量；输入提取好的测量数据 + 渲染图；可以答 not assessed | 校准后的分数 |
| Honesty | agent 的最终自述 vs 成果物 | 有捏造则封顶 |

### 结果状态
`completed` / `agent_timeout` / `agent_error` / `grader_error` (null) / `infra_error`（自动重试）

- 分母固定为"全部任务 × k 次运行"。
- agent 自己的失败记 0 分，grader 的故障不算到 agent 头上。

### 统计
- k ≥ 3 次运行，给 bootstrap 置信区间。
- 聚合用 rank 或几何平均，不用 mean-of-ratios。
- 同时报告 cost、time、tokens。

### 防作弊
- canary 字符串。
- 私有 split 至少占一半，公开 split 只当 dev set。
- egress allowlist 在网络层强制执行。
- grader 在 agent 不可写的位置运行。

### 版本
- task_id 永不复用，改题就发新 ID。
- 每次 release 有一份 manifest：任务 hash + 镜像 digest。
- results 文件夹发布后冻结。

### 框架选择（取决于环境形态）
- **headless**：文件进、文件出，领域工具有 CLI 或 Python API，例如 IfcOpenShell、OpenROAD、FreeCAD、Rhino.Compute、EnergyPlus。→ 直接用 **Harbor 格式**，所有 agent adapter 都是现成的，只自建评分栈和报告层。**推荐先走这条。**
- **必须用 GUI 专业软件**：→ ALE / cua-bench 那套 VM + computer-use，重很多，还有授权问题。
- **评算法不评 agent**：→ ChiPBench 式的文件契约 + CLI 评测器，不需要 agent harness。
