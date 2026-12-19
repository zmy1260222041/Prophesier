<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-zh-dark.svg">
    <img alt="Prophesier：让人类认知速度对齐 AI" src=".github/assets/banner-zh-light.svg" width="760">
  </picture>
</p>

<p align="center">
  <strong>你不稳的概念讲透，新概念一句带过，已经证明会了的直接跳过。</strong>
</p>

<p align="center">
  <a href="#30-秒上手">上手</a> ·
  <a href="#装进你用的-ai-助手">安装</a> ·
  <a href="#工作原理">工作原理</a> ·
  <a href="ARCHITECTURE.md">架构文档（英文）</a> ·
  <a href="README.md">English</a>
</p>

<p align="center">
  <img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="无第三方依赖" src="https://img.shields.io/badge/%E4%BE%9D%E8%B5%96-%E6%97%A0-2ea44f">
  <img alt="状态存在本地 SQLite 文件里" src="https://img.shields.io/badge/%E7%8A%B6%E6%80%81-%E6%9C%AC%E5%9C%B0%20SQLite-003B57?logo=sqlite&logoColor=white">
  <img alt="支持 Claude Code 和 Antigravity 的钩子" src="https://img.shields.io/badge/%E9%92%A9%E5%AD%90-Claude%20Code%20%7C%20Antigravity-7048e8">
  <img alt="MIT 许可证" src="https://img.shields.io/badge/%E8%AE%B8%E5%8F%AF%E8%AF%81-MIT-blue">
</p>

Prophesier 在本地记一份小账：你**展示过**自己懂哪些概念。AI 助手每次动笔之前，钩子先告诉模型，你这条消息里的每个概念该讲多深：
你会的跳过，上次卡住的从头讲，其余的用一句白话带过。它判断错了，你回一个字母就能纠正。

大多数 AI 导师决定的是**下一节课学什么**。Prophesier 决定的是**一次回答里每个前置概念讲多细**，而且就发生在你本来就在用的对话里：
Claude Code、Antigravity，或者任何能跑 shell 命令的智能体。

- **按概念定深浅，每条消息重新定。** 三个档位 `当已知`、`一句带过`、`展开`，逐个概念按你展示过的表现来定。
- **看证据，不看自报。** 只有独立、答对的解释或应用才算会了；说「懂了」、有提示才答对，都不算。会了的概念按 FSRS-6 形状的曲线慢慢淡去，到期再拿出来复查。
- **一个字母纠错。** 每次回复末尾用字母列出它当作你已知的概念。回「A 不懂」，从下一份清单起 A 就从头讲。
- **本地运行，不装依赖。** 只用 Python 标准库和你家目录里的一个 SQLite 文件。不联网、没有遥测、没有后台进程。
- **从不挡路。** 钩子从不拦消息；哪里不对，`doctor` 会告诉你，并给出修法。

> [!NOTE]
> **实验性的轻量中间件，同时是一份参考架构：让 AI 的讲解跟着「你对每个概念懂不懂」走。**
> 这里描述的行为由大约 290 个测试固定下来，但它对真实学习效果和对话效率的影响**还没有被测量过**。请把它看作经过测试的设计，而不是一个已被验证的结果。

## 一轮对话里发生什么

你问：*「残差连接和 softmax 在 Transformer 里怎么配合」*。你之前独立答对过一道 softmax 题，在残差连接上只答对了一半。
模型动笔之前，钩子先递给它一份清单，给消息里的每个概念定档：

| 消息里的概念 | 档位 | 依据 |
| --- | --- | --- |
| 残差连接 | **展开** | 你上次只答对一部分：算出了 x + F(x) = [1.1, 1.8]，但说不清为什么梯度更容易传回去 |
| Softmax | **当已知**，字母 A | 你最近独立答对过 |

<details>
<summary>清单原文：<code>examples/quickstart.py</code> 实际打印的内容（写给模型看的；演示数据是英文的）</summary>

```text
学习状态清单（learning_state.py brief）
消息里提到的概念：
展开：A residual connection adds a sublayer's input back to its output（residual-connection）——上次部分对：Got x + F(x) = [1.1, 1.8] but could not…
A 当已知：Softmax turns scores into probabilities that sum to 1（softmax-normalize）——12-01 独立答对
```

</details>

三个档位（清单和规则里用的就是这几个词）：

| 档位 | 什么时候 | 模型被要求怎么做 |
| --- | --- | --- |
| `当已知` | 你最近独立答对过 | 当作已知，不解释；回复末尾带字母列出来 |
| `一句带过` | 没有记录，或只有弱证据（自报懂了、有提示才答对、验证已过期） | 用一句白话说清，继续往下讲 |
| `展开` | 你最近一次的证据是负面的，或你说过没懂 | 从头讲：要解决的问题、卡点、机制、一个算得出来的例子 |

它想带来的变化（为了说明设计意图而**手写的示意，不是录下来的模型输出**）：

| | 没有清单 | 有上面的清单 |
| --- | --- | --- |
| Softmax | 又讲一整段 | 当作已知，只说「注意力权重（softmax）」 |
| 残差连接 | 一句话带过 | 重点讲：问题（深层网络）、卡点（带数字）、机制、算例 |
| 回复末尾 | 无 | `本轮当作已知：A Softmax。哪个不懂回字母。` |
| 你回「A 不懂」 | 模型道歉、重讲，然后忘掉 | `feedback A` 写入记录：**下一份**清单里 softmax 就是 `展开` |

## 30 秒上手

```bash
git clone https://github.com/zmy1260222041/Prophesier.git && cd Prophesier
python3 examples/quickstart.py
```

只需要 Python 3.9 或更新的版本，不用 `pip install` 任何东西。它在一个**空的临时数据库**上用大约一秒跑完整个循环，不碰任何别的东西：
建一张带概念的主题图，记一条答对和一条答得不完整的作答，展示上面那份清单，用一个字母的回复把 softmax 翻成 `展开`，最后打印计数。
脚本会自检，行为一旦偏离就以非零状态退出。（加 `--keep` 会留下临时数据库，方便你自己翻看。）

## 装进你用的 AI 助手

```bash
# Claude Code：钩子 + 规则文件（教模型怎么用清单、怎么把新证据写回去）
python3 scripts/hook.py install ~/path/to/workspace --with-rules

# Antigravity：整个工作区常开……
python3 scripts/antigravity_hook.py install ~/path/to/workspace
# ……或者按对话启用：在想用的对话里说「启用学习清单」
python3 scripts/antigravity_hook.py install ~/path/to/workspace --on-demand

# 其他智能体（Cursor、Codex 等）：打印填好本机路径的通用规则
python3 scripts/hook.py rules >> ~/path/to/workspace/AGENTS.md

# 撤销：分别对应 Claude Code 和 Antigravity
python3 scripts/hook.py remove ~/path/to/workspace
python3 scripts/antigravity_hook.py remove ~/path/to/workspace
```

所有改动只作用于你指定的那一个工作区。`--with-rules` 写入 `.claude/rules/dialogue-learning.md`；你的 `CLAUDE.md` 不会被碰，
已有的不同规则文件会先备份，`remove` 只在该文件没被改过时才删它。务必装上规则文件：模型靠它才会把证据写回去，它比任何别的设置都重要
（见[下一个问题](#从空数据库开始开箱即用吗)）。

Claude Code 这边，`install` 还会装上回合结束检查（Stop 钩子）：讲解的一轮结束时缺了「本轮当作已知」那一行，或者你答了检查题、这一轮却没调
`observe`，它就把这一轮拦一次，让模型补上。

模型头几次运行 `learning_state.py` 命令时，Claude Code 会请你授权；`install --with-rules` 会打印一条可以加进去的允许规则，加了就不再询问。

## 建议的思考强度

**学习类对话用 `medium` 档，不要开 `max`。** `medium` 是 Claude Code 给 Claude Opus 5.5、Sonnet 5.5、Haiku 5.5 和 Fable 5.2
的默认档（2026 年 12 月），用这几个模型时不改设置就行。

```bash
claude --effort medium      # 只对这一次会话生效
```

在会话里输入 `/effort medium` 效果相同，Claude Code 会为这个模型记住它。环境变量 `CLAUDE_CODE_EFFORT_LEVEL` 的优先级比这两种都高。
各模型有哪些档位、默认是哪一档，见 [Claude Code 文档](https://code.claude.com/docs/en/model-config#adjust-effort-level)。

规则文件给模型的每一轮讲解定了一套流程：读清单，先写第一段，再运行 `graph`、`ask` 或 `observe`。思考强度开得高，模型很可能在动笔之前
反复斟酌这套流程，第一句话就来得晚。这是从下面几轮推断出来的，没有哪个测试单独验证过。

这条建议背后的证据不多，请当作起点：

| 思考强度 | 观察到什么 | 出处 |
| --- | --- | --- |
| `medium` | 第一句话的等待中位数 19 秒（最长 29 秒），整轮用时中位数 47 秒，74 项脚本化的行为检查通过 67 项 | 2026-12-19 的 23 轮脚本化对话：Opus 5.5，Claude Code 2.1.347，装了钩子 |
| `medium` | 有一轮在写出第一句话之前想了 6.5 分钟 | 同一套设置下 26 轮里的 1 轮（算上一次 3 轮的试跑） |
| `max` | 一句话的提问（求确认某个复杂度大约是 2 log n）先想了 2.5 分钟、约 22,000 个输出 token，接着是工具调用，第一句话在 8 分钟后才出现 | 作者自己使用时的一轮：Opus 5.5，一个很长的会话的后段 |

- 这些脚本化对话跑的是开发版（本仓库从它同步而来），它的规则文件比这里附带的短。
- `low`、`high`、`xhigh` 没有测过，也没有在同一批对话上对比过任何两档。Claude Code 文档自己说 `max` 容易想得过多。
- Antigravity 和其他宿主上什么都没测。从宿主的默认设置开始。
- 这些数字说的是装了规则文件之后要等多久，说明不了这个工具是否帮你学得更好。

## 确认它在工作

```bash
python3 scripts/hook.py status ~/path/to/workspace            # 两个钩子、规则文件、数据库
python3 scripts/hook.py doctor ~/path/to/workspace            # 全面检查并把两个钩子各试跑一次，每个问题附修法
python3 scripts/antigravity_hook.py doctor ~/path/to/workspace   # Antigravity 版
python3 learning_state.py brief --prompt "softmax 是什么"        # 这条消息会得到什么清单
python3 learning_state.py measure                             # 注入了几次、当作已知几个、被纠正几次
```

钩子从不拦消息，所以它出错时一声不吭，对话里只是没有清单。`doctor` 负责把这种问题找出来：它检查 Python、SQLite 和数据库，
再像宿主那样把登记的钩子各跑一次（清单钩子对着一个临时数据库，回合结束检查对着一份人造的会话记录），每个问题都打印修法（有问题时退出码为 1）。

<details>
<summary>示例：<code>doctor</code> 查出「装钩子的那个 Python 已经卸掉了」（工具的输出是英文，路径做了缩短）</summary>

```text
$ python3 scripts/hook.py doctor ~/path/to/workspace
Python (/opt/miniconda3/bin/python3)
  ok       Python 3.13.13 with SQLite 3.51.2
State database
  ok       ~/.local/share/dialogue-learning/state.sqlite3: 0 topics, 10 concepts, 0 briefs logged; integrity check passed
Claude Code brief hook (~/path/to/workspace/.claude/settings.local.json)
  PROBLEM  /usr/local/bin/python3.11 ~/Prophesier/hooks/claude_prompt_brief.py || true: its Python no longer exists: /usr/local/bin/python3.11. Fix: python3 ~/Prophesier/scripts/hook.py install ~/path/to/workspace
  ok       ~/path/to/workspace/.claude/rules/dialogue-learning.md: installed and up to date
Claude Code end-of-turn check (Stop hook)
  PROBLEM  /usr/local/bin/python3.11 ~/Prophesier/hooks/claude_stop_check.py || true: its Python no longer exists: /usr/local/bin/python3.11. Fix: python3 ~/Prophesier/scripts/hook.py install ~/path/to/workspace

2 problem(s) found; each PROBLEM line says how to fix it.
```

</details>

重新运行 `install` 永远是安全的：挪过位置的仓库或别的 Python 留下的旧条目会被替换，不会再多一条。

刚装好时，`brief` 和 `measure` 会回答 `database does not exist`：这是正常的，因为还没有写过任何东西，而库里有内容之前钩子一直静默。
想先亲眼看看钩子本身在工作，可以把它指向一个装了演示概念的临时数据库：

```bash
DIALOGUE_LEARNING_DB=/tmp/demo.sqlite3 python3 learning_state.py concepts add --input examples/demo_concepts.json
echo '{"prompt": "what is softmax"}' | DIALOGUE_LEARNING_DB=/tmp/demo.sqlite3 python3 hooks/claude_prompt_brief.py
```

## 工作原理

```mermaid
flowchart LR
    A["你发消息"] --> B["钩子：生成清单（只读）"]
    B --> C["模型读清单，按档讲解，<br/>末尾写：本轮当作已知 A ..."]
    C --> D["你回「A 不懂」<br/>或回答检查题"]
    D --> E["feedback / observe 写入证据"]
    E --> F[("SQLite 状态库")]
    F --> B
    C -.->|"graph / ask（第一段之后）"| F
```

证据规则一段话：只有*独立、答对*的解释、应用或迁移才能让节点成为 `verified`；「懂了」或有提示才答对只算弱证据。
`verified` 的节点按 FSRS-6 形状的曲线衰减，到期变成 `review_due`。答错只怪这个节点的*主概念*。你的反馈也是证据，以最近的一条为准。
细节、数据模型、各平台的钩子协议，以及一份诚实的局限清单，都在 **[ARCHITECTURE.md](ARCHITECTURE.md)**（英文）。

## 从空数据库开始，开箱即用吗？

**机制：是。个性化：要靠积累，而且取决于模型肯不肯配合。**

- **不用准备任何东西。** 没有种子数据、没有迁移、没有后台进程。第一条写命令会建库；在库建好之前钩子一律静默（不报错、不拦消息）。
  `python3 examples/quickstart.py` 和测试套件都是从空文件跑完整个循环的。
- **第一轮是空的，这是设计如此。** 你的第一个学习问题没有任何东西可注入，模型照常回答。接着**规则文件要求模型写回**：
  登记这个主题的前置依赖图和概念（`graph`，别名用*你自己的说法*）、出一到三道检查题（`ask`）、记下你的表现（`observe`）。
  大约从你第二、三次学习对话起，清单里才开始有真实的证据。
- **这个写回是最薄弱的一环。** 没有任何组件会自己填库：如果模型不照规则文件做，库就一直是空的，所有概念都停在「一句带过」的默认档。
  这不会出错，但也等于没用。不同模型遵守得有多可靠，需要你自己观察，本仓库保证不了。务必装上规则文件（`--with-rules`），它比任何别的设置都重要。
- **你还应该知道的限制。** 检索是字面匹配：消息里出现某个别名，才找得到对应概念。你的作答对不对由模型判断，没有任何东西复核这个判断。
  清单现在只有中文档位标记（英文版在路线图上）。再说一遍：没有任何研究表明这样做能让你学得更快。
- **可选的起步包。** `python3 learning_state.py concepts add --input examples/demo_concepts.json` 登记十个通用机器学习概念（中英文别名），
  这样问到它们时第一条消息就能命中（在你还没展示过任何掌握之前，它们只提供一句话的定义）。

## 命令速查

| 命令 | 作用 |
| --- | --- |
| `graph TOPIC --revision N` | 登记或修订一个主题的前置依赖图；`new_concepts` 和节点的 `concepts` 在同一个事务里写入 |
| `ask TOPIC ROUND` | 发检查题之前先登记 1 到 3 道；原样重发你跳过的题，或者再考你已经独立答对、还没到复查时间的节点，都会被拒收（是你明确要求的就加 `--user-requested`） |
| `observe TOPIC EVENT` | 记录用户的表现，状态由程序推出 |
| `feedback A [B ...] --outcome unclear\|verbose` | 一个字母的纠正（也可以写概念 ID） |
| `brief --prompt TEXT [--log]` / `brief --topic TOPIC` | 钩子会注入的清单（只是预览；没有钩子的宿主加 `--log`，像钩子一样记进日志）/ 一个主题里各概念的档位 |
| `show TOPIC [--summary]`、`topics`、`history TOPIC [NODE]` | 查看图、节点状态、下一步该查哪里、待答题 |
| `concepts search\|show\|add\|map\|merge\|import\|export\|strict` | 概念表和「节点到概念」的映射（`strict on` 会让 `graph` 拒绝带有未映射节点的写入：等你的智能体能稳定地写图之后，这是个好护栏） |
| `measure` | 命中率、各档计数、被纠正的次数、每 100 个当作已知的概念里漏讲了几个 |

环境变量：`DIALOGUE_LEARNING_DB`（数据库路径，命令行和各个钩子都认）、`DIALOGUE_LEARNING_BRIEF=0`（临时关掉清单钩子）、
`DIALOGUE_LEARNING_STOP_CHECK=0`（临时关掉回合结束检查）、`DIALOGUE_LEARNING_STATE`（Antigravity 钩子的去重记录）。默认数据库：`~/.local/share/dialogue-learning/state.sqlite3`，放在私有（`0700`）文件夹里。
钩子读取的是*宿主程序*的环境变量，而不是你当前 shell 的：如果要换数据库路径，请在启动宿主的地方设置，或者保持默认，让所有工具指向同一个库。

## 和同类项目比

这是概览，不是排名：其他项目大多更成熟、评测更扎实，有的和本项目互补。它们的信息来自 2026 年 11 月底对代码与文档的核对（未实际运行应用），可能已经过时。细节和注意事项见 [ARCHITECTURE.md 第 7 节](ARCHITECTURE.md#7-comparative-positioning)。

| 项目 | 学习者状态控制什么 | 状态怎么进入模型 | 有没有「能提升学习」的证据 |
| --- | --- | --- | --- |
| **Prophesier** | 一次回答里每个概念讲多细 | 钩子在模型动笔*之前*注入清单 | 没有，只有测试 |
| LearnHarness（Amos Blomqvist，AGPL-3.0） | 单节课内的摸底与推进（知识图只存客观知识，不跨对话评个人掌握度） | 在它自己的桌面开课应用内部 | 没有（其文档注明） |
| DeepTutor（HKUDS，Apache-2.0） | 下一步学什么、掌握度门槛 | 应用内部；外部智能体可通过其附带技能主动拉取记忆 | 模拟学生评测 |
| Tutor MCP（MIT，早期测试版） | 下一个教哪个概念、做什么活动 | 模型调用工具 | 自己写明软件测试证明不了学习效果 |
| The Learning Harness（Ojasvi Yadav，封闭内测） | 按证据清单决定学什么 | 在它自己的应用内部 | 没查到 |

## 仓库结构

```text
learning_state.py            命令行（graph、ask、observe、feedback、brief、show、concepts、measure ……）
learning_mastery.py          节点状态和 FSRS 形状的记忆模型
dialogue_learning/           schema、state、concepts、belief（分档）、brief、backtest、doctor（环境检查）
hooks/                       claude_prompt_brief.py、claude_stop_check.py、antigravity_brief.py
scripts/                     hook.py、antigravity_hook.py（安装器）、conversation_stats.py、rule_violations.py
rules/                       learning-loop.md（通用）、claude-md-snippet.md、antigravity-rule.md
examples/                    quickstart.py、demo_concepts.json
tests/                       unittest 测试套件（不联网、不跳过、不依赖日期）
ARCHITECTURE.md              设计、数据模型、平台协议、局限与路线图（英文）
```

`python3 scripts/conversation_stats.py ~/.claude/projects/<你的项目文件夹> [--since 2026-11-24]` 从 Claude Code 的会话日志里量每一轮回复的篇幅、等待时间和工具调用。
装之前用 `--all-sessions` 记一份基线（默认只统计用过这个工具的会话），之后隔一段时间再量一次对比。
`python3 scripts/rule_violations.py` 用同一批日志数一数，模型漏了几次「本轮当作已知」那一行、你答题之后漏了几次 `observe`（和回合结束检查查的是同两项）。

## 开发

```bash
python3 -m unittest discover -s tests -v      # 不联网、无依赖，20 到 60 秒（取决于 Python 版本）
python3 examples/quickstart.py                # 端到端跑一遍循环，自带自检
```

在 Python 3.9、3.13、3.14（macOS）上测过。钩子命令假定 POSIX shell；Windows 没有测过。

环境要求：Python 3.9 或更新，带 `sqlite3` 模块，所用 SQLite 为 3.24 或更新。不需要数据库服务器：SQLite 是 Python 自带的库，
python.org 安装包、Homebrew 和大多数 Linux 发行版的 Python 都带着够新的版本。缺了什么，每个入口都会说清缺什么、怎么补，
不会直接甩出一段报错栈；`install` 也不会登记一个跑不起来的钩子。

## 隐私

一切都在本地。没有网络访问，没有遥测。数据库是普通 SQLite 文件，里面的证据文字和概念定义都是明文，所以不要让模型把密钥之类的东西写进去。
`briefs` 日志只记命中的别名和分档决定，**从不记录你的消息原文**。`.gitignore` 已排除 `*.sqlite3` 和备份文件。

安装器会把**你这台机器上的绝对路径**（家目录、Python 解释器）写进它在工作区里创建的文件：`.claude/rules/dialogue-learning.md`、`.agents/hooks.json`、
`.agents/rules/...`，以及你把规则追加进去的 `AGENTS.md`。Claude Code 会自动忽略 `settings.local.json`，其余的需要你自己加进 `.gitignore`。
不要把它们提交到公开仓库。

## 许可证

MIT，见 [LICENSE](LICENSE)。
