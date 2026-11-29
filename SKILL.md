---
name: reader-testing
description: 本技能通过隔离上下文与受控信息呈现模拟目标读者的阅读体验，在向人类或特定模型读者交付材料前检验可理解性、排查歧义并收集受众反应：支持切分材料、按通读/递增/笔记模式执行受控阅读、汇总供核对的读者回答，以及在保留读者会话的基础上续接追问、讨论与引入审校规则。
license: AGPL-3.0-or-later
---

# reader-testing

受控阅读按 `split`、`read`、`report` 与 `chat` 的顺序执行。执行受控阅读前先读 [references/reader-testing.md](references/reader-testing.md)；配置或排查接口时读 [references/configuration.md](references/configuration.md)；模型选型、评估特定模型意见、补充规则搭配或处理拒答时读 [references/model-notes.md](references/model-notes.md)。

## 隐私与脱敏

通过 `read` 或 `chat` 发往外部模型接口的全部输入（待测材料、人设、`key.json`、消息与附件），须在发送前对未获准发往外部接口的敏感信息做脱敏处理：在不改变模型理解、反应与判定结论的前提下，在全部相关输入中同步删除或一致替换为占位内容，同一原始信息用同一占位符、不同原始信息用不同占位符。若删除与替换均会改变结论，向用户说明受影响内容，由用户决定后续处理方式。

## 命令行参考

所有操作通过 `uv run scripts/cli.py <子命令>` 执行。调用模型的子命令（`read`、`chat`、`check`）共用以下四个参数（各子命令的差异行为见对应表格）：

- `--config PATH`：配置文件路径；默认查找顺序见 [references/configuration.md](references/configuration.md)。
- `--endpoint NAME`：配置文件 `endpoints` 中的接口名称。
- `--model MODEL`：覆盖该接口配置的默认模型。
- `--effort LEVEL`：覆盖该接口配置的推理强度；设为 `default` 时不传思考参数。

### `split` — 切分待测材料

```bash
uv run scripts/cli.py split --out <units.json> <材料路径>
```

| 参数 | 说明 |
| --- | --- |
| `text` | 待切分的材料文件路径（位置参数） |
| `--out OUT` | 必填，输出 `units.json` 文件路径 |

### `read` — 受控阅读

```bash
uv run scripts/cli.py read --units <units.json> --persona <人设|none> [--persona <人设> ...] --mode {whole,incremental,notes} --endpoint <接口名> --out-dir <目录> [--key <key.json>] [--fields [字段 ...]] [--notes-cap N] [--lookback N] [--model <模型>] [--effort <强度>] [--config <路径>]
```

| 参数 | 说明 |
| --- | --- |
| `--units UNITS` | 必填，`split` 生成的 `units.json` 路径 |
| `--persona PERSONA` | 必填，读者人设文件路径；传入多个文件时按顺序拼接为同一位读者的系统指令，不设人设时指定为 `none` |
| `--mode MODE` | 必填，`whole`（通读）、`incremental`（递增）或 `notes`（笔记） |
| `--endpoint ENDPOINT` | 必填，接口名称 |
| `--out-dir OUT_DIR` | 必填，输出目录；保存测试结果 `<模式>-<模型>.json` 与读者会话 `sessions/<模式>-<模型>.json`，同名结果文件已存在时报错退出 |
| `--key KEY` | 可选，预设答案与定向开放题文件 `key.json` 路径 |
| `--fields [FIELDS ...]` | 可选，读者报告字段（字段含义见 [references/reader-testing.md](references/reader-testing.md)）；省略时启用所选模式的全部字段。`whole` 可选 `bindings`、`backrefs`、`outside_knowledge`、`restatement`；`incremental` 与 `notes` 可选 `bindings`、`belief`、`revised`、`expect`、`outside_knowledge`、`restatement`。`whole` 与 `notes` 可传空 `--fields` 仅收集读后问答，`incremental` 至少须选一个逐单元字段 |
| `--notes-cap N` | 仅 `notes` 模式，保留笔记条数上限，默认 5 |
| `--lookback N` | 仅 `notes` 模式，每单元允许申请查阅已读单元数上限，默认 2 |

运行中每完成一步即写入结果文件；结束后终端打印测试结果路径、读者会话路径与 token 用量。遇到 Anthropic 安全分类器拒答时，该轮在结果文件中记为 `refusal` 且不写入会话文件，进程报错退出。

### `report` — 汇总测试结果

```bash
uv run scripts/cli.py report [--key <key.json>] <结果.json> [结果.json ...]
```

| 参数 | 说明 |
| --- | --- |
| `runs` | 一个或多个 `read` 生成的结果 JSON 文件路径（位置参数） |
| `--key KEY` | 可选，预设答案与定向开放题文件 `key.json` 路径 |

### `chat` — 续接读者会话或新建对话

```bash
# 续接已有会话（省略 --persona）
uv run scripts/cli.py chat [--rule <规则> ...] [--endpoint <接口>] [--model <模型>] [--effort <强度>] [--search] [--config <路径>] <会话.json> <消息.md> [附件 ...]

# 新建对话（传 --persona，不设人设传 none）
uv run scripts/cli.py chat --persona <人设|none> [--persona <人设> ...] [--rule <规则> ...] [--endpoint <接口>] [--model <模型>] [--effort <强度>] [--search] [--config <路径>] <会话.json> <消息.md> [附件 ...]
```

| 参数 | 说明 |
| --- | --- |
| `session` | 会话记录 JSON 文件路径（位置参数）；续接时须已存在，新建时须不存在 |
| `message` | 本轮发送的消息正文文件路径（位置参数） |
| `attachments` | 零个或多个附件路径（位置参数）；UTF-8 文件按文本发送，其余按扩展名判断类型 |
| `--persona PERSONA` | 省略表示续接已有会话，传入表示新建对话 |
| `--rule RULE` | 规则文件路径；可传入多个文件，附在当轮消息中并标明自当轮起生效 |
| `--endpoint ENDPOINT` | 可选；续接未指定时沿用原会话接口，新建未指定时取配置首个接口；传入时切换并写入会话记录 |
| `--model MODEL` | 可选；同接口续接未指定时沿用原会话模型，新建或切换 `--endpoint` 且未指定时取目标接口默认模型；传入时切换并写入会话记录 |
| `--effort LEVEL` | 可选；同接口续接未指定时沿用原会话强度，新建或切换 `--endpoint` 且未指定时取目标接口配置强度；传入时更新并写入会话记录 |
| `--search` | 可选，启用本轮联网搜索；配置中 `search` 为 `false` 的接口始终不启用 |

每轮回复另存至同目录的 `<会话名>.reply.<轮次>.md`（`<轮次>` 为会话内模型回复总序号），终端打印保存路径与 token 用量。遇到安全分类器拒答时，该轮不写入会话文件，进程报错退出。

### `check` — 检查配置与连通性

```bash
uv run scripts/cli.py check [--config <路径>] [--endpoint <接口名> [--model <模型>] [--effort <强度>]]
```

| 参数 | 说明 |
| --- | --- |
| `--endpoint NAME` | 可选；省略时仅校验配置结构并列出全部接口的本地前置条件，不发送网络请求；指定时向该接口发送单轮探测请求验证连通性 |
| `--model MODEL` | 仅与 `--endpoint` 同用，临时覆盖默认模型 |
| `--effort LEVEL` | 仅与 `--endpoint` 同用，临时覆盖推理强度 |

## 会话续接规范

- **文件与状态边界**：`report` 读取 `read` 的测试结果文件，`chat` 读取并追加 `read` 的读者会话文件，两者无先后依赖，`chat` 不修改测试结果文件。需要从同一读后状态分叉出多条互不干扰的追问时，对 HTTP 接口与 `claude-cli` 会话可先复制一份会话文件再分别续接；`antigravity-cli` 的远端对话原地追加，不支持经复制文件独立分叉。
- **附件**：`--persona` 定义外部模型的身份、知识背景、处境、立场与阅读目的；规则文件仅作为背景参考材料而非生效规则时，通过末尾附件位置参数传入。
- **联网搜索建议**：CLI 默认不启用联网搜索，使用 `chat` 时建议默认传入 `--search`。
- **读后续接**：将 `read` 打印的会话路径传给 `chat` 即可在同一阅读上下文中继续对话，用于追问误读成因、提供局部改写试探思路，或在保留原文上下文的 `whole` 与 `incremental` 模式完成后经 `--rule` 引入审校规则（补充规则搭配见 [references/model-notes.md](references/model-notes.md)）；续接试探不能替代独立新读者的正式复测。因原读者人设固定不可改，当原读者身份与 `rules/style.md` 等严格语体审校规则存在角色冲突时，可另用 `--persona none --rule rules/style.md` 发起会话。`notes` 模式的读者会话从读后首轮开始，上下文中不含原文，仅含读者笔记与此后问答。
- **讨论与核实**：消息与附件中一次给出作判断所需的全部材料。追问模拟读者误读成因时，不发送作者辩解去说服读者，以免污染该会话后续追问状态；开展读后评判交流或分歧讨论时，将己方理由发回同一会话继续讨论，直至双方达成一致或分歧所在与双方理由均已阐明，采纳回复中涉及外部文档、法规、数据或引文的断言前按来源或原始出处核实。

## 内置规则

`rules/` 目录提供以下规则文件，供 `chat` 通过 `--rule` 选用：

- `rules/consult.md`：常规征询与分歧讨论规则。
- `rules/style.md`：中文基础写作与审读规则。
- `rules/style-deviations.md`：中文写作补充规则，针对口语替代书面表达、英文直译、谓词义项错配与深层嵌套。
- `rules/style-referents.md`：中文写作补充规则，针对指称、实用文字零形式与代词、依附名词归属及省略条件。
