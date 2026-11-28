# 后端与协议机制

本文档说明 `reader-testing` 内部实现的对话持久化、回放降级机制、CLI 隔离与续接机制、单轮故障处置、结构化输出与文件传输编码，以及多次调用之间的缓存实现。本地开发与测试命令见 [development.md](development.md)。

## 对话存储、回放与降级

受控阅读（`reader.py`）与对话续接（`chat.py`）共用 `scripts/reader_testing/conversation.py` 持久化对话、共用 `scripts/reader_testing/dispatch.py` 发送单轮请求并处理故障恢复。一个对话记录系统指令、接口名、模型名、推理强度与按先后顺序排列的各轮；每轮保存回答正文、思考明文及接口返回的原始数据（`anthropic` 协议含签名思考块或加密 `redacted_thinking` 块的内容块、`openai-responses` 协议含加密推理项的输出项、`gemini-interactions` 协议的 Interaction ID、`antigravity-cli` 的对话 ID 与工具列表，或 `claude-cli` 的会话 ID）。

脚本按协议与位置标识（`conversation.locator`）判定历史助手轮次是否出自当前请求的同一接口：HTTP 接口须 `protocol` 与 `base_url` 均相同；本机各 `antigravity-cli` 接口（如 `agy-gemini` 与 `agy-claude`）调用本机同一个 `agy`，视为同一接口；各 `claude-cli` 接口按 `ssh` 配置值区分，同为未设 `ssh` 的本机配置或 `ssh` 字符串相同的远程配置共用目标主机上的会话记录，视为同一接口（本机与远程，或 `ssh` 字符串不同的配置视为不同接口）。

历史助手轮次上记录两个彼此独立的降级标记：`as_text` 表示原接口已不能原样回放或续接该轮的原始状态，只由原接口自身的签名校验失败或会话失效设置；`drop_thinking` 表示发往 `anthropic` 接口时须移除思考块、仅发正文，只影响 `anthropic` 协议的渲染，不改变其他接口的原样回放状态。每次请求中某一历史助手轮次的实际发送形式，由这两个标记、目标接口与产生该轮的接口是否为同一接口，以及目标协议共同决定：

1. **原样回放或续接原会话**：仅当目标接口与产生该轮的接口为同一接口，且该轮未标记 `as_text` 时使用。发往 `anthropic` 或 `openai-responses` 接口时，脚本原样带回保存的原始输出（含未带签名的 Claude 思考块），由目标服务端自行决定读取范围；发往 `gemini-interactions` 接口时，脚本从同一接口最近一个未标记 `as_text` 的 Interaction 续接，仅将该 Interaction 之后的各轮作为输入步骤发出；发往 CLI 接口时，脚本续接同一接口最近一次未标记 `as_text` 回答所在的会话，并将该回答之后由其他接口产生的轮次写入本轮消息开头的 `<history>` 标签内。
2. **无签名或文本形式发送**：跨接口发送历史助手轮次，或同一接口的历史助手轮次已标记 `as_text` 时使用；但当前请求发往 `anthropic` 接口且该轮已标记 `drop_thinking` 时除外，改按第 3 种形式处理。跨接口发送本身不改变该轮原有的 `as_text` 标记；此后若发回原接口，仍可按第 1 种形式发送。采用本形式时，发往 `anthropic` 接口发送无签名 `thinking` 块加正文；发往 `gemini-interactions` 接口按无签名 `thought` 步骤加 `model_output` 步骤发出（若同一接口的旧轮次均已标记 `as_text`、已不存在可续接的 Interaction，则不再续接旧 Interaction，改为将该接口此前各轮一并按无签名步骤发出）；发往 `openai-responses` 接口将思考明文包在 `<thinking>` 标签内拼于正文之前；发往 CLI 接口则新建会话、传入系统指令，并将已有历史轮次整理为带标签的文字记录（`<history>`、`<user>`、`<your_response>`，思考明文置于 `<thinking>` 内），其中 `claude-cli` 仍将用户轮次的图片与 PDF 作为内联内容块发送。
3. **删去思考块仅发正文**：仅当当前请求发往 `anthropic` 接口，且该历史助手轮次已标记 `drop_thinking`（此前发往 `anthropic` 时因服务端拒绝无签名 `thinking` 块而设置）时使用，移除思考块，仅发送回答正文。

在会话分叉隔离性上：HTTP 无状态协议（`anthropic`、`openai-responses`）每次重发本地历史，`gemini-interactions` 按不可变的 `previous_interaction_id` 分叉，`claude-cli` 每次续接以 `--fork-session` 创建不可变新快照，因此复制本地会话文件均可实现独立分叉；`antigravity-cli` 续接时在远端原对话上原地追加，复制本地会话文件后分别续接同一 `conversation_id` 会共享并修改同一远端对话状态，不支持经复制文件独立分叉。

## CLI 后端隔离与执行机制

### `antigravity-cli`（`agy`）

- 脚本仅使用 `agy` 文档中的参数调用非交互模式，不读取其登录凭据；在 Windows 上以 `CREATE_NO_WINDOW` 标志启动，使调用进程没有控制台时不弹出终端窗口。
- 对话的系统指令与工具列表均在创建对话时确定，创建后不可更改：系统指令写入工作目录 `.agents/agents/reader-testing.md` 正文，frontmatter 设 `inheritCustomizations: false` 与 `excludeDefaultComponents: true`，避免加载使用者自身的技能、规则、插件、MCP 服务及内置默认提示词与工具。
- 工具列表在创建对话时统一列入 `view_file`、`finish` 及（接口配置中 `search` 未设为 `false` 时的）`search_web`，使同一会话在受控阅读与 `chat` 之间续接时持续复用同一远端对话与缓存。若续接的旧对话创建时缺少本轮所需工具，脚本直接报错退出。在无需 JSON Schema 的轮次中若模型仍调用 `finish`，脚本自动从回答中移除 `agy` 作为正文输出的那段 JSON 参数。
- 由于 `agy` 输入只接受文本，脚本每轮在系统临时目录下新建工作目录，将本轮二进制文件复制到该目录并在消息中提供绝对路径，由模型通过 `view_file` 打开。因 `agy` 会将工作目录所在的整个 git 仓库当作工作区，当工作目录位于 git 仓库内时脚本直接报错退出。

### `claude-cli`（`claude`）

- 脚本以 `--safe-mode --disable-slash-commands --strict-mcp-config` 启动 `claude`，避免加载目标主机上的 `CLAUDE.md`、技能、插件、钩子与 MCP 服务（不影响 OAuth 登录态），并传入 `--permission-mode dontAsk`，使未允许的工具调用在非交互运行中直接被拒绝而不会阻塞。
- 系统指令在首轮经 `--system-prompt-file` 传入并由默认启用的 `--system-prompt-snapshot` 固化；续接时以 `--resume <旧 ID> --fork-session --session-id <新 UUID>` 分叉，使中途失败的调用不会将本轮消息重复写入旧会话，且每条保存的轮次对应不可变快照；每轮按是否需要联网搜索切换 `--tools`（需搜索且 `search` 未设为 `false` 时启用 `WebSearch` 与 `WebFetch`，否则禁用全部内置工具）。
- 每次调用均在专用目录中运行：Windows 本机为 `%LOCALAPPDATA%/reader-testing/claude`，POSIX 本机与远程主机为 `${XDG_CACHE_HOME:-~/.cache}/reader-testing/claude`；运行前核查该目录不位于任何 git 仓库内。
- 经 SSH 运行时，远程主机以 `sh` 执行一段固定的纯 ASCII 引导脚本，本机脚本将 `claude` 参数、系统指令与 `stream-json` 用户消息分三行经标准输入传给引导脚本；这些内容不出现在命令行上，因此本机为 Windows 时不受命令行长度上限限制，也不受远程登录 shell 引号解析差异的影响。

## 单轮调用生命周期与故障处置

经三家官方 SDK 发起的 HTTP 请求均以流式发送（避免中转站网关在长思考期间因无字节传输而断开连接）；发往 `gemini-interactions` 接口时以后台模式（`background: true`、`store: true`）创建 Interaction，超出单次请求生成上限时由 Google 在服务端继续生成（模型思考期间服务端每隔数秒仍发送字节，正常连接不会因 120 秒无字节而断开）；`anthropic` 接口在服务端联网搜索返回 `pause_turn` 时，脚本将已生成内容追加为助手消息继续请求，至多续传 5 次（连续 6 次仍暂停则报错退出）。

单轮调用未正常返回完整回答时，按远端是否已记录本轮请求及错误性质分别处理：

1. **续读既有服务端后台生成（不重发创建请求）**：`gemini-interactions` 请求已收到 `interaction.created`（后台生成已在服务端建立）后，若连接中断、流在结束事件前中断或连续 120 秒未收到字节，脚本按最近收到的 `event_id` 另开连接继续读取，并跳过服务端重放的无 ID 事件；连接未读到新事件时按从 10 秒起逐次加倍的间隔等待再连，连续 6 次无新事件或续读请求本身返回不可重试状态码时报错退出并输出 Interaction ID。
2. **更新降级标记后立即重发**：回放数据校验失败或待续接会话已不存在时，脚本在内存中更新受影响轮次的降级标记并立即重发（本轮回答成功后随对话记录一并写入磁盘）；若报错范围已无可继续降级的轮次，则不再重发并报错退出。各接口触发条件与降级范围如下：
   - `anthropic` 接口因思考签名校验失败或服务端拒绝无签名 `thinking` 块返回 400：以报错信息指向的历史助手轮次及之后的各助手轮次为处理范围（无法定位序号时为全部历史助手轮次）。若处理范围内仍存在同接口、尚未标记 `as_text` 且含有带签名思考块或 `redacted_thinking` 块的助手轮次，先对其标记 `as_text`；若已无此类轮次，则将处理范围内仍带有思考明文的各助手轮次（不论原属哪个接口）标记 `drop_thinking`，并仅对其中同属该 `anthropic` 接口的轮次标记 `as_text`（不破坏跨接口轮次的原有回放状态）；
   - `openai-responses` 接口返回 `invalid_encrypted_content` 400：将报错指出的轮次（未指明时为同接口的全部历史助手轮次）标记 `as_text`；
   - `gemini-interactions` 接口返回思维签名 400 或所续接 Interaction 返回 404：将同接口的全部历史助手轮次标记 `as_text`；
   - `antigravity-cli` 在 `init` 事件中发现返回的对话 ID 与待续接 ID 不同，或 `claude-cli` 报未找到待续接会话：将同接口此前各轮标记 `as_text`，并在新会话中重发。
3. **指数退避重发（间隔从 10 秒起逐次加倍，至多 5 次，仍失败则报错退出）**：HTTP 接口（含 `gemini-interactions` 尚未收到 `interaction.created` 的阶段）遇到连接中断、流在结束事件前中断、网关返回 408 / 429 / 5xx，或 Gemini 后台 Interaction 以 `failed` / `cancelled` / 流内错误结束，或回答已结束但无正文（下述第 4 路因搜索工具调用结束的情形除外）；`antigravity-cli` 在接收本轮消息前遇到启动账号联网检查失败（`Eligibility check failed`，此时对话未变），或已接收本轮消息（已出现 `user_input` 步骤）后运行失败（新建对话则另建对话重发，续接对话则在同一对话中重发，对话内会留下重复的本轮消息）；`claude-cli` 在出现 `init` 事件后、出现 `result` 事件前子进程退出或 SSH 断开，或 `result` 事件报错且错误类别为 `overloaded`、`server_error` 或上游 API 状态码为 408 / 5xx（不含 429）。
4. **立即终止（不重发，失败轮次不写入对话记录）**：CLI 工作目录位于 git 仓库内；本机未找到 CLI 或 `ssh` 命令，或远程主机未找到 CLI 命令（返回退出码 127）；其余不可重试 HTTP 错误；中转站未在服务端执行联网搜索而将其作为待客户端执行的工具调用返回，或请求未提供搜索工具而 Gemini 发起搜索调用导致回答无正文结束；回答在输出上限处中断（多半是模型思考占满输出上限，脚本提示调低推理强度）；回答非合法 JSON 或与 JSON Schema 不符；Claude 安全分类器拒答或 GPT 拒答；`antigravity-cli` 接收本轮消息前的其余错误；以及 `claude-cli` 出现 `init` 事件前的其余错误（SSH 连接失败、远程引导脚本失败）与 `result` 事件中的速率或额度限制（若 `rate_limit_event` 事件含重置时间则一并输出）及其他错误。

## 结构化输出、搜索工具声明与文件传输编码

- **JSON Schema 约束**：受控阅读在每一轮请求中都附上回答的 JSON Schema，由接口在生成时约束输出格式：`anthropic` 使用 `output_config.format`，`openai-responses` 使用 `text.format`，`gemini-interactions` 使用 `response_format`，`antigravity-cli` 由模型调用 `finish` 工具提交符合 Schema 的回答，`claude-cli` 传入 `--json-schema` 并读取结果事件中的 `structured_output`。收到回答后，调度层再使用 `schema.py` 本地复核。
- **搜索工具声明差异**：对 `search` 未设为 `false` 的接口，`openai-responses`、`gemini-interactions` 与 `claude-cli` 仅在需要联网搜索的轮次声明或启用搜索工具（Gemini 另声明 `url_context`），受控阅读各轮不声明，以避免部分中转站在 Responses API 请求中声明工具时丢弃 `text.format`。两处例外：`anthropic` 在每一轮都声明搜索工具，并在无需联网搜索的轮次通过 `tool_choice` 禁止调用，以保持同一对话内的工具列表不变、避免此前的思考块因工具列表变化而失效；`antigravity-cli` 的工具列表在创建对话时固定，且在保持隔离（`inheritCustomizations: false`）的前提下无按轮禁用 `search_web` 的机制，因此建对话时统一列入 `view_file`、`search_web`（`search` 未设为 `false` 时）与 `finish` 以全程复用缓存。
- **文件快照与传输编码**：`read` 的非文本单元与 `chat` 的附件会先复制为固定副本保存（`read` 存于输出目录的 `files/`，`chat` 存于会话文件同目录的 `attachments/`），保留原文件名并确保多轮回放时读取的字节与首次发送一致。无论扩展名是什么，内容能按 UTF-8 解码的文件（含 SVG 等以文本保存的图片）一律作为消息文本发送；不能按 UTF-8 解码的文件按扩展名判断 MIME 类型，图片、音频、视频与 PDF 按各接口规定的内容块内联发送，其他类型作为文档块内联发送（`anthropic` 与 `claude-cli` 仅接受图片与 PDF，其中 `claude-cli` 将其作为 Anthropic 内容块内联写入经标准输入发送的 `stream-json` 消息；`antigravity-cli` 将其复制到该轮临时工作目录由模型通过 `view_file` 打开）。`chat` 保存回复前还会并发解析回复正文与引用中的 Google 短期跳转链接，并在文末按首次引用编号列出网页来源。

## 多次调用之间的缓存

- **Anthropic 显式断点**：`reader.py` 与 `chat.py` 按配置文件中当前接口的 `cache_ttl`（`5m` 或 `1h`；未设置则不设断点）设置 `cache_control` 断点。多轮对话的每一轮在最后一条用户消息末尾设一个断点，供下一轮读取缓存；受控阅读单次运行的最后一轮虽可能由调用方随后经 `chat` 续接，但并非每次运行都会续接，为避免无后续调用时浪费写入缓存的额外费用，受控阅读末轮默认不设断点。笔记模式每读一个单元是一次独立调用，断点设在各步共用的前缀（人设与阅读说明）之后。Anthropic 单次请求至多接受四个断点，超出时脚本仅保留最后四个。