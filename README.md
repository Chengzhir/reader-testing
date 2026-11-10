# reader-testing

这个技能供 AI 编码助手（Claude Code、Qoder 等支持 Agent Skills 的客户端）使用，包含三项功能：

- 读者测试让其他模型扮演不具备作者背景知识的指定读者，检验这些读者如何理解一段文字，并按预设答案判分。
- 文风审读请另一个模型按 `rules/style.md` 里的写作规则，逐处标出语体与句子组织的问题，并给出替换写法。
- 征询意见把任何需要另一个模型判断的问题交给它评判，并在同一个对话里讨论分歧。联网搜索默认开启，脚本在回复末尾列出引用的来源。

说明见 `SKILL.md`。`rules/style.md` 与 `rules/consult.md`（被征询的模型收到的系统指令）规定了一套具体的写作与讨论偏好，使用者可以按自己的要求修改这两份文件。

## 安装

把整个目录放进客户端的技能目录，例如 `~/.claude/skills/reader-testing` 或 `~/.qoder/skills/reader-testing`。读者测试、文风审读与征询意见的脚本需要 Python 3.15 或更新的版本（脚本读写文件时不指定编码，依赖 3.15 默认启用的 UTF-8 模式），经三家的官方 SDK 调用模型：anthropic、openai 与 google-genai。脚本开头按 PEP 723 声明了依赖，用 `uv run` 运行时 uv 自动准备；不用 uv 时，先执行 `pip install anthropic openai google-genai`。生成 OAuth 凭据的 `google_oauth.py` 另需 Google 的 google-auth-oauthlib，见“配置读者模型”一节。

## 配置读者模型

复制 `reader-testing.example.json` 为 `reader-testing.json`，按自己可用的模型填写。每个读者写一个条目：

- 使用官方接口时，`base_url` 用示例文件里的地址，`api_key` 填在对应平台（Google AI Studio、Claude Console 或 OpenAI Platform）申请的密钥。
- 使用 Google Cloud 的 Agent Platform（原 Vertex AI）时，`base_url` 里的 `your-project-id` 换成自己的项目 ID。Agent Platform 的 Interactions API 只接受 OAuth：`protocol` 填 `gemini-interactions` 时，`credentials_file` 填存放 OAuth 凭据的文件路径，凭据按下一段的步骤生成。
- 使用中转站时，`protocol` 选中转站支持的协议（多数中转站支持 `openai-responses` 或 `anthropic`），`base_url` 填中转站给出的地址，`model` 填中转站上的模型名。
- 所在网络无法访问某个接口时，在该读者的条目里填写 `proxy`。
- 示例文件里 GPT 读者的 `prompt` 是只针对这个模型族的附加要求，原因见 `SKILL.md` 的“配置”一节；换用其他模型时按需修改或删除。

密钥可以直接写在 `api_key`，也可以放在单独的文件里，用 `api_key_file` 指向它。`reader-testing.json` 已列入 `.gitignore`，不要公开或分发这个文件。

生成 Agent Platform 的 OAuth 凭据：

1. 在 Google Cloud 控制台的 Google Auth Platform 里，为同一个项目创建一个“桌面应用”类型的 OAuth 客户端，下载它的 JSON 文件。
2. 应用的发布状态为“测试”时，在“目标对象”里把要用的 Google 账号加为测试用户。
3. 在 `scripts` 目录下运行 `uv run google_oauth.py <读者名> <下载的 JSON 文件>`，uv 按脚本开头的声明装好 google-auth-oauthlib；不用 uv 时，先执行 `pip install google-auth-oauthlib`，再用 `python` 运行。脚本在浏览器里打开授权页面，授权完成后把凭据写进这个读者的 `credentials_file`。几个读者使用同一个凭据文件时，运行一次即可。

发布状态为“测试”时，Google 发出的刷新令牌 7 天后失效，失效以后脚本提示重新运行 `google_oauth.py`。把应用发布为正式状态后重新授权，刷新令牌就没有这个期限。已经装有 gcloud 的，也可以把 `credentials_file` 指向 `gcloud auth application-default login` 写出的文件，两者格式相同。凭据文件里有客户端密钥与刷新令牌，与 API 密钥一样不要公开。

至少配置两家公司的模型：技能要求读者至少来自两个模型族。

## 检查配置

回归测试与类型检查使用技能目录下的 `.venv`，先在技能目录下准备这个环境：

```bash
uv venv --python 3.15 .venv
uv pip install --python .venv anthropic openai google-genai google-auth-oauthlib
```

再在 `scripts` 目录下用这个环境的 Python 运行回归测试（Windows 上把 `../.venv/bin/python` 换成 `..\.venv\Scripts\python`）：

```bash
../.venv/bin/python -m unittest test_reader_test test_consult test_endpoints
```

修改脚本后，在技能目录下运行 `uvx basedpyright` 或 `pyright` 执行类型检查，配置文件为 `pyproject.toml`。

再用一个读者发送一次真实请求：

```bash
echo "这是一句测试。" > t.md
uv run scripts/reader_test.py split t.md --out units.json
echo "这句话是一位同事写给你的。你是一名普通读者。" > p.txt
uv run scripts/reader_test.py run --units units.json --persona p.txt --mode whole --reader gemini --out out
```

