# reader-testing

一个供 AI 编码助手（Claude Code、Qoder 等支持 Agent Skills 的客户端）使用的技能：由其他模型扮演不具备作者背景知识的指定读者，检验这些读者如何理解一段文字，并按预设答案判分。说明见 `SKILL.md`。

## 安装

把整个目录放进客户端的技能目录，例如 `~/.claude/skills/reader-testing` 或 `~/.qoder/skills/reader-testing`。脚本只用 Python 标准库，需要 Python 3.15 或更新的版本：脚本读写文件时不指定编码，依赖 3.15 默认启用的 UTF-8 模式。

## 配置读者模型

复制 `reader-testing.example.json` 为 `reader-testing.json`，按自己可用的模型填写。每个读者写一个条目：

- 使用官方接口时，`base_url` 用示例文件里的地址，`api_key` 填在对应平台（Google AI Studio、Claude Console 或 OpenAI Platform）申请的密钥。
- 使用中转站时，`protocol` 选中转站支持的协议（多数中转站支持 `openai-responses` 或 `anthropic`），`base_url` 填中转站给出的地址，`model` 填中转站上的模型名。
- 所在网络无法访问某个接口时，在该读者的条目里填写 `proxy`。
- 示例文件里 GPT 读者的 `prompt` 是只针对这个模型族的附加要求，原因见 `SKILL.md` 的“配置”一节；换用其他模型时按需修改或删除。

密钥可以直接写在 `api_key`，也可以放在单独的文件里，用 `api_key_file` 指向它。`reader-testing.json` 已列入 `.gitignore`，不要公开或分发这个文件。

至少配置两家公司的模型：技能要求读者至少来自两个模型族。

## 检查配置

在 `scripts` 目录下运行回归测试：

```bash
python -m unittest test_reader_test test_argon_chat
```

修改脚本后，在技能目录下运行 `pyright` 或 `basedpyright` 执行类型检查，配置文件为 `pyproject.toml`。

再用一个读者发送一次真实请求：

```bash
echo "这是一句测试。" > t.md
python scripts/reader_test.py split t.md --out units.json
echo "这句话是一位同事写给你的。你是一名普通读者。" > p.txt
python scripts/reader_test.py run --units units.json --persona p.txt --mode whole --reader argon --out out
```

