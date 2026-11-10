# reader-testing

一个供 AI 编码助手（Claude Code、Qoder 等支持 Agent Skills 的客户端）使用的技能：让其他模型扮演指定背景的读者，检验一段文字在没有作者背景知识的读者那里会被读成什么样，并按预设答案判分。说明见 `SKILL.md`。

## 安装

把整个目录放进客户端的技能目录，例如 `~/.claude/skills/reader-testing` 或 `~/.qoder/skills/reader-testing`。脚本只用 Python 标准库，需要 Python 3.10 或更新的版本。

## 配置读者模型

复制 `reader-testing.example.json` 为 `reader-testing.json`，按自己能用的模型填写。每个读者写一个条目：

- 用官方接口时，`base_url` 用示例文件里的地址，`api_key` 填在对应平台申请的密钥：Google 的在 Google AI Studio，Anthropic 的在 Claude Console，OpenAI 的在 OpenAI Platform。
- 用中转站时，`protocol` 选中转站支持的协议（多数中转站支持 `openai-responses` 或 `anthropic`），`base_url` 填中转站给出的地址，`model` 填中转站上的模型名。
- 所在网络访问不到某个接口时，在该读者的条目里填 `proxy`。
- 示例文件里 GPT 读者的 `prompt` 是只给这个模型族的一段附加要求，原因见 `SKILL.md` 的“配置”一节；换成别的模型时按需删改。

密钥可以直接写在 `api_key`，也可以放在单独的文件里，用 `api_key_file` 指向它。`reader-testing.json` 已列在 `.gitignore` 里，不要把它分享出去。

至少配置两个不同公司的模型：技能要求读者分到至少两个模型族。

## 检查配置

在 `scripts` 目录下运行回归测试：

```bash
python -m unittest test_reader_test test_argon_chat
```

再用一个读者试一次真实请求：

```bash
echo "这是一句测试。" > t.md
python scripts/reader_test.py split t.md --out units.json
echo "这句话是一位同事写给你的。你是一名普通读者。" > p.txt
python scripts/reader_test.py run --units units.json --persona p.txt --mode whole --reader argon --out out
```

