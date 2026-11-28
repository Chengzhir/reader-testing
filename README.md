# reader-testing

本技能供支持 Agent Skills 规范的客户端使用，通过隔离上下文与受控信息呈现模拟目标读者的阅读体验，并在模拟读者形成理解后支持理解核验、读后追问与规则审校。

作者重读自身文本时，难以脱离既有认知察觉歧义与逻辑跳步；直接将文稿连同审稿清单交给大语言模型，模型又会一次看到全文并随时前后对照，顺着审稿要求搜寻瑕疵，无法还原真实读者的线性阅读过程。本技能将待测材料切分为带编号的单元，按设定的信息可见范围提供给外部模型，采集其未受审稿预设干扰的理解与初次反应，随后汇总回答供对照原文核对，并支持在保留该读者会话的前提下继续追问或引入审校规则。

## 能力概览

技能经 `scripts/cli.py` 提供五个子命令：

- `split`：切分待测材料为带编号的单元。
- `read`：按选定模式执行受控阅读，保存测试结果与读者会话。
- `report`：汇总一个或多个测试结果供核对。
- `chat`：续接已有读者会话追问、讨论或引入审校规则。
- `check`：校验模型接口配置并验证连通性。

仓库在 `rules/` 目录下附带可供 `chat` 选用的内置规则文件，详见 [SKILL.md](SKILL.md)。

## 安装与配置

将整个 `reader-testing` 目录复制到客户端的技能目录并保持目录名为 `reader-testing`，技能目录位置以所用客户端文档为准。脚本依赖 Python 3.15 及以上版本默认启用的 UTF-8 模式。入口脚本头部按 PEP 723 声明依赖，经 `uv run` 运行时由 `uv` 自动准备隔离环境；不使用 `uv` 时，按 `scripts/cli.py`（使用 OAuth 时另按 `scripts/google_oauth.py`）头部的依赖声明自行安装。

模型接口配置步骤与字段说明见 [references/configuration.md](references/configuration.md)。配置完成后，在技能目录中验证配置与接口连通性：

```bash
uv run scripts/cli.py check
uv run scripts/cli.py check --endpoint <接口名>
```

## 文档导航

使用文档：

- [SKILL.md](SKILL.md)：技能入口、完整命令行参考、脱敏要求与会话续接规范。
- [references/reader-testing.md](references/reader-testing.md)：受控阅读方法论与操作指南。
- [references/configuration.md](references/configuration.md)：模型接口配置与 OAuth 凭据生成参考。
- [references/model-notes.md](references/model-notes.md)：模型选型与实测经验参考。

开发文档：

- [docs/development.md](docs/development.md)：本地开发环境、测试检查与代码结构。
- [docs/architecture.md](docs/architecture.md)：后端协议、会话回放、故障处置与缓存机制。
- [docs/roadmap.md](docs/roadmap.md)：图像与音视频材料测试的已知局限与后续方向。

## 许可证

本技能采用 [AGPL-3.0-or-later](LICENSE) 许可证。
