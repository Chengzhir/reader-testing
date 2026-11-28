# 开发与维护

本文档面向修改与维护 `reader-testing` 代码的开发者，所有命令均在仓库根目录下执行。后端协议、回放降级、故障处置与缓存机制见 [architecture.md](architecture.md)，图像与音视频材料测试的已知局限与演进方向见 [roadmap.md](roadmap.md)。

## 本地开发环境

在 Python 3.15 虚拟环境中安装入口脚本头部 PEP 723 声明的运行依赖及格式化工具 `black`、`isort`：

```bash
uv venv --python 3.15 .venv
uv pip install --python .venv anthropic openai google-genai httpx2 google-auth google-auth-oauthlib black isort
```

## 测试、类型检查与代码格式

- **回归测试**：执行 `.venv/bin/python -m unittest discover -s scripts/tests -t scripts`，Windows 上将 `.venv/bin/python` 替换为 `.\.venv\Scripts\python`。
- **严格类型检查**：执行 `uvx basedpyright` 或 `pyright`；工具读取 `pyproject.toml` 中的 `strict` 模式配置，代码须保持零报错。
- **代码格式化**：统一采用 `isort` 与 `black`，配置位于 `pyproject.toml`。
- **提交前钩子**：运行一次 `git config core.hooksPath .githooks` 后，每次提交前 `.githooks/pre-commit` 会使用 `.venv` 中的 `isort` 与 `black` 检查 Python 文件的暂存内容。若有文件需要格式化，钩子将中止提交：工作区与暂存内容一致的文件会被原地格式化，核查改动后重新 `git add` 再提交；工作区含未暂存改动的文件仅列出文件名，需自行格式化并暂存后提交。
- **编辑器配置**：`.vscode/settings.json` 使 VS Code 在保存 Python 文件时经 Black Formatter 与 isort 扩展格式化代码并整理导入，两个扩展调用所选 Python 解释器中的 `black` 与 `isort`；安装这两个扩展并将解释器设为仓库根目录下的 `.venv` 后，编辑器与提交前钩子即使用同一版本的 `black` 与 `isort`。

## 代码结构

仓库的入口脚本与核心代码位于 `scripts/` 下：

- **入口脚本**：
  - `scripts/cli.py`：统一命令行入口，装配 `split`、`read`、`report`、`chat` 与 `check` 五个子命令。
  - `scripts/google_oauth.py`：通过 `google-auth-oauthlib` 在浏览器中完成 OAuth 授权，为 Google Cloud Agent Platform 的 Interactions API 生成凭据文件。
- **内部包 `scripts/reader_testing/`**：
  - **基础层**：
    - `endpoints.py`：查找、加载与校验 `reader-testing.json`，解析推理强度，执行不发网络请求的本地前置条件检查，并构造带代理设置的 HTTP opener。
    - `replies.py`：定义各后端与调用方共用的回复数据结构、错误类型、重试退避常量与 token 用量汇总。本模块不导入第三方 HTTP SDK，避免 CLI 后端与本地子命令承担加载 HTTP SDK 的启动开销。
    - `conversation.py`：对话状态持久化、文本文件拼接、用于判断同接口回放的接口位置标识（协议、地址或 SSH 主机），以及保存媒体固定副本的通用函数。
    - `schema.py`：提供通用 JSON Schema 校验引擎，供调度层复核结构化响应并供 `materials.py` 校验 `key.json` 结构。
  - **协议后端层（`backends/` 子包）**：
    - `wire.py`：HTTP 协议（`anthropic`、`openai-responses`、`gemini-interactions`）的请求体编码与历史轮次回放。
    - `streams.py`：经 `anthropic`、`openai` 与 `google-genai` 三家官方 SDK 发起流式调用并解析响应流。
    - `cli.py`：CLI 后端共用的子进程流式调用、git 仓库目录检查与历史文本组装。
    - `agy.py`：以非交互模式运行本机 `agy`（`antigravity-cli`）。
    - `claude_cli.py`：在本机或经 SSH 以非交互模式运行 `claude`（`claude-cli`）。
  - **调度层**：
    - `dispatch.py`：向各后端发起单轮请求、执行重试退避、续接被服务端暂停的轮次，以及在签名或会话失效时降级重发；仅在调用 HTTP 协议后端时延迟导入 `streams.py` 与三家官方 HTTP SDK。
  - **业务层**：
    - `materials.py`：待测材料切分、保存非文本单元固定副本，以及 `key.json` 的 Schema 校验与加载。
    - `reader.py`：通读、递增、笔记模式的提示词、JSON Schema 与执行循环。
    - `report.py`：汇总受控阅读结果、token 用量与开放题回答。
    - `chat.py`：续接或新建多轮对话、在消息中附带规则、保存附件快照、解析 Google 跳转链接与标注来源。
- **回归测试 `scripts/tests/`**：覆盖配置校验、JSON Schema、各协议编码与流解析、CLI 后端、调度与故障恢复，以及 `scripts/cli.py` 五个子命令的核心契约。
