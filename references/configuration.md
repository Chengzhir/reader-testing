# 模型接口配置参考

本文档说明 `reader-testing.json` 的查找顺序、字段定义、各接入方式的前置准备，以及 Google Cloud Agent Platform（原 Vertex AI）OAuth 凭据的生成步骤。

## 查找顺序与示例文件

执行调用模型的子命令（`read`、`chat` 与 `check`）时，`scripts/cli.py` 依次查找 `--config` 指定路径、当前目录的 `reader-testing.json` 与技能目录的 `reader-testing.json`；`split` 与 `report` 不读取配置文件。

在技能目录中复制 `reader-testing.example.json` 为 `reader-testing.json`，按实际可用接口编辑 `endpoints` 下的条目。`endpoints` 中的每个键是一个接口名称，供命令行 `--endpoint` 参数引用；新建 `chat` 会话未指定 `--endpoint` 时默认选用排在第一位的接口。示例配置预设了 `gemini`、`claude`、`gpt`、`agy-gemini`、`agy-claude` 与 `claude-cli` 六个条目，可按实际条件删改。`reader-testing.json` 包含接口密钥或凭据路径等敏感信息，已列入 `.gitignore`，不得公开或分发。

## 字段说明

下表列出各接口条目的可用字段；将字段用于不适用的协议时，配置加载阶段直接报错退出：

| 字段 | 适用协议 | 含义 |
| --- | --- | --- |
| `protocol` | 全部（必填） | 协议类型：`gemini-interactions`（Google Interactions API，AI Studio 与 Agent Platform 均提供）、`openai-responses`（OpenAI Responses API 或兼容中转站）、`anthropic`（Anthropic Messages API 或兼容中转站）、`antigravity-cli`（本机 Antigravity CLI，即 `agy`）、`claude-cli`（本机或经 SSH 连接的远程主机上的 Claude Code CLI，即 `claude`） |
| `base_url` | HTTP 协议（必填） | 接口地址，与官方文档形式相同；一般写至 API 版本为止，Agent Platform 地址在 API 版本后还须包含项目 ID 与区域（`https://aiplatform.googleapis.com/v1beta1/projects/<项目 ID>/locations/global`） |
| `model` | 全部（必填） | 接口默认使用的模型名。`antigravity-cli` 填写 `agy models` 列出的模型名，若名称以推理强度结尾则去掉该后缀并填入 `effort`；`claude-cli` 填写 `claude --model` 接受的模型名或别名 |
| `effort` | 全部（可选） | 推理强度，按各协议或 CLI 的取值填写，如 `medium`、`high`、`xhigh`；未设置时请求中不传推理强度与思考相关参数。`antigravity-cli` 只能取 `agy models` 为所填模型列出的强度 |
| `api_key` 或 `api_key_file` | HTTP 协议（未配 `credentials_file` 时二选一） | `api_key` 填写密钥字符串，`api_key_file` 填写存放密钥的文件路径；两个 CLI 协议各自使用已登录的账号 |
| `credentials_file` | 仅 `gemini-interactions`（可选） | `authorized_user` 格式的 OAuth 凭据文件路径，用于代替密钥；Agent Platform 的 Interactions API 仅接受 OAuth 凭据 |
| `cache_ttl` | 仅 `anthropic`（可选） | Anthropic 提示缓存的有效期，取值 `5m` 或 `1h`；未设置时不添加缓存断点 |
| `max_tokens` | HTTP 协议（可选） | 输出上限（含思考）；`anthropic` 默认 `64000`，`gemini-interactions` 默认 `1048576`（Gemini 4 接受的最大输出上限） |
| `search` | 全部（可选） | 默认为 `true`，表示该接口支持服务商自带的联网搜索；中转站不在服务端执行搜索、而将搜索作为客户端工具调用返回时，须设为 `false` |
| `ssh` | 仅 `claude-cli`（可选） | OpenSSH 目标主机，如 `~/.ssh/config` 中的主机别名 `devbox` 或 `user@host`。省略时在本机运行 `claude`；填写时经 OpenSSH 非交互连接远程主机运行 `claude`，端口、密钥与跳板机等传输参数在 `~/.ssh/config` 中配置 |
| `program` | 仅 CLI 协议（可选） | CLI 可执行文件名或路径，默认分别为 `agy` 与 `claude`。远程主机非交互 SSH 会话的 `PATH` 不含 `claude` 目录时，可用本项指定其绝对路径 |
| `proxy` | 全部（可选） | HTTP 代理地址；未设置则直连，不读取系统代理环境变量。对 CLI 协议，本项仅作用于脚本自身发出的 HTTP 请求（如解析回复中的 Google 跳转链接），不改变 CLI 进程自身的网络连接 |

## 外部前置准备

- **官方 HTTP 接口与第三方中转站**：在对应平台申请 API 密钥。
- **Google Cloud Agent Platform（原 Vertex AI）**：按下节步骤生成 OAuth 凭据文件。
- **本机 Antigravity CLI（`agy`）**：首次使用前在终端运行一次 `agy` 完成登录。
- **本机或远程 Claude Code CLI（`claude`）**：首次使用前在目标主机运行 `claude auth login` 完成登录；经 SSH 连接远程主机时，先在 `~/.ssh/config` 中配置免交互密钥认证（脚本以 `BatchMode=yes` 运行 `ssh`，不会等待输入密码或口令）。

## 生成 Google Cloud Agent Platform OAuth 凭据

1. 在 Google Cloud 控制台的 Google Auth Platform 中，为目标项目创建“桌面应用”类型的 OAuth 客户端并下载客户端 JSON 文件。
2. 若该项目在 Google Auth Platform 中的 OAuth 应用发布状态为“测试”，在“目标对象”中将需要使用的 Google 账号添加为测试用户。
3. 先在 `reader-testing.json` 的目标接口条目中填好拟写入的 `credentials_file` 路径，再在技能目录中运行：

   ```bash
   uv run scripts/google_oauth.py <接口名> <下载的 JSON 文件>
   ```

   脚本在浏览器中打开授权页面，授权完成后将凭据写入该接口 `credentials_file` 指定的路径；多个接口共用同一凭据文件时仅需授权一次。

当该 OAuth 应用处于“测试”状态时，Google 签发的刷新令牌将在 7 天后过期，过期后重新运行上述命令即可；将该 OAuth 应用发布为正式状态后重新授权，刷新令牌不再受 7 天有效期限制。已安装 `gcloud` 时，也可将 `credentials_file` 指向 `gcloud auth application-default login` 生成的凭据文件，两者格式相同。凭据文件包含客户端密钥与刷新令牌，切勿公开。

## 验证配置

```bash
uv run scripts/cli.py check
uv run scripts/cli.py check --endpoint <接口名>
```
