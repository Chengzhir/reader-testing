# reader-testing

本技能供支持 Agent Skills 规范的客户端使用，包含三项功能：

- 读者测试由其他模型扮演不具备作者背景知识的指定读者，检验其对材料的理解并对照预设答案判分；按向读者提供材料的方式分为通读（`whole`，一次提供全文）、递增（`incremental`，逐单元提供并保留前文）与笔记（`notes`，逐单元提供且仅保留读者笔记）三种模式，详见 `SKILL.md`。待测材料可以是纯文本或图文混排的文档，也可以是单个非文本文件。
- 文风审读调用另一个模型依据 `rules/style.md`（可按需附加 `rules/style-deviations.md` 与 `rules/style-referents.md`）中的写作规则，逐处标出语体与句子组织方面的问题并给出修改建议。
- 征询意见将待判定的问题交由另一个模型评判，并在同一对话中就分歧展开多轮讨论；联网搜索默认开启，回复引用了网页时，脚本在回复末尾列出来源。

完整使用说明见 `SKILL.md`。`rules/style.md` 是文风审读默认使用的中文基础写作规则，`rules/style-deviations.md` 与 `rules/style-referents.md` 是按作者特点选用的补充规则，`rules/consult.md` 是征询意见未另设人设时默认的 AI 助手人设；使用者可以按自己的写作语言与偏好修改这些文件，或通过 `scripts/consult.py` 的 `--system` 选项换用其他文件。

## 安装与使用方式

将整个 `reader-testing` 目录复制到所用客户端的技能目录下，目录名保持为 `reader-testing`；技能目录的位置以客户端的文档为准。完成下文的接口配置后，在客户端中向 AI 助手提出对指定材料执行读者测试、文风审读或征询意见的请求，由助手调用相应脚本；也可以在终端中直接运行 `scripts/` 下的脚本。

脚本依赖 Python 3.15 或更高版本默认启用的 UTF-8 模式，通过 Anthropic、OpenAI 与 Google 的官方 SDK（`anthropic`、`openai` 与 `google-genai`），或通过本机 Antigravity CLI（`agy`）与本机或远程主机上的 Claude Code CLI（`claude`）调用模型。

各入口脚本顶部均按 PEP 723 声明了依赖。使用 `uv run` 运行时，uv 按声明在独立的环境中自动安装依赖；若不使用 uv，需先执行 `pip install anthropic openai google-genai`。生成 OAuth 凭据的 `google_oauth.py` 另需 `google-auth-oauthlib`，见“配置模型接口”一节。

## 配置模型接口

复制技能根目录下的 `reader-testing.example.json` 为 `reader-testing.json`，按可用的模型与接入方式填写 `endpoints` 中的各项配置。`endpoints` 下的每个键为接口名，示例文件已按模型族与 CLI 方式预设 `gemini`、`claude`、`gpt`、`agy-gemini`、`agy-claude` 与 `claude-cli` 六个接口，可按实际需要保留、修改或增删。技能要求读者至少来自两个模型族，即至少使用两家公司训练的模型，因此至少要配置两家公司模型的接口；只使用 Antigravity CLI 时，示例中的 `agy-gemini` 与 `agy-claude` 即可满足这项要求。

- 使用官方接口时，`base_url` 沿用示例文件中的官方地址，`api_key`（或 `api_key_file`）填写在对应平台（Google AI Studio、Claude Console 或 OpenAI Platform）申请的密钥。
- 使用 Google Cloud 的 Agent Platform（原 Vertex AI）时，将 `base_url` 设为 `https://aiplatform.googleapis.com/v1beta1/projects/<项目 ID>/locations/global`（将 `<项目 ID>` 替换为实际项目 ID）。Agent Platform 的 Interactions API 仅接受 OAuth 凭据，因此该条目的 `protocol` 设为 `gemini-interactions`，不配置密钥，改用 `credentials_file` 指向 OAuth 凭据文件（生成步骤见下文）。
- 使用第三方中转站时，`protocol` 选择中转站支持的协议（通常为 `openai-responses` 或 `anthropic`），`base_url`、`model` 与 `api_key`（或 `api_key_file`）按中转站说明填写。若中转站不在服务端代为执行联网搜索，需在该条目中添加 `"search": false`。
- 使用本机 Antigravity CLI（`agy`）时，`protocol` 设为 `antigravity-cli`，不配置 `base_url` 与密钥；使用前先在终端运行一次 `agy` 完成登录。`model` 填写 `agy models` 列出的模型名；若名称以推理强度结尾，去掉这一后缀，并将推理强度填入 `effort`。
- 使用本机或远程主机上的 Claude Code CLI（`claude`）时，`protocol` 设为 `claude-cli`，不配置 `base_url` 与密钥；使用前先在目标主机运行 `claude auth login` 完成登录。经 SSH 连接远程主机时，填写 `ssh`（值为 `~/.ssh/config` 中的主机别名或 `user@host`）并配置免交互密钥认证（脚本以 `BatchMode=yes` 调用 `ssh`）；若远程非交互会话的 `PATH` 未包含 `claude` 所在目录，需通过 `program` 指定其绝对路径。
- 所在网络无法直连某个接口时，在该接口条目中配置 `proxy` 字段指定 HTTP 代理地址。对 `antigravity-cli` 与 `claude-cli` 接口，`proxy` 只作用于脚本自身发出的 HTTP 请求（用于解析回答中 Google 返回的跳转链接），不改变 CLI 进程自身的网络连接。

密钥可直接填写在 `api_key` 中，也可保存于独立文件并用 `api_key_file` 指定路径。`reader-testing.json` 已列入 `.gitignore`，请勿公开或分发该文件。

生成 Agent Platform OAuth 凭据的步骤如下：

1. 在 Google Cloud 控制台的 Google Auth Platform 中，为对应项目创建“桌面应用”类型的 OAuth 客户端并下载客户端 JSON 文件。
2. 若应用发布状态为“测试”，在“目标对象”中将所需使用的 Google 账号添加为测试用户。
3. 在技能根目录下的 `scripts` 子目录中执行 `uv run google_oauth.py <接口名> <下载的 JSON 文件>`（不使用 uv 时先执行 `pip install google-auth-oauthlib`，再以 `python` 运行）。脚本会在浏览器中打开授权页面，授权完成后将凭据写入该接口 `credentials_file` 指定的路径；多个接口共用同一凭据文件时仅需授权一次。

应用处于“测试”状态时，Google 签发的刷新令牌将在 7 天后过期，过期后重新运行 `google_oauth.py` 即可；将应用发布为正式状态后重新授权，刷新令牌没有这一期限。已安装 gcloud 时，也可以将 `credentials_file` 指向 `gcloud auth application-default login` 生成的凭据文件（两者格式相同）。凭据文件包含客户端密钥与刷新令牌，同样不可公开。

## 验证配置

配置完成后，可在技能根目录下运行以下命令验证接口是否可用（示例中的 `gemini` 为 `reader-testing.example.json` 预设的官方 Gemini 接口名，运行前请替换为实际已配置的接口名；若重复验证同一模式与模型，须先删除 `out` 目录或更换 `--out` 路径，否则脚本会因结果文件已存在而报错退出）：

```bash
echo "这是一句测试。" > t.md
uv run scripts/reader_test.py split t.md --out units.json
echo "你是一名普通读者。下面这句话是一位同事写给你的。" > p.txt
uv run scripts/reader_test.py run --units units.json --persona p.txt --mode whole --endpoint gemini --out out
```

正常完成时，终端会输出已保存的结果文件路径（`saved out/whole-<模型>.json (...)`）与 token 用量统计（`usage: ...`）；验证后可删除临时创建的 `t.md`、`p.txt`、`units.json` 与 `out` 目录。在 Windows 上使用 PowerShell 创建测试文件时，须确认文件以 UTF-8 编码保存。尚未安装 uv 时，可先按 uv 官方说明安装，或在按前文“安装与使用方式”一节安装依赖后改用 `python` 运行。

## 开发与维护

本节仅适用于从源码仓库开发与维护技能脚本的场景，全部命令均在技能根目录（即源码仓库根目录）下执行。修改技能脚本后，需准备本地虚拟环境并执行回归测试、类型检查与代码格式化：

```bash
uv venv --python 3.15 .venv
uv pip install --python .venv anthropic openai google-genai google-auth-oauthlib black isort
```

- 运行回归测试时，在技能根目录下执行 `.venv/bin/python -m unittest discover -s scripts/tests -t scripts`（Windows 上将 `.venv/bin/python` 替换为 `.\.venv\Scripts\python`）。
- 执行类型检查时，在技能根目录下运行 `uvx basedpyright` 或 `pyright`（读取 `pyproject.toml` 中的 `strict` 模式配置）。
- 代码格式化统一采用 `isort` 与 `black`（配置位于 `pyproject.toml`）。在技能根目录下运行一次 `git config core.hooksPath .githooks` 后，每次提交前 `.githooks/pre-commit` 会使用 `.venv` 中的 `isort` 与 `black` 检查 Python 文件的暂存内容；若有文件需要格式化，钩子将中止提交（工作区无未暂存改动的文件会被原地格式化，检查改动后重新 `git add` 再提交；仍有未暂存改动的文件则仅列出文件名，需自行格式化并暂存后提交）。
- `.vscode/settings.json` 使 VS Code 在保存 Python 文件时经 Black Formatter 与 isort 扩展格式化代码并整理导入，两个扩展调用所选 Python 解释器中的 `black` 与 `isort`；安装这两个扩展并将解释器设为技能根目录下的 `.venv` 后，编辑器与提交前钩子使用同一版本的 `black` 与 `isort`。

## 已知局限与后续方向：图像材料的注意力与记忆模拟

当前三种模式均将整个图像单元一次性提供给模型读者。当图像仅占材料的一部分时，这一做法与人类阅读图文混排材料的过程较为接近；但对于以图像为主的材料，现有测试尚无法模拟人类观看图像时的注意力轨迹与工作记忆留存：

- 人眼仅在注视点附近能辨识精细细节；外周视野中排列密集的文字与图标会因拥挤效应无法辨认，而不只是变得模糊。
- 注视顺序由视觉显著性、观看目的与版面层级共同决定，未必遵循作者设想的阅读顺序。
- 许多视觉材料在实际观看中仅停留一两秒。
- 看过的区域只在记忆中留下有限的信息；需要相互对照的两个区域相距较远时，读者要在两者之间往返注视。

模型一次性接收完整图像时不受上述约束限制，同时模型容易误读密集连线与小号文字，在图文信息冲突时倾向于采信文本。后续计划围绕以下方向改进以图像为主的材料的测试机制：

1. 按材料在目标观看距离下所占的视角，将原图缩放到对应人类视力的实际有效分辨率；由于各模型后端会对输入图像作二次缩放，需针对具体模型校准缩放比例，通过仅提供缩小图像确认模型无法辨识人类在该距离下同样无法辨识的文字。
2. 区分要旨一瞥与限时一瞥两类测试。要旨一瞥测试仅提供缩至无法辨认细节文字的全图，检验材料类别、视觉重心与主题预期；限时一瞥测试按单次注视约 250 毫秒将两秒或五秒的观看时长折算为注视次数，并执行注视循环（见第 3 项），次数用完后撤回图像，要求读者仅凭记忆作答。
3. 在注视循环机制中，每一步向读者提供两张图像：一张是缩小到无法辨认文字并标出当前注视区域的全图，另一张是按观看距离换算分辨率后裁出的当前注视区域局部图；后续步骤不再保留已看区域的清晰局部图，读者须依靠缩略全图与工作记忆整合信息。候选注视区域按版面检测结果与 OCR 文本框自动切分；前几次注视位置可由扫视路径预测模型采样生成，可参考的模型包括面向界面的 EyeFormer 与面向信息可视化的 UMSS；后续位置由读者根据尚未厘清的指向关系从候选区域中选择，作者设想的顺序仅用于与预测顺序比较。允许无限次重看已注视区域时对应递增模式，既限制笔记条数又限制重看次数时对应笔记模式；同一对区域之间的往返查看次数可用于衡量两个关联区域之间的跨区域对照距离。
4. 在效果验证上，先以真实人类眼动记录中的注视序列直接驱动模拟测试，检验模拟读者在理解题上的对错是否与真人受试者一致；再接入扫视路径预测模型，对比模拟群体与人类受试者提及各区域的比例分布，可用于对照的数据集包括 VisRecall++（眼动记录与问答）、MASSVIS（眼动记录与回忆描述）与 SalChartQA（以 BubbleView 点击代替注视的问答数据）。
5. 除静态图像外，音频与视频材料可按时间切片作为单元，沿用递增模式与笔记模式；播放过程不可暂停的场景，不允许回看已播放的片段。

## 许可证

本技能采用 [AGPL-3.0-or-later](LICENSE) 许可证。
