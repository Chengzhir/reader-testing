# reader-testing

这个技能供 AI 编码助手（Claude Code、Qoder 等支持 Agent Skills 的客户端）使用，包含三项功能：

- 读者测试让其他模型扮演不具备作者背景知识的指定读者，检验这些读者怎样理解一份材料，并按预设答案判分。材料可以图文混排，也可以就是一个图像等不是文字的文件。
- 文风审读请另一个模型按 `rules/style.md` 里的写作规则，逐处标出语体与句子组织的问题，并给出替换写法。
- 征询意见把任何需要另一个模型判断的问题交给它评判，并在同一个对话里讨论分歧。联网搜索默认开启，脚本在回复末尾列出引用的来源。

说明见 `SKILL.md`。`rules/style.md` 与 `rules/consult.md`（被征询的模型收到的系统指令）规定了一套具体的写作与讨论偏好，使用者可以按自己的要求修改这两份文件。

## 安装

把整个目录放进客户端的技能目录，例如 `~/.claude/skills/reader-testing` 或 `~/.qoder/skills/reader-testing`。读者测试、文风审读与征询意见的脚本需要 Python 3.15 或更新的版本（脚本读写文件时不指定编码，依赖 3.15 默认启用的 UTF-8 模式）。脚本经 Anthropic、OpenAI 与 Google 的官方 SDK（`anthropic`、`openai` 与 `google-genai`），或经 Antigravity CLI（`agy`）与 Claude Code CLI（`claude`）调用模型；`claude` 可以在本机运行，也可以由脚本经 SSH 在远程主机上运行。脚本开头按 PEP 723 声明了依赖，用 `uv run` 运行时 uv 自动准备依赖环境；不用 uv 时，先执行 `pip install anthropic openai google-genai`。生成 OAuth 凭据的 `google_oauth.py` 另需 Google 的 google-auth-oauthlib，见“配置模型接口”一节。

## 配置模型接口

复制 `reader-testing.example.json` 为 `reader-testing.json`，按自己可用的模型填写。每个接口写一个条目：

- 使用官方接口时，`base_url` 用示例文件里的地址，`api_key` 填在对应平台（Google AI Studio、Claude Console 或 OpenAI Platform）申请的密钥。
- 使用 Google Cloud 的 Agent Platform（原 Vertex AI）时，`base_url` 里的 `your-project-id` 换成自己的项目 ID。Agent Platform 的 Interactions API 只接受 OAuth：`protocol` 填 `gemini-interactions` 时，`credentials_file` 填存放 OAuth 凭据的文件路径，凭据按下一段的步骤生成。
- 使用中转站时，`protocol` 选中转站支持的协议（多数中转站支持 `openai-responses` 或 `anthropic`），`base_url` 填中转站给出的地址，`model` 填中转站上的模型名。中转站不执行服务商自己的联网搜索时，在条目里加 `"search": false`。
- 使用本机的 Antigravity CLI（`agy`）时，`protocol` 填 `antigravity-cli`，不填 `base_url` 与密钥；先在终端中运行一次 `agy` 完成登录，脚本使用 `agy` 已登录的账号。`model` 填 `agy models` 列出的模型名，若名称以推理强度结尾则去掉该后缀，并将推理强度填入 `effort`。Antigravity CLI 同时提供 Gemini 与 Claude 模型，示例文件为 Gemini 与 Claude 各设一个接口，接口名分别为 `agy-gemini` 与 `agy-claude`。
- 使用本机或远程主机上的 Claude Code CLI（`claude`）时，`protocol` 填 `claude-cli`，不填 `base_url` 与密钥；先在目标主机上运行 `claude auth login` 完成登录，脚本使用 `claude` 已登录的账号。需要经 SSH 在远程主机上运行时，填写 `ssh`（值为 `~/.ssh/config` 中定义的主机别名或 `user@host`），并配置无需交互输入密码或口令的密钥认证，因为脚本以 `BatchMode=yes` 运行 `ssh`；远程主机在非交互 SSH 会话中的 `PATH` 不包含 `claude` 所在目录时，用 `program` 指定 `claude` 的绝对路径。
- 所在网络无法访问某个接口时，在这个接口的条目里填写 `proxy`。

密钥可以直接写在 `api_key`，也可以放在单独的文件里，用 `api_key_file` 指向它。`reader-testing.json` 已列入 `.gitignore`，不要公开或分发这个文件。

生成 Agent Platform 的 OAuth 凭据：

1. 在 Google Cloud 控制台的 Google Auth Platform 里，为同一个项目创建一个“桌面应用”类型的 OAuth 客户端，下载它的 JSON 文件。
2. 应用的发布状态为“测试”时，在“目标对象”里把要用的 Google 账号加为测试用户。
3. 在 `scripts` 目录下运行 `uv run google_oauth.py <接口名> <下载的 JSON 文件>`，uv 按脚本开头的声明自动安装 `google-auth-oauthlib`；不用 uv 时，先执行 `pip install google-auth-oauthlib`，再用 `python` 运行。脚本在浏览器里打开授权页面，授权完成后把凭据写入该接口 `credentials_file` 字段指定的文件。多个接口共用同一个凭据文件时，运行一次即可。

发布状态为“测试”时，Google 发出的刷新令牌 7 天后失效，失效以后脚本提示重新运行 `google_oauth.py`。把应用发布为正式状态后重新授权，刷新令牌就没有这个期限。已经装有 gcloud 的，也可以把 `credentials_file` 指向 `gcloud auth application-default login` 写出的文件，两者格式相同。凭据文件里有客户端密钥与刷新令牌，与 API 密钥一样不要公开。

至少配置两家公司的模型：技能要求读者至少来自两个模型族。只用 Antigravity CLI 时，`agy-gemini` 与 `agy-claude` 两个接口即可满足这项要求。

## 检查配置

回归测试、类型检查与格式化均使用技能目录下的 `.venv`；先在技能目录下准备 `.venv`：

```bash
uv venv --python 3.15 .venv
uv pip install --python .venv anthropic openai google-genai google-auth-oauthlib black isort
```

再在 `scripts` 目录下用这个环境的 Python 运行回归测试（Windows 上把 `../.venv/bin/python` 换成 `..\.venv\Scripts\python`）：

```bash
../.venv/bin/python -m unittest test_reader_test test_consult test_endpoints test_models test_streams test_agy test_claude_cli
```

修改脚本后，在技能目录下运行 `uvx basedpyright` 或 `pyright` 执行类型检查，配置文件为 `pyproject.toml`。脚本使用 isort 与 black 格式化，配置文件同样为 `pyproject.toml`。在技能目录（即本仓库的根目录）下运行一次 `git config core.hooksPath .githooks` 后，每次提交前，钩子 `.githooks/pre-commit` 会使用 `.venv` 中的 isort 与 black 检查 Python 文件的暂存内容；若有文件需要格式化，`.githooks/pre-commit` 会中止当前提交。对于需要格式化的文件，`.githooks/pre-commit` 按工作区是否有未暂存改动分别处理。若文件在工作区中没有未暂存改动，`.githooks/pre-commit` 会在工作区中直接格式化该文件；此时需检查改动，重新 `git add` 后再提交。若文件在工作区中仍有未暂存改动，`.githooks/pre-commit` 只列出文件名、不作改动；此时需自行格式化并暂存后再提交。

`.vscode/settings.json` 配置 VS Code 在保存 Python 文件时使用 Black Formatter 与 isort 扩展格式化代码并整理导入，同时配置两个扩展调用所选 Python 解释器中的 black 与 isort。在 VS Code 中安装 Black Formatter 与 isort 扩展后配置才会生效；当所选解释器为技能目录下的 `.venv` 时，扩展与 `.githooks/pre-commit` 使用同一版本的 black 与 isort。

再用一个接口发送一次真实请求：

```bash
echo "这是一句测试。" > t.md
uv run scripts/reader_test.py split t.md --out units.json
echo "你是一名普通读者。下面这句话是一位同事写给你的。" > p.txt
uv run scripts/reader_test.py run --units units.json --persona p.txt --mode whole --endpoint gemini --out out
```

## 待办：模拟人看图时的注意力与记忆

目前三种模式均将整个图像单元一次提供给读者。图像仅占材料一部分时，这种处理方式与人类阅读过程相近；材料以图像为主时，现有测试无法模拟人类看图的以下特点：

- 人只在注视点附近看得清；外周视野里，排得密的文字与图标因拥挤效应认不出，而不只是变模糊。
- 注视的顺序由显著性、观看的目的与版面的层级共同决定，不一定是作者设想的顺序。
- 很多观看只有一两秒。
- 看过的区域只留下有限的记忆，图例与数据离得远时，人要来回看。

模型一次处理整张图，这几点都不受限制；它还常看错连线与小字，在图文不一致时偏信文字。以后实现时按下面的方向做。这些方向出自与 Gemini 的讨论，其中提到的研究与数据集，实现前要核实原文。

1. 先做观看距离：按材料在观看者视野里所占的视角，把图缩到人在那个距离实际得到的分辨率，再交给读者。三家模型收到图片后各自还会再缩放一次，所以要按模型校准：只给缩小后的图，确认模型读不出人在那个距离读不出的字。
2. 一瞥分两种。一种测要旨：给缩到读不出字的全图，问材料的类别、视觉重心与预期的主题。另一种测限时观看：按每次注视约 250 毫秒，把两秒、五秒折算成注视次数，用下一条的注视循环，次数用完就撤掉图，凭记忆作答。
3. 注视循环在每一步向读者提供两张图：一张是缩小至无法辨认文字、并标出当前注视区域的全图，另一张是按观看距离换算分辨率后裁出的当前区域局部图；后续步骤不再提供已注视区域的清晰局部图，那些区域仅出现在缩小的全图上，由读者凭记忆理解。候选区域由版面检测与 OCR 的文本框自动切分。前几次注视的位置由在平面设计与界面眼动数据上训练的扫视路径模型（如 EyeFormer、UMSS）采样生成；后续位置由读者根据尚未厘清的指向关系，从候选区域中选择。作者设想的顺序仅用于与预测顺序比较。重新查看已看区域的次数不设上限时，相当于递增模式；同时限制笔记条数与重新查看次数时，相当于笔记模式。同一对区域之间来回查看的次数，反映两个关联区域之间的跨区域对照距离（如图例与数据之间的距离）。
4. 验证分两步：先把真人眼动记录里的注视顺序直接交给模拟，看理解题的对错是否与真人一致；再接上扫视路径模型，比较模拟读者群体提到各部分的比例与真人的分布。同时带眼动记录与理解测验的数据集有 VisRecall++、MASSVIS 与 SalChartQA。
5. 除静态图像外，音频与视频按时间切段作为单元，沿用递增模式与笔记模式；不可暂停的播放场景（短视频、现场演讲）不允许回放已播放的片段。

