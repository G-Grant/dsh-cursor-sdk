# dsh-cursor-sdk

DSH 模型供应商插件：把 Cursor 模型接入模型下拉列表，并可选择推理等级。

## 工作方式

DSH 的一次模型调用是单轮文本流，而 Cursor 模型只能通过 agent run 访问。插件用 `@cursor/sdk` 启动 Cursor 本地 agent（禁用其内置工具与 settings 规则），把请求映射为一次 `send()`，再把返回的 thinking / 文本映射成 DSH 的 reasoning / text 流。

**多轮复用**：同一个 DSH 会话（`GenerateOptions.sessionId`）会复用一个常驻 agent，后续轮次只发送新增的用户输入，因此 Cursor 侧的上下文记忆和它自带的自动压缩（`summary` 事件）都能生效。

- 复用条件：同会话 + 同模型/推理等级 + 新请求的用户消息以旧消息为前缀，且比旧消息多。
- 不满足条件（重新生成、编辑历史、切换推理等级）会关闭旧 agent、从完整历史冷启动。
- 每个 agent 同一时刻只跑一个请求；空闲 30 分钟后、或池子超过 8 个时淘汰最久未用的 agent。
- 辅助请求（带 `purpose`，如标题生成）不复用会话，也不会顶掉常驻 agent。

## 安装

```bash
cd ~/Personal/dsh-cursor-sdk && npm install     # 已有 node_modules 可跳过
```

已在 `~/.dsh/profiles/desktop` 中以 link 依赖 + bundle 形式启用。

## 配置

- API Key：从 `CURSOR_API_KEY` 凭证读取（`~/.dsh/.credentials.yaml`），可用 `apiKeyEnv` 改指向其他凭证名。
  Cursor CLI 自己的登录态（`~/.cursor/cli-config.json`）SDK 不认，必须是 SDK 可用的 API key。
- `contextWindow`：请求的上下文窗口，默认 `256000`。目录给多档（如 256K/500K、300K/1M）时取最接近且不超过它的档位；若模型最小档更大（如 300K）则用最小档。该值同时用于选择 Cursor 侧 `context` 参数和向 DSH 上报上下文容量。
- `cwd`：agent 的工作目录，默认当前进程目录。
- `models`：自定义模型清单（`id` / `name` / `reasoningEfforts` 映射）。

## 模型与推理等级

下拉列表直接取自 `Cursor.models.list()`，推理等级取自该模型的 `reasoning_effort` / `effort` 参数允许值（如 `low / medium / high / xhigh / max`）。模型没有推理参数时（如 Composer、Auto）不显示推理等级。

上下文窗口默认 256K：`grok-4.7` 发 `context=256k`，`claude-opus-5-5` 只有 300K/1M 可选，发 `context=300k` 并上报 300000。

目录拉取失败时只回退到 `default`（Auto）一个模型。

## 已知限制

- 不桥接工具调用：Cursor 模型在 agent 里只输出文本，不会发起 DSH 工具调用。
- 冷启动首字延迟约 10–30 秒；复用轮次通常 2–4 秒。
- 用量按 DSH 的“三计数不相交”口径上报：`inputTokens` 已扣除 `cacheRead/cacheWrite`。
- DSH 侧压缩与 Cursor 侧压缩各自独立，两边上下文视图可能不一致。
