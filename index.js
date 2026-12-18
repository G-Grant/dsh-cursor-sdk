/**
 * dsh-cursor-sdk — expose Cursor's agent models (with their reasoning levels)
 * as an LLM provider route inside DeepSeek Harness.
 *
 * A DSH model call is a single-turn text stream, while a Cursor model is only
 * reachable through the Cursor Agent SDK, i.e. as an agent run. The adapter
 * keeps one Cursor local agent per DSH session and reuses it for later turns,
 * so the agent's own conversation — and its built-in context compaction —
 * carries the history while DSH only sends the newest user messages. Built-in
 * Cursor tools stay disabled, so file access keeps flowing through DSH's own
 * tools and approval policy.
 */
import Schema from '@deepseek-ai/schemastery'

export const name = 'llm-cursor-sdk'
export const inject = ['llm']

const PROVIDER = 'cursor'
const INPUT_MODALITIES = ['text', 'image']
const NS = 'llm-cursor-sdk'

/** Idle Cursor agents are closed after this long; reused sessions stay warm. */
const POOL_IDLE_MS = 30 * 60_000
/** Upper bound on simultaneously parked Cursor agents. */
const POOL_MAX = 8

/**
 * Fallback catalog used when the Cursor model listing is unavailable. `default`
 * is the one id Cursor guarantees for every account; inventing concrete ids
 * here would offer choices the backend may reject outright.
 */
const FALLBACK_MODELS = [{ id: 'default', name: 'Auto' }]
const FALLBACK_EFFORTS = ['low', 'medium', 'high']

/** `"256k"` / `"1m"` / `"256000"` → token count; undefined when unparseable. */
function parseWindow(value) {
  const match = /^([0-9.]+)\s*([km])?$/i.exec(String(value).trim())
  if (match === null) return undefined
  const scale = match[2] === undefined ? 1 : match[2].toLowerCase() === 'k' ? 1_000 : 1_000_000
  return Math.round(Number(match[1]) * scale)
}

export const Config = Schema.object({
  apiKeyEnv: Schema.string().default('CURSOR_API_KEY')
    .description('凭据名：优先从凭据服务解析，其次读取同名环境变量；留空则使用 Cursor CLI 已登录的身份。'),
  cwd: Schema.string().default('')
    .description('Cursor agent 的工作目录，留空使用 DSH 进程当前目录。'),
  contextWindow: Schema.number().default(256_000)
    .description('请求的上下文窗口（tokens）。模型目录提供多档时选最接近且不超过此值的档位，并据此上报上下文容量。'),
  models: Schema.array(Schema.object({
    id: Schema.string().required().description('Cursor 模型 id'),
    name: Schema.string().description('下拉列表显示名'),
    reasoningEfforts: Schema.dict(Schema.string()).default({})
      .description('推理等级：键为下拉可选值，值为 Cursor 侧实际参数值'),
  })).default([]).description('可选模型覆盖列表；留空则自动从 Cursor 目录读取。'),
})

let sdkPromise
function loadSdk() {
  sdkPromise ??= import('@cursor/sdk')
  return sdkPromise
}

/** Flatten one DSH message's content blocks into plain prompt text. */
function messageText(message, imagePlaceholder = true) {
  const parts = []
  for (const block of message.content ?? []) {
    switch (block.type) {
      case 'text':
        parts.push(block.text)
        break
      case 'image':
        if (imagePlaceholder) parts.push('[image attachment]')
        break
      case 'file':
        parts.push(`[file: ${block.attachment?.name ?? 'attachment'}]`)
        break
      case 'tool-call':
        parts.push(`[called tool ${block.name} with ${block.arguments}]`)
        break
      case 'tool-result':
        parts.push(`[tool result] ${typeof block.content === 'string' ? block.content : JSON.stringify(block.content ?? '')}`)
        break
      default:
        break
    }
  }
  return parts.join('\n').trim()
}

/** Render the whole DSH request as one prompt (cold start of a session). */
function renderPrompt(options, imagePlaceholder = true) {
  const lines = []
  if (typeof options.system === 'string' && options.system.trim() !== '') {
    lines.push(`# Instructions\n${options.system.trim()}`)
  }
  for (const message of options.messages ?? []) {
    const text = messageText(message, imagePlaceholder)
    if (text === '') continue
    if (message.role === 'assistant') lines.push(`Assistant: ${text}`)
    else if (message.role === 'tool') lines.push(text)
    else if (message.role === 'system' || message.role === 'developer') lines.push(text)
    else lines.push(lines.length === 0 ? text : `User: ${text}`)
  }
  return lines.join('\n\n')
}

/**
 * Text of every user message, in order. This is the conversation prefix guard:
 * a parked agent is reused only when the incoming user turns are an extension
 * of the ones it already received, and only the new ones are sent.
 */
function userTexts(options) {
  const texts = []
  for (const message of options.messages ?? []) {
    if (message.role !== 'user') continue
    texts.push(messageText(message, false))
  }
  return texts
}

/**
 * Collect image blocks of user messages from user-turn index `from` on. The
 * prompt only carries the new turns on reuse, so old images are not resent
 * (the agent already has them).
 */
async function collectImages(ctx, options, from = 0) {
  const images = []
  const attachments = ctx.get('attachments')
  if (attachments === undefined) return images
  let turn = -1
  for (const message of options.messages ?? []) {
    if (message.role !== 'user') continue
    turn += 1
    if (turn < from) continue
    for (const block of message.content ?? []) {
      if (block.type !== 'image' || block.offloaded) continue
      try {
        const stored = await attachments.readImage(block.attachment, options.signal)
        images.push({
          data: Buffer.from(stored.data).toString('base64'),
          mimeType: stored.ref.mediaType,
          dimension: { width: stored.ref.width, height: stored.ref.height },
        })
      } catch {
        // Unreadable payload: the prompt keeps the text placeholder.
      }
    }
  }
  return images
}

/** Resolve the Cursor API key through the credential seam, else the environment. */
async function resolveApiKey(ctx, ref) {
  if (typeof ref !== 'string' || ref === '') return undefined
  try {
    const credentials = ctx.get('credentials')
    if (credentials !== undefined) {
      const hit = await credentials.resolve(ref)
      if (hit?.value) return hit.value
    }
  } catch {
    // Fall through to the launching environment.
  }
  const fromEnv = process.env[ref]
  return fromEnv !== undefined && fromEnv !== '' ? fromEnv : undefined
}

/** Build the model adapter; config is read per call so hot reload reaches it. */
function createAdapter(ctx, initial) {
  let catalog
  let catalogAt = 0

  /** sessionId -> { agent, users, signature, queue, lastUsed } */
  const pool = new Map()

  const config = () => ctx.fiber?.entry?.options?.config ?? initial ?? {}

  const closeQuietly = (entry) => {
    try { entry.agent.close() } catch { /* already closed */ }
  }

  const sweep = () => {
    const now = Date.now()
    for (const [key, entry] of pool) {
      // Never yank an agent out from under a run that is still streaming.
      if (entry.reserved === true) continue
      if (now - entry.lastUsed > POOL_IDLE_MS) {
        pool.delete(key)
        closeQuietly(entry)
      }
    }
  }

  /**
   * A parked agent is reusable only when the model/reasoning signature matches
   * and the incoming user turns extend exactly the ones it already saw. Any
   * rewind, edit, regenerate or harness-side compaction breaks that prefix and
   * the stale agent is discarded instead of silently diverging.
   */
  const match = (key, users, signature) => {
    const entry = pool.get(key)
    if (entry === undefined) return undefined
    // A run is already in flight on this agent (concurrent retry): leave it
    // alone and let this request cold-start instead of queueing behind it.
    if (entry.reserved === true) return undefined
    const extendsPrefix = users.length > entry.users.length
      && entry.users.every((text, index) => users[index] === text)
    if (entry.signature === signature && extendsPrefix) {
      entry.reserved = true
      entry.lastUsed = Date.now()
      return entry
    }
    pool.delete(key)
    closeQuietly(entry)
    return undefined
  }

  const adopt = (key, entry) => {
    const previous = pool.get(key)
    if (previous !== undefined && previous !== entry) {
      // Another run still holds the parked conversation: keep it, do not
      // yank an agent out from under a live run.
      if (previous.reserved === true) return false
      pool.delete(key)
      closeQuietly(previous)
    }
    entry.lastUsed = Date.now()
    pool.set(key, entry)
    if (pool.size <= POOL_MAX) return true
    let oldestKey
    let oldestAt = Infinity
    for (const [candidate, parked] of pool) {
      if (candidate === key) continue
      if (parked.lastUsed < oldestAt) {
        oldestAt = parked.lastUsed
        oldestKey = candidate
      }
    }
    if (oldestKey !== undefined) {
      closeQuietly(pool.get(oldestKey))
      pool.delete(oldestKey)
    }
    return true
  }

  /** One Cursor run at a time per agent: `send()` refuses while busy. */
  const lock = async (entry) => {
    const previous = entry.queue ?? Promise.resolve()
    let release
    entry.queue = new Promise(resolve => { release = resolve })
    await previous
    return () => release()
  }

  const refreshCatalog = async (force) => {
    if (!force && catalog !== undefined && Date.now() - catalogAt < 5 * 60_000) return catalog
    const sdk = await loadSdk()
    const apiKey = await resolveApiKey(ctx, config().apiKeyEnv ?? 'CURSOR_API_KEY')
    const list = await sdk.Cursor.models.list(apiKey === undefined ? {} : { apiKey })
    const next = new Map()
    for (const item of list ?? []) {
      const parameters = item.parameters ?? []
      const parameter = parameters.find(entry =>
        entry.id === 'reasoning_effort' || entry.id === 'effort' || entry.id === 'thinking')
      const contextParam = parameters.find(entry => entry.id === 'context')
      next.set(item.id, {
        name: item.displayName ?? item.id,
        description: item.description,
        paramId: parameter?.id,
        values: (parameter?.values ?? []).map(value => value.value),
        contextParamId: contextParam?.id,
        contextValues: (contextParam?.values ?? [])
          .map(value => ({ value: value.value, size: parseWindow(value.value) }))
          .filter(value => value.size !== undefined),
      })
    }
    catalog = next
    catalogAt = Date.now()
    return catalog
  }

  const modelList = (map) => {
    const models = []
    for (const [id, entry] of map ?? []) {
      models.push({ id, name: entry.name, ...entry.description === undefined ? {} : { description: entry.description } })
    }
    if (models.length > 0) return models
    for (const entry of config().models ?? []) models.push({ id: entry.id, name: entry.name ?? entry.id })
    return models.length > 0 ? models : FALLBACK_MODELS
  }

  const reasoningOf = (id, map) => {
    const entry = map?.get(id)
    const overrides = (config().models ?? []).find(m => m.id === id)?.reasoningEfforts
    const keys = overrides !== undefined ? Object.keys(overrides) : undefined
    // A catalog entry without a reasoning parameter (e.g. Composer, Auto)
    // supports no reasoning selection at all; only an unknown model falls back
    // to the generic ladder.
    const ids = keys !== undefined && keys.length > 0
      ? keys
      : entry === undefined
        ? FALLBACK_EFFORTS
        : entry.values ?? []
    return {
      efforts: ids.map(key => ({ id: key, name: key })),
      defaultEffort: ids.includes('medium') ? 'medium' : ids[0],
      paramId: entry?.paramId ?? 'reasoning_effort',
      overrides,
    }
  }

  /**
   * Pick the model's context window: the largest offered size at or below the
   * configured target, else the smallest offered size. Falls back to the
   * configured target when the catalog knows nothing about the model.
   */
  const windowOf = (id, map) => {
    const target = Number(config().contextWindow ?? 256_000)
    const values = map?.get(id)?.contextValues ?? []
    if (values.length === 0) return { size: target }
    const sorted = [...values].sort((a, b) => a.size - b.size)
    const fitting = sorted.filter(value => value.size <= target)
    const chosen = fitting.length > 0 ? fitting[fitting.length - 1] : sorted[0]
    return { paramId: map.get(id).contextParamId, value: chosen.value, size: chosen.size }
  }

  const wireEffort = (reasoning, effort) => {
    const overrides = reasoning.overrides
    if (overrides !== undefined && typeof effort === 'string' && overrides[effort] !== undefined) return overrides[effort]
    return effort
  }

  const adapter = {
    providerInfo: () => ({ id: PROVIDER, name: 'Cursor' }),

    // Defaults mirrored from the LlmAdapter base class: the runtime calls these
    // unconditionally, so a plain adapter object must provide them too.
    providerRetryPolicy: () => undefined,
    imageRequestPricing: () => undefined,
    imageRequestTarget: (provider, model, image) => ({
      width: image.width, height: image.height, maxImageBytes: image.bytes, imageTargetBytes: image.bytes,
    }),
    // `this` is not relied on: the runtime may hold the adapter object and call
    // these as plain functions.
    prepareCall: async (provider, model) => ({
      model: await adapter.resolveModel(provider, model),
      stream: options => adapter.stream(options),
    }),

    async listModels() {
      let map
      try { map = await refreshCatalog(false) } catch { map = undefined }
      return modelList(map).map(model => ({
        provider: PROVIDER,
        id: model.id,
        name: model.name,
        inputModalities: INPUT_MODALITIES,
        ...model.description === undefined ? {} : { description: model.description },
      }))
    },

    async resolveModel(provider, model) {
      let map
      try { map = await refreshCatalog(false) } catch { map = undefined }
      const entry = map?.get(model)
        ?? (config().models ?? []).find(m => m.id === model)
        ?? FALLBACK_MODELS.find(m => m.id === model)
      const reasoning = reasoningOf(model, map)
      return {
        provider,
        id: model,
        name: entry?.name ?? model,
        inputModalities: INPUT_MODALITIES,
        ...entry?.description === undefined ? {} : { description: entry.description },
        context: { contextWindow: windowOf(model, map).size },
        ...reasoning.efforts.length === 0
          ? {}
          : { reasoning: { efforts: reasoning.efforts, defaultEffort: reasoning.defaultEffort } },
      }
    },

    /** Close every parked agent; the plugin disposer calls this. */
    dispose() {
      for (const entry of pool.values()) closeQuietly(entry)
      pool.clear()
    },

    async *stream(options) {
      const sdk = await loadSdk()
      const modelId = options.model
      let map
      try { map = await refreshCatalog(false) } catch { map = undefined }
      const reasoning = reasoningOf(modelId, map)
      const window = windowOf(modelId, map)
      const effort = typeof options.reasoningEffort === 'string' ? options.reasoningEffort : ''
      const params = []
      if (window.paramId !== undefined && window.value !== undefined) {
        params.push({ id: window.paramId, value: window.value })
      }
      if (effort !== '' && reasoning.efforts.length > 0) {
        params.push({ id: reasoning.paramId, value: wireEffort(reasoning, effort) })
      }
      const selection = { id: modelId, params }
      const signature = JSON.stringify(selection)
      // Only ordinary conversation turns use the session pool. Auxiliary calls
      // (title generation, harness-side summarization, …) carry a purpose and a
      // different transcript; they must not evict a warm session agent.
      const sessionKey = options.sessionId === undefined || options.purpose !== undefined
        ? undefined
        : String(options.sessionId)
      const users = userTexts(options)

      sweep()
      const parked = sessionKey === undefined ? undefined : match(sessionKey, users, signature)
      const freshFrom = parked === undefined ? 0 : parked.users.length

      let agent = parked?.agent
      let release
      let textIndex
      let reasoningIndex
      let text = ''
      let thinking = ''
      let usage
      let failure
      let settled = false

      try {
        if (options.signal?.aborted) {
          yield { type: 'finish', reason: { kind: 'aborted', failure: { message: 'aborted', code: 'ABORTED' } } }
          return
        }
        if (agent === undefined) {
          const apiKey = await resolveApiKey(ctx, config().apiKeyEnv ?? 'CURSOR_API_KEY')
          agent = await sdk.Agent.create({
            model: selection,
            ...apiKey === undefined ? {} : { apiKey },
            tools: [],
            local: {
              ...config().cwd ? { cwd: config().cwd } : {},
              settingSources: [],
            },
          })
        }
        if (parked !== undefined) release = await lock(parked)

        const images = await collectImages(ctx, options, freshFrom)
        const prompt = parked === undefined
          ? renderPrompt(options, images.length === 0)
          : users.slice(freshFrom).join('\n\n')
        const run = await agent.send(images.length === 0 ? prompt : { text: prompt, images }, { model: selection })
        const abortRun = () => { void run.cancel().catch(() => {}) }
        options.signal?.addEventListener('abort', abortRun, { once: true })
        try {
          for await (const message of run.stream()) {
            if (options.signal?.aborted) break
            switch (message.type) {
              case 'thinking': {
                if (reasoningIndex === undefined) {
                  reasoningIndex = textIndex === undefined ? 0 : 1
                  yield { type: 'block-start', index: reasoningIndex, blockType: 'reasoning' }
                }
                if (typeof message.text === 'string' && message.text !== '') {
                  thinking += message.text
                  yield { type: 'reasoning-delta', index: reasoningIndex, text: message.text }
                }
                break
              }
              case 'assistant': {
                const merged = (message.message?.content ?? [])
                  .filter(block => block.type === 'text')
                  .map(block => block.text)
                  .join('')
                if (merged !== '') {
                  if (textIndex === undefined) {
                    textIndex = reasoningIndex === undefined ? 0 : 1
                    yield { type: 'block-start', index: textIndex, blockType: 'text' }
                  }
                  text += merged
                  yield { type: 'text-delta', index: textIndex, text: merged }
                }
                break
              }
              case 'usage': {
                usage = message.usage
                break
              }
              case 'summary': {
                // The Cursor agent compacted its own context; the DSH history is
                // not involved, so only surface it as a log line.
                if (message.status === 'completed') {
                  try { ctx.logger?.info?.(`cursor: session context compacted (${message.fallback === true ? 'trimmed transcript' : 'summarized'})`) } catch { /* logging is best effort */ }
                }
                break
              }
              case 'status': {
                if (message.status === 'ERROR') failure = message.message ?? 'the Cursor run failed'
                break
              }
              default:
                break
            }
          }
        } finally {
          options.signal?.removeEventListener('abort', abortRun)
        }

        if (options.signal?.aborted) {
          if (reasoningIndex !== undefined) yield { type: 'block-end', index: reasoningIndex, block: { type: 'reasoning', text: thinking } }
          if (textIndex !== undefined) yield { type: 'block-end', index: textIndex, block: { type: 'text', text } }
          yield { type: 'finish', reason: { kind: 'aborted', failure: { message: 'aborted', code: 'ABORTED' } } }
          return
        }

        let result
        try { result = await run.wait() } catch (error) { failure ??= error?.message ?? String(error) }
        if (text === '' && typeof result?.result === 'string' && result.result.trim() !== '') {
          textIndex ??= reasoningIndex === undefined ? 0 : 1
          yield { type: 'block-start', index: textIndex, blockType: 'text' }
          text = result.result
          yield { type: 'text-delta', index: textIndex, text }
        }
        if (reasoningIndex !== undefined) yield { type: 'block-end', index: reasoningIndex, block: { type: 'reasoning', text: thinking } }
        if (textIndex !== undefined) yield { type: 'block-end', index: textIndex, block: { type: 'text', text } }

        const reported = usage ?? result?.usage
        if (reported !== undefined) {
          // Cursor counts cached prompt tokens inside `inputTokens`, while the
          // harness treats the three counters as disjoint: subtract them back out
          // so the context meter is not billed twice.
          const cacheRead = reported.cacheReadTokens ?? 0
          const cacheWrite = reported.cacheWriteTokens ?? 0
          yield {
            type: 'usage',
            usage: {
              inputTokens: Math.max(0, (reported.inputTokens ?? 0) - cacheRead - cacheWrite),
              outputTokens: reported.outputTokens ?? 0,
              ...reported.totalTokens === undefined ? {} : { totalTokens: reported.totalTokens },
              ...reported.cacheReadTokens === undefined ? {} : { cacheReadTokens: reported.cacheReadTokens },
              ...reported.cacheWriteTokens === undefined ? {} : { cacheWriteTokens: reported.cacheWriteTokens },
              ...reported.reasoningTokens === undefined ? {} : { reasoningTokens: reported.reasoningTokens },
            },
          }
        }
        if (failure !== undefined) {
          yield { type: 'finish', reason: { kind: 'error', failure: { message: failure, code: 'PROVIDER_ERROR' } } }
          return
        }
        // Tools are disabled on the agent, so a run with no assistant text and
        // no streamed reasoning carries nothing: report it instead of a blank reply.
        if (text === '' && thinking === '') {
          failure = 'the Cursor run produced no assistant text'
          yield { type: 'finish', reason: { kind: 'error', failure: { message: failure, code: 'PROVIDER_ERROR' } } }
          return
        }
        settled = true
        if (sessionKey !== undefined) {
          const entry = parked ?? { agent, users, signature }
          entry.users = users
          entry.signature = signature
          if (!adopt(sessionKey, entry)) {
            try { agent.close() } catch { /* already closed */ }
          }
        }
        yield { type: 'finish', reason: { kind: 'stop' } }
      } catch (error) {
        yield { type: 'finish', reason: { kind: 'error', failure: { message: error?.message ?? String(error), code: 'PROVIDER_ERROR' } } }
      } finally {
        if (parked !== undefined) parked.reserved = false
        if (release !== undefined) release()
        if (agent !== undefined) {
          if (sessionKey === undefined) {
            // No session identity: this agent served one request only.
            try { agent.close() } catch { /* already closed */ }
          } else if (!settled) {
            // A failed or aborted run leaves no reusable conversation behind.
            const entry = pool.get(sessionKey)
            if (entry !== undefined && entry.agent === agent) {
              pool.delete(sessionKey)
              closeQuietly(entry)
            } else {
              try { agent.close() } catch { /* already closed */ }
            }
          }
        }
      }
    },
  }
  return adapter
}

/** Register the Cursor route plus its configurable-provider directory entry. */
export function apply(ctx, config) {
  ctx.inject(['settings'], (child) => {
    child.effect(() => child.settings.configure({ auto: false }, ctx.fiber))
  })
  const settingsNs = ctx.fiber?.entry?.options?.id ?? NS
  const adapter = createAdapter(ctx, config)
  ctx.llm.registerAdapter([PROVIDER], adapter)
  ctx.effect(() => () => adapter.dispose())
  ctx.llm.registerConfigurableProviders([{
    provider: PROVIDER,
    displayName: 'Cursor',
    settingsNs,
    settingsPath: [],
  }])
}
