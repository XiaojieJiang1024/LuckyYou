// 统一的后端请求入口。
// VITE_API_BASE 在 .env 中配置，默认直连 http://localhost:8000。
// 后端 app.py 已开启 CORS allow_origins=["*"]，开发期跨域可用。

const BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000'

export const apiBase = BASE

/**
 * 包一层 fetch：自动 JSON 化、对 401 抛出可识别错误、其余非 2xx 抛出带 detail 的错误。
 */
async function request(path, { method = 'GET', query, body, signal } = {}) {
  let url = `${BASE}${path}`
  if (query) {
    const params = new URLSearchParams()
    for (const [k, v] of Object.entries(query)) {
      if (v !== undefined && v !== null) params.append(k, v)
    }
    const qs = params.toString()
    if (qs) url += `?${qs}`
  }

  const opts = { method, signal }
  if (body !== undefined) {
    opts.headers = { 'Content-Type': 'application/json' }
    opts.body = JSON.stringify(body)
  }

  const res = await fetch(url, opts)
  if (res.status === 401) {
    // token 失效 -> 上层据此清登录态并跳登录。
    throw new ApiError('登录已失效，请重新登录', 401)
  }
  if (!res.ok) {
    let detail = `请求失败（${res.status}）`
    try {
      const data = await res.json()
      if (data?.detail) detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)
    } catch { /* 非 JSON 错误体，保留默认提示 */ }
    throw new ApiError(detail, res.status)
  }
  // 部分接口可能返回空体
  const text = await res.text()
  if (!text) return null
  try {
    return JSON.parse(text)
  } catch {
    return text
  }
}

export class ApiError extends Error {
  constructor(message, status) {
    super(message)
    this.status = status
    this.name = 'ApiError'
  }
}

// ── 认证 ──

/** GET /login?username=xxx -> { user_uuid, username, status, message } */
export function login(username) {
  return request('/login', { query: { username } })
}

// ── 会话 ──

/** POST /create_session，body: { token } -> { session_id, status, message } */
export function createSession(token) {
  return request('/create_session', { method: 'POST', body: { token } })
}

/** GET /get_sessions/?token=xxx -> { user_id, sessions: [...] } */
export function getSessions(token) {
  return request('/get_sessions/', { query: { token } })
}

/** GET /get_messages/?token=xxx&session_id=xxx -> [ { user_question, model_answer, ... } ] */
export function getMessages(token, sessionId) {
  return request('/get_messages/', { query: { token, session_id: sessionId } })
}

// ── SSE 流式对话 ──

/**
 * POST /chat_on_docs?session_id=xxx。
 *
 * 注意：该端点同时有两个 Pydantic body 参数——端点的 request: ChatRequest，
 * 以及 get_current_user 依赖里的 body: TokenRequest。FastAPI 在存在多个 body
 * 模型时会自动 embed，因此请求体必须嵌套为 { request: {message}, body: {token} }，
 * 而不是扁平的 { token, message }（否则会 422）。
 *
 * 返回一个异步迭代器，逐个 yield 解析后的 { event, data }。
 */
export async function* chatOnDocs({ token, sessionId, message, signal }) {
  const res = await fetch(`${BASE}/chat_on_docs?session_id=${encodeURIComponent(sessionId)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ request: { message }, body: { token } }),
    signal,
  })

  if (res.status === 401) throw new ApiError('登录已失效，请重新登录', 401)
  if (!res.ok) {
    let detail = `请求失败（${res.status}）`
    try {
      const data = await res.json()
      if (data?.detail) detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)
    } catch { /* ignore */ }
    throw new ApiError(detail, res.status)
  }
  if (!res.body) throw new Error('当前浏览器不支持流式响应')

  const reader = res.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  const flush = (raw) => {
    if (!raw) return null
    let event = 'message'
    const dataLines = []
    for (const line of raw.split('\n')) {
      if (line.startsWith('event:')) event = line.slice(6).trim()
      else if (line.startsWith('data:')) dataLines.push(line.slice(5).replace(/^ /, ''))
    }
    if (dataLines.length === 0) return null
    const dataStr = dataLines.join('\n')
    try {
      return { event, data: JSON.parse(dataStr) }
    } catch {
      return { event, data: dataStr }
    }
  }

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let idx
    // SSE 事件以空行（\n\n）分隔
    while ((idx = buffer.indexOf('\n\n')) !== -1) {
      const parsed = flush(buffer.slice(0, idx))
      buffer = buffer.slice(idx + 2)
      if (parsed) yield parsed
    }
  }
  // 收尾：流结束后若仍有残留，补解析一次
  if (buffer.trim()) {
    const parsed = flush(buffer)
    if (parsed) yield parsed
  }
}
