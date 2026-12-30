import type {
  AIConfigView,
  AIMode,
  ChatSession,
  HealthStatus,
  LabRunMode,
  LabRunResult,
  LabTemplate,
  LessonLoadResponse,
  LessonProgress,
  LessonStub,
  ReasoningEffort,
  ReviewAnswerState,
  RunResult,
  SourceFileInfo,
  SourceLandmark,
  SourceSliceResponse,
} from './types'

async function request<T>(url: string, opts?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(opts?.headers || {}) },
    ...opts,
  })
  const text = await res.text()
  let data: unknown = null
  try {
    data = text ? JSON.parse(text) : null
  } catch {
    data = { error: text || `HTTP ${res.status}` }
  }
  if (!res.ok) {
    const msg =
      data && typeof data === 'object' && 'error' in data && typeof (data as { error: unknown }).error === 'string'
        ? (data as { error: string }).error
        : `请求失败 (${res.status})`
    throw new Error(msg)
  }
  return data as T
}

export const api = {
  health: () => request<HealthStatus>('/api/health'),

  lessons: () =>
    request<{ lessons: LessonStub[]; progress: Record<string, LessonProgress> }>('/api/lessons'),

  lesson: (id: string) => request<LessonLoadResponse>(`/api/lessons/${encodeURIComponent(id)}`),

  progress: () => request<Record<string, LessonProgress>>('/api/progress'),

  saveProgress: (payload: { lesson_id: string; status?: string; files?: Record<string, string> }) =>
    request<{ ok: boolean }>('/api/progress', { method: 'POST', body: JSON.stringify(payload) }),

  runLesson: (payload: { lesson_id: string; files: Record<string, string> }, signal?: AbortSignal) =>
    request<RunResult>('/api/run', { method: 'POST', body: JSON.stringify(payload), signal }),

  quizCheck: (payload: { lesson_id: string; answers: Record<string, string> }) =>
    request<{
      results: Array<{ id: string; correct: boolean | null; expected?: string; explain?: string }>
      pass: number
      total: number
      answered: number
      status?: string
    }>('/api/quiz/check', { method: 'POST', body: JSON.stringify(payload) }),

  reviewCheck: (payload: { lesson_id: string; review_id: string; lines: number[]; category: string }) =>
    request<ReviewAnswerState & { status?: string }>('/api/review/check', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  labTemplates: () => request<{ templates: LabTemplate[] }>('/api/lab/templates'),

  labRun: (payload: { code: string; template_id?: string; language?: 'ascendc' | 'python'; mode?: LabRunMode }, signal?: AbortSignal) =>
    request<LabRunResult>('/api/lab/run', { method: 'POST', body: JSON.stringify(payload), signal }),

  sources: () => request<{ files: SourceFileInfo[]; landmarks: SourceLandmark[] }>('/api/sources'),

  sourceSlice: (name: string, start: number, end: number, q = '') => {
    const params = new URLSearchParams({ start: String(start), end: String(end) })
    if (q.trim()) params.set('q', q.trim())
    return request<SourceSliceResponse>(`/api/source/${encodeURIComponent(name)}?${params.toString()}`)
  },

  listChats: () => request<{ sessions: ChatSession[] }>('/api/chats'),

  upsertChat: (session: ChatSession) =>
    request<{ ok: boolean; session: ChatSession }>(`/api/chats/${encodeURIComponent(session.id)}`, {
      method: 'PUT',
      body: JSON.stringify(session),
    }),

  deleteChat: (id: string) =>
    request<{ ok: boolean }>(`/api/chats/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  getConfig: () => request<AIConfigView>('/api/config'),

  setConfig: (payload: {
    base_url?: string
    model?: string
    api_key?: string
    clear_key?: boolean
    reasoning_effort?: ReasoningEffort
    context_window?: number
  }) => request<AIConfigView>('/api/config', { method: 'POST', body: JSON.stringify(payload) }),

  testConfig: (payload: {
    base_url?: string
    model?: string
    api_key?: string
    reasoning_effort?: ReasoningEffort
  }) =>
    request<{ ok: boolean; error?: string; reply?: string; latency_ms?: number; model?: string; base_url?: string }>(
      '/api/config/test',
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  listModels: (payload: { base_url?: string; api_key?: string }) =>
    request<{ ok: boolean; models: string[]; error?: string; base_url?: string }>('/api/config/models', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
}

export interface AskStreamPayload {
  lesson_id?: string
  context_kind?: 'lesson' | 'lab' | 'source' | 'zen'
  include_lesson?: boolean
  question: string
  history: Array<{ role: 'user' | 'assistant'; content: string }>
  code?: string
  output?: string
  mode: AIMode
  model?: string
  reasoning_effort?: ReasoningEffort
  source_ref?: string
  source_snippet?: string
}

export interface AskStreamCallbacks {
  onMeta?: (meta: { model?: string; mode?: string }) => void
  onThinking?: (chunk: string) => void
  onDelta?: (chunk: string) => void
  onDone?: (info: { ok?: boolean; finish_reason?: string; truncated?: boolean }) => void
  onError?: (message: string) => void
}

export async function askAIStream(
  payload: AskStreamPayload,
  callbacks: AskStreamCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch('/api/ask/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(payload),
    signal,
  })
  if (!res.ok) {
    const text = await res.text()
    let msg = `AI 请求失败 (${res.status})`
    try {
      const parsed = JSON.parse(text)
      if (parsed?.error) msg = parsed.error
    } catch {
      if (text) msg = text
    }
    throw new Error(msg)
  }
  if (!res.body) throw new Error('浏览器不支持流式响应读取')

  const reader = res.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buf = ''

  const flushBlock = (block: string) => {
    const lines = block.split('\n')
    let eventName = 'message'
    const dataLines: string[] = []
    for (const raw of lines) {
      const line = raw.replace(/\r$/, '')
      if (line.startsWith('event:')) eventName = line.slice(6).trim()
      else if (line.startsWith('data:')) dataLines.push(line.slice(5).trimStart())
    }
    if (!dataLines.length) return
    const rawData = dataLines.join('\n')
    let parsed: Record<string, unknown> = {}
    try {
      parsed = JSON.parse(rawData)
    } catch {
      parsed = { text: rawData }
    }
    if (eventName === 'meta') callbacks.onMeta?.(parsed as { model?: string; mode?: string })
    else if (eventName === 'thinking') callbacks.onThinking?.(String(parsed.text || ''))
    else if (eventName === 'delta') callbacks.onDelta?.(String(parsed.text || ''))
    else if (eventName === 'done') callbacks.onDone?.(parsed as { ok?: boolean; finish_reason?: string; truncated?: boolean })
    else if (eventName === 'error') callbacks.onError?.(String(parsed.error || '流式输出中断'))
  }

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })
    let idx = buf.indexOf('\n\n')
    while (idx !== -1) {
      const block = buf.slice(0, idx)
      buf = buf.slice(idx + 2)
      if (block.trim()) flushBlock(block)
      idx = buf.indexOf('\n\n')
    }
  }
  if (buf.trim()) flushBlock(buf)
}
