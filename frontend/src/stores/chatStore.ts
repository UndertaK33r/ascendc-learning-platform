import { computed, reactive, ref } from 'vue'
import { dialog, toast } from 'dou-ui'
import type { AIMode, ChatEntry, ChatSession, ReasoningEffort } from '@/types'
import { api, askAIStream } from '@/api'

export interface ChatContextState {
  kind: 'lesson' | 'lab' | 'source' | 'zen'
  key: string
  label: string
  lessonId: string
  lessonTitle: string
  code: string
  codeFilename: string
  output: string
  sourceRef: string
  sourceSnippet: string
  selection: { text: string; startLine: number; endLine: number } | null
}

const sessions = ref<ChatSession[]>([])
const activeSessionId = ref<string>('')
const mode = ref<AIMode>('tutor')
const streaming = ref(false)
const loaded = ref(false)

const activeModel = ref('')
const availableModels = ref<string[]>([])
const loadingModels = ref(false)
const modelsError = ref('')
const reasoningEffort = ref<ReasoningEffort>('')
const contextWindow = ref(131072)
const hasKey = ref(false)
const configLoaded = ref(false)

const includeLesson = ref(true)
const includeCode = ref(true)
const includeOutput = ref(false)

const context = reactive<ChatContextState>({
  kind: 'lesson',
  key: 'lesson:home',
  label: '系统实训平台',
  lessonId: '',
  lessonTitle: '',
  code: '',
  codeFilename: '',
  output: '',
  sourceRef: '',
  sourceSnippet: '',
  selection: null,
})

let abortCtrl: AbortController | null = null

function genId() {
  return `chat_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`
}

export function useChatStore() {
  const activeSession = computed<ChatSession | null>(
    () => sessions.value.find((s) => s.id === activeSessionId.value) || null,
  )

  const contextBreakdown = computed(() => {
    const sys = 600
    let history = 0
    const s = activeSession.value
    if (s) {
      for (const m of s.messages.slice(-80)) {
        history += (m.content || '').length
      }
    }
    const lesson = includeLesson.value && context.kind === 'lesson' && context.lessonId ? 6500 : 0
    const code = context.selection
      ? context.selection.text.length
      : includeCode.value && context.code
        ? Math.min(context.code.length, 32000)
        : 0
    const output = includeOutput.value && context.output ? Math.min(context.output.length, 16000) : 0
    const source = context.sourceSnippet ? Math.min(context.sourceSnippet.length, 16000) : 0
    const toTok = (n: number) => Math.round(n / 1.8)
    return {
      history: toTok(history),
      lesson: toTok(lesson),
      code: toTok(code),
      output: toTok(output),
      source: toTok(source),
      total: toTok(sys + history + lesson + code + output + source),
      codeTruncated: !context.selection && includeCode.value && context.code.length > 32000,
      outputTruncated: includeOutput.value && context.output.length > 16000,
    }
  })

  const estimatedTokens = computed(() => contextBreakdown.value.total)

  async function loadConfig(force = false) {
    if (configLoaded.value && !force) return
    try {
      const cfg = await api.getConfig()
      activeModel.value = cfg.model || ''
      reasoningEffort.value = cfg.reasoning_effort || ''
      contextWindow.value = cfg.context_window && cfg.context_window > 0 ? cfg.context_window : 131072
      hasKey.value = !!cfg.has_key
      configLoaded.value = true
    } catch {
      /* ignore */
    }
  }

  async function fetchModels(opts?: { baseUrl?: string; apiKey?: string; silent?: boolean }): Promise<string[]> {
    loadingModels.value = true
    modelsError.value = ''
    try {
      const res = await api.listModels({
        base_url: opts?.baseUrl,
        api_key: opts?.apiKey,
      })
      if (res.ok) {
        availableModels.value = res.models || []
        if (!opts?.silent) {
          toast.success(`已拉取 ${availableModels.value.length} 个可用模型`)
        }
        return availableModels.value
      }
      modelsError.value = res.error || '拉取模型列表失败'
      if (!opts?.silent) toast.warning(modelsError.value)
      return []
    } catch (e) {
      modelsError.value = (e as Error).message
      if (!opts?.silent) toast.danger(modelsError.value)
      return []
    } finally {
      loadingModels.value = false
    }
  }

  async function loadSessions(force = false) {
    if (loaded.value && !force) return
    try {
      const res = await api.listChats()
      sessions.value = (res.sessions || []).sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0))
      if (!activeSessionId.value && sessions.value.length) {
        activeSessionId.value = sessions.value[0]!.id
      }
      loaded.value = true
    } catch {
      /* ignore */
    }
  }

  function updateContext(patch: Partial<ChatContextState>) {
    Object.assign(context, patch)
  }

  function abortStream() {
    if (abortCtrl) {
      abortCtrl.abort()
      abortCtrl = null
    }
    streaming.value = false
  }

  function createSession(): ChatSession {
    abortStream()
    const existingEmpty = sessions.value.find((s) => !s.messages.length && s.context_key === context.key)
    if (existingEmpty) {
      activeSessionId.value = existingEmpty.id
      return existingEmpty
    }
    const s: ChatSession = {
      id: genId(),
      title: '新对话',
      context_kind: context.kind,
      context_key: context.key,
      context_label: context.label,
      mode: mode.value,
      updated_at: Date.now(),
      messages: [],
    }
    sessions.value.unshift(s)
    activeSessionId.value = s.id
    return s
  }

  function selectSession(id: string) {
    abortStream()
    activeSessionId.value = id
    const hit = sessions.value.find((s) => s.id === id)
    if (hit?.mode) mode.value = hit.mode
  }

  async function persistSession(s: ChatSession) {
    try {
      await api.upsertChat(s)
    } catch {
      /* ignore */
    }
  }

  async function renameSession(id: string, nextTitle: string) {
    const s = sessions.value.find((item) => item.id === id)
    const trimmed = nextTitle.trim().slice(0, 80)
    if (!s || !trimmed || s.title === trimmed) return
    s.title = trimmed
    s.updated_at = Date.now()
    await persistSession(s)
  }

  async function promptRenameSession(id: string) {
    const s = sessions.value.find((item) => item.id === id)
    if (!s) return
    const next = await dialog.prompt({
      title: '重命名对话',
      defaultValue: s.title,
      placeholder: '输入新的会话标题',
    })
    if (typeof next === 'string' && next.trim()) {
      await renameSession(id, next)
    }
  }

  async function confirmDeleteSession(id: string) {
    const s = sessions.value.find((item) => item.id === id)
    if (!s) return
    const ok = await dialog.confirm({
      title: '删除这条对话？',
      content: `「${s.title || '未命名会话'}」里的全部 ${s.messages.length} 条记录将被永久删除。`,
      tone: 'danger',
      confirmText: '确认删除',
    })
    if (!ok) return
    try {
      await api.deleteChat(id)
      sessions.value = sessions.value.filter((item) => item.id !== id)
      if (activeSessionId.value === id) {
        activeSessionId.value = sessions.value[0]?.id || ''
      }
      toast('已删除历史会话')
    } catch (e) {
      toast.danger((e as Error).message)
    }
  }

  function exportSessionMd(id?: string) {
    const s = id ? sessions.value.find((item) => item.id === id) : activeSession.value
    if (!s || !s.messages.length) {
      toast('当前会话还没有内容可导出')
      return
    }
    const lines = [`# ${s.title || 'AI 伴学笔记'}`, '', `> 上下文：${s.context_label || '系统实训平台'}`, '']
    for (const m of s.messages) {
      lines.push(m.role === 'user' ? '## 提问' : `## AI 助教 (${m.model || ''})`, '')
      if (m.thinking) lines.push('<details><summary>思考过程</summary>', '', m.thinking, '', '</details>', '')
      lines.push(m.content || '', '')
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${(s.title || 'study-ai-note').replace(/[\\/:*?"<>|]/g, '_')}.md`
    a.click()
    URL.revokeObjectURL(url)
    toast.success('已导出 Markdown 学习笔记')
  }

  async function sendMessage(rawQuestion: string) {
    const question = rawQuestion.trim()
    if (!question || streaming.value) return

    let session = activeSession.value
    if (!session) session = createSession()

    if (!session.messages.length || session.title === '新对话') {
      session.title = question.slice(0, 32)
    }
    session.mode = mode.value
    session.context_kind = context.kind
    session.context_key = context.key
    session.context_label = context.label

    const historyPayload = session.messages
      .filter((m) => m.content && !m.error)
      .slice(-80)
      .map((m) => ({ role: m.role, content: m.content }))

    session.messages.push({ role: 'user', content: question, ts: Date.now() })
    const assistantMsg = reactive<ChatEntry>({
      role: 'assistant',
      content: '',
      thinking: '',
      model: activeModel.value || undefined,
      mode: mode.value,
      ts: Date.now(),
    })
    session.messages.push(assistantMsg)
    session.updated_at = Date.now()

    const codeToSend = context.selection
      ? `// 选中代码段（${context.codeFilename || 'code'} 行 ${context.selection.startLine}-${context.selection.endLine}）\n${context.selection.text}`
      : includeCode.value
        ? context.code
        : ''

    streaming.value = true
    abortCtrl = new AbortController()
    try {
      await askAIStream(
        {
          lesson_id: context.lessonId,
          context_kind: context.kind,
          include_lesson: includeLesson.value && context.kind === 'lesson',
          question,
          history: historyPayload,
          code: codeToSend,
          output: includeOutput.value ? context.output : '',
          mode: mode.value,
          model: activeModel.value || undefined,
          reasoning_effort: reasoningEffort.value || undefined,
          source_ref: context.sourceRef,
          source_snippet: context.sourceSnippet,
        },
        {
          onMeta(m) {
            if (m.model) assistantMsg.model = m.model
          },
          onThinking(chunk) {
            assistantMsg.thinking = (assistantMsg.thinking || '') + chunk
          },
          onDelta(chunk) {
            assistantMsg.content += chunk
          },
          onDone(info) {
            assistantMsg.truncated = !!info.truncated
          },
          onError(msg) {
            assistantMsg.error = msg
          },
        },
        abortCtrl.signal,
      )
    } catch (e) {
      if ((e as Error).name === 'AbortError') {
        assistantMsg.aborted = true
      } else {
        assistantMsg.error = (e as Error).message
      }
    } finally {
      streaming.value = false
      abortCtrl = null
      session.updated_at = Date.now()
      await persistSession(session)
    }
  }

  return {
    sessions,
    activeSessionId,
    activeSession,
    mode,
    streaming,
    activeModel,
    availableModels,
    loadingModels,
    modelsError,
    reasoningEffort,
    contextWindow,
    hasKey,
    includeLesson,
    includeCode,
    includeOutput,
    context,
    contextBreakdown,
    estimatedTokens,
    loadConfig,
    fetchModels,
    loadSessions,
    updateContext,
    createSession,
    selectSession,
    renameSession,
    promptRenameSession,
    confirmDeleteSession,
    exportSessionMd,
    sendMessage,
    abortStream,
  }
}
