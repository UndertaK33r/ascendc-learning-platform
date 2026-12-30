<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import type { ChatAttachment, ChatSuggestion } from 'dou-ui'
import type { AIMode, ChatEntry, ReasoningEffort } from '@/types'
import { useChatStore } from '@/stores/chatStore'
import {
  CheckIcon,
  CloseIcon,
  CodeIcon,
  CpuIcon,
  DownloadIcon,
  EditIcon,
  FileCodeIcon,
  HistoryIcon,
  MaximizeIcon,
  MoreHorizontalIcon,
  PanelRightIcon,
  PlusIcon,
  RefreshIcon,
  SearchIcon,
  ShieldCheckIcon,
  SparklesIcon,
  TrashIcon,
} from '@dou-ui/icons'

const props = withDefaults(
  defineProps<{
    mode: 'page' | 'drawer'
    docked?: boolean
  }>(),
  { docked: true },
)

const emit = defineEmits<{
  openFullPage: []
  toggleDock: []
  close: []
}>()

const store = useChatStore()
const draft = ref('')
const historyFilter = ref<'all' | 'context'>('all')
const historySearch = ref('')
const drawerHistoryOpen = ref(false)
const modelMenuOpen = ref(false)
const modelSearch = ref('')
const customModelInput = ref('')

onMounted(() => {
  store.loadConfig()
})

const modeOptions = [
  { value: 'tutor', label: '讲解' },
  { value: 'socratic', label: '引导' },
  { value: 'review', label: '审视' },
]

const effortOptions: Array<{ value: ReasoningEffort; label: string }> = [
  { value: '', label: '默认' },
  { value: 'low', label: '低' },
  { value: 'medium', label: '中' },
  { value: 'high', label: '高' },
]

const isHardwareContext = computed(() => {
  const hint = `${store.context.kind} ${store.context.lessonId} ${store.context.lessonTitle} ${store.context.codeFilename}`.toLowerCase()
  return store.context.kind === 'lab' || /(ascend|cann|910b|gmm|kernel\.cpp|kernel\.asc)/.test(hint)
})

const cardSuggestions = computed<ChatSuggestion[]>(() => {
  if (isHardwareContext.value) {
    return [
      {
        label: '拆解本课实现步骤',
        description: '按硬件约束、API 参数与数据流说明写法',
        value: '请结合当前课程讲义和硬件约束，按步骤说明核心实现逻辑与容易出错的参数细节。',
        icon: CpuIcon,
      },
      {
        label: '逐行审视当前代码',
        description: '排查 32B 对齐、片上容量、同步配对与尾块边界',
        value: '请逐行审视我当前的代码，重点检查 32B 对齐、片上缓冲容量、流水同步配对与尾块边界。',
        icon: ShieldCheckIcon,
      },
      {
        label: '分析访存与流水瓶颈',
        description: '定位搬运/计算耗时与缓冲复用问题',
        value: '请分析我当前实现的数据搬运、双缓冲重叠与片上缓冲复用情况，指出主要瓶颈与具体改进步骤。',
        icon: CodeIcon,
      },
      {
        label: '面试追问演练',
        description: '围绕当前主题生成 3 道深挖工程细节的问题',
        value: '请围绕当前课程涉及的硬件约束和代码细节，提出 3 道面试追问并给出要点。',
        icon: SparklesIcon,
      },
    ]
  }
  return [
    {
      label: '拆解核心原理',
      description: '直述关键数据结构、公式与边界条件',
      value: '请直接拆解当前课程的核心原理、关键公式与主要工程权衡。',
      icon: CpuIcon,
    },
    {
      label: '逐行审视当前代码',
      description: '排查逻辑漏洞、边界条件与复杂度隐患',
      value: '请逐行审视我当前的代码，指出潜在缺陷、边界遗漏和可改进之处。',
      icon: ShieldCheckIcon,
    },
    {
      label: '性能与复杂度分析',
      description: '定位时间/空间瓶颈并给出优化思路',
      value: '请分析当前实现的时间与空间复杂度瓶颈，并给出具体优化建议。',
      icon: CodeIcon,
    },
    {
      label: '面试追问演练',
      description: '围绕当前主题生成 3 道深挖问题与要点',
      value: '请围绕当前主题提出 3 道深挖工程细节的面试追问，并给出答题要点。',
      icon: SparklesIcon,
    },
  ]
})

const slashCommands = computed(() => [
  { value: 'review', label: '/审视', description: '逐行审查当前代码与潜在缺陷', icon: ShieldCheckIcon },
  { value: 'perf', label: '/调优', description: '分析性能瓶颈与优化策略', icon: CpuIcon },
  { value: 'edge', label: '/边界', description: '排查边界输入、异常分支与数值精度陷阱', icon: FileCodeIcon },
  { value: 'interview', label: '/面试', description: '生成 3 道深挖追问与答题要点', icon: SparklesIcon },
])

const filteredSessions = computed(() => {
  const q = historySearch.value.trim().toLowerCase()
  return store.sessions.value
    .filter((s) => (historyFilter.value === 'context' ? s.context_key === store.context.key : true))
    .filter((s) => !q || (s.title || '').toLowerCase().includes(q) || (s.context_label || '').toLowerCase().includes(q))
    .slice()
    .sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0))
})

const filteredModels = computed(() => {
  const q = modelSearch.value.trim().toLowerCase()
  const list = store.availableModels.value
  if (!q) return list
  return list.filter((id) => id.toLowerCase().includes(q))
})

const contextTooltip = computed(() => {
  const bd = store.contextBreakdown.value
  const parts = [
    `历史 ${bd.history}`,
    bd.lesson ? `讲义 ${bd.lesson}` : '',
    bd.code ? `代码 ${bd.code}${bd.codeTruncated ? '(截断)' : ''}` : '',
    bd.output ? `输出 ${bd.output}${bd.outputTruncated ? '(头尾保留)' : ''}` : '',
    bd.source ? `源码 ${bd.source}` : '',
  ].filter(Boolean)
  return `估算上下文约 ${bd.total} / ${store.contextWindow.value} tokens（${parts.join(' · ')}）`
})

const shortModelLabel = computed(() => {
  const m = store.activeModel.value || '未设模型'
  return m.length > 22 ? `${m.slice(0, 20)}…` : m
})

const contextAttachments = computed<ChatAttachment[]>(() => {
  const list: ChatAttachment[] = []
  if (store.includeLesson.value && store.context.kind === 'lesson' && store.context.lessonId) {
    list.push({
      uid: 'ctx-lesson',
      name: `讲义 · ${store.context.lessonTitle || store.context.lessonId}`,
      type: 'text/markdown',
    })
  }
  if (store.context.selection) {
    list.push({
      uid: 'ctx-selection',
      name: `选区 · ${store.context.codeFilename || 'code'} L${store.context.selection.startLine}-${store.context.selection.endLine}`,
      size: store.context.selection.text.length,
      type: 'text/x-c++src',
    })
  } else if (store.includeCode.value && store.context.code) {
    list.push({
      uid: 'ctx-code',
      name: `代码 · ${store.context.codeFilename || 'kernel.cpp'}`,
      size: store.context.code.length,
      type: 'text/x-c++src',
    })
  }
  if (store.includeOutput.value && store.context.output) {
    list.push({
      uid: 'ctx-output',
      name: '运行/编译诊断日志',
      size: store.context.output.length,
      type: 'text/plain',
    })
  }
  if (store.context.sourceSnippet) {
    list.push({
      uid: 'ctx-source',
      name: `参考源码 · ${store.context.sourceRef || 'kernel.asc'}`,
      size: store.context.sourceSnippet.length,
      type: 'text/x-c++src',
    })
  }
  return list
})

function onAttachmentsChange(next: ChatAttachment[]) {
  const kept = new Set(next.map((a) => a.uid))
  if (!kept.has('ctx-lesson')) store.includeLesson.value = false
  if (!kept.has('ctx-code')) store.includeCode.value = false
  if (!kept.has('ctx-output')) store.includeOutput.value = false
  if (!kept.has('ctx-selection')) store.context.selection = null
  if (!kept.has('ctx-source')) {
    store.context.sourceSnippet = ''
    store.context.sourceRef = ''
  }
}

function messageParts(msg: ChatEntry, isLast: boolean) {
  const parts: Array<
    | { type: 'reasoning'; text: string; streaming?: boolean }
    | { type: 'text'; text: string; streaming?: boolean }
  > = []
  if (msg.thinking) {
    parts.push({ type: 'reasoning', text: msg.thinking, streaming: store.streaming.value && isLast && !msg.content })
  }
  parts.push({
    type: 'text',
    text: msg.error ? `> 请求错误：${msg.error}` : msg.content,
    streaming: store.streaming.value && isLast,
  })
  return parts
}

function submitText(v?: string) {
  const txt = (v ?? draft.value).trim()
  if (!txt) return
  draft.value = ''
  store.sendMessage(txt)
}

function onSlashCommand(opt: { value: string }) {
  const found = cardSuggestions.value.find(
    (_c, idx) =>
      (opt.value === 'review' && idx === 1) ||
      (opt.value === 'perf' && idx === 2) ||
      (opt.value === 'interview' && idx === 3),
  )
  if (found?.value) return submitText(found.value)
  if (opt.value === 'edge') {
    return submitText('请系统梳理当前实现中边界输入、异常分支、对齐尾块与数值精度方面的常见陷阱与防护写法。')
  }
}

function onSessionAction(action: string | number | undefined, id: string) {
  if (action === 'rename') store.promptRenameSession(id)
  else if (action === 'export') store.exportSessionMd(id)
  else if (action === 'delete') store.confirmDeleteSession(id)
}

async function openModelPicker() {
  modelMenuOpen.value = !modelMenuOpen.value
  if (modelMenuOpen.value && store.hasKey.value && !store.availableModels.value.length) {
    await store.fetchModels({ silent: true })
  }
}

function pickModel(id: string) {
  const clean = id.trim()
  if (!clean) return
  store.activeModel.value = clean
  modelMenuOpen.value = false
  modelSearch.value = ''
  customModelInput.value = ''
}
</script>

<template>
  <div :class="mode === 'page' ? 'chat-page' : 'chat-drawer-wrap'">
    <!-- Left History Rail (Standalone Full-Page Mode) -->
    <aside v-if="mode === 'page'" class="chat-page-side">
      <DouButton variant="outline" block @click="store.createSession()">
        <template #leading><DouIcon><PlusIcon /></DouIcon></template>
        新对话
      </DouButton>

      <DouInput v-model="historySearch" size="sm" clearable placeholder="搜索历史对话…">
        <template #leading><DouIcon><SearchIcon /></DouIcon></template>
      </DouInput>

      <DouSegmentedControl
        v-model="historyFilter"
        size="sm"
        block
        :options="[
          { value: 'all', label: `全部 (${store.sessions.value.length})` },
          { value: 'context', label: '当前上下文' },
        ]"
      />

      <div style="flex: 1 1 auto; min-height: 0; overflow-y: auto; display: flex; flex-direction: column; gap: 3px;">
        <div
          v-for="s in filteredSessions"
          :key="s.id"
          class="hist-row"
          :class="{ 'is-current': s.id === store.activeSessionId.value }"
          @click="store.selectSession(s.id)"
        >
          <div style="flex: 1; min-width: 0;">
            <div class="hist-title">
              <DouHighlight v-if="historySearch.trim()" :text="s.title || '未命名对话'" :keywords="historySearch.trim()" />
              <span v-else>{{ s.title || '未命名对话' }}</span>
            </div>
            <div class="faint" style="font-size: 11px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
              {{ s.context_label || '通用' }} · {{ s.messages.length }} 条
            </div>
          </div>

          <div @click.stop>
            <DouDropdown placement="bottom-end" @select="(act) => onSessionAction(act, s.id)">
              <DouButton variant="ghost" size="xs" aria-label="更多操作">
                <DouIcon><MoreHorizontalIcon /></DouIcon>
              </DouButton>
              <template #menu>
                <DouDropdownItem value="rename">
                  <template #prefix><DouIcon><EditIcon /></DouIcon></template>
                  重命名
                </DouDropdownItem>
                <DouDropdownItem value="export">
                  <template #prefix><DouIcon><DownloadIcon /></DouIcon></template>
                  导出 Markdown
                </DouDropdownItem>
                <DouDropdownItem value="delete" tone="danger" divided>
                  <template #prefix><DouIcon><TrashIcon /></DouIcon></template>
                  删除对话
                </DouDropdownItem>
              </template>
            </DouDropdown>
          </div>
        </div>

        <DouEmpty v-if="!filteredSessions.length" size="sm" title="暂无历史对话" />
      </div>
    </aside>

    <!-- Main Chat Area -->
    <main class="chat-page-main">
      <!-- Compact Single-Row Header -->
      <header class="chat-head">
        <div class="chat-head-left">
          <template v-if="mode === 'drawer'">
            <DouTooltip :content="drawerHistoryOpen ? '收起历史' : '切换历史对话'">
              <DouButton
                size="xs"
                :variant="drawerHistoryOpen ? 'soft' : 'ghost'"
                aria-label="历史对话"
                @click="drawerHistoryOpen = !drawerHistoryOpen"
              >
                <DouIcon><HistoryIcon /></DouIcon>
              </DouButton>
            </DouTooltip>
            <DouTooltip content="新建对话">
              <DouButton size="xs" variant="ghost" aria-label="新建对话" @click="store.createSession()">
                <DouIcon><PlusIcon /></DouIcon>
              </DouButton>
            </DouTooltip>
          </template>

          <DouEditable
            v-if="store.activeSession.value"
            :model-value="store.activeSession.value.title"
            placeholder="未命名对话"
            style="font-weight: 600; font-size: 13px; min-width: 0; flex: 1;"
            @update:model-value="(v) => store.activeSession.value && store.renameSession(store.activeSession.value.id, String(v))"
          />
          <span v-else style="font-weight: 600; font-size: 13px;">AI 助教</span>
        </div>

        <div class="chat-head-right">
          <DouTooltip :content="contextTooltip">
            <DouChatContextMeter :used="store.estimatedTokens.value" :total="store.contextWindow.value" show-label />
          </DouTooltip>

          <DouTooltip content="导出为 Markdown">
            <DouButton size="xs" variant="ghost" aria-label="导出笔记" @click="store.exportSessionMd()">
              <DouIcon><DownloadIcon /></DouIcon>
            </DouButton>
          </DouTooltip>

          <template v-if="mode === 'drawer'">
            <DouTooltip :content="props.docked ? '切换为浮层抽屉' : '停靠到右侧并排'">
              <DouButton
                size="xs"
                :variant="props.docked ? 'soft' : 'ghost'"
                aria-label="切换停靠模式"
                @click="emit('toggleDock')"
              >
                <DouIcon><PanelRightIcon /></DouIcon>
              </DouButton>
            </DouTooltip>
            <DouTooltip content="全屏打开">
              <DouButton size="xs" variant="ghost" aria-label="全屏展开" @click="emit('openFullPage')">
                <DouIcon><MaximizeIcon /></DouIcon>
              </DouButton>
            </DouTooltip>
            <DouTooltip content="收起面板 (⌘J)">
              <DouButton size="xs" variant="ghost" aria-label="关闭" @click="emit('close')">
                <DouIcon><CloseIcon /></DouIcon>
              </DouButton>
            </DouTooltip>
          </template>
        </div>
      </header>

      <!-- Drawer-mode compact history sheet -->
      <div v-if="mode === 'drawer' && drawerHistoryOpen" class="drawer-hist-panel">
        <div style="display: flex; gap: 6px;">
          <DouInput v-model="historySearch" size="sm" clearable placeholder="搜索历史会话…" style="flex: 1;">
            <template #leading><DouIcon><SearchIcon /></DouIcon></template>
          </DouInput>
          <DouSegmentedControl
            v-model="historyFilter"
            size="sm"
            :options="[
              { value: 'all', label: '全部' },
              { value: 'context', label: '本页' },
            ]"
          />
        </div>
        <div style="max-height: 210px; overflow-y: auto; display: flex; flex-direction: column; gap: 2px;">
          <div
            v-for="s in filteredSessions"
            :key="s.id"
            class="hist-row"
            :class="{ 'is-current': s.id === store.activeSessionId.value }"
            @click="store.selectSession(s.id); drawerHistoryOpen = false"
          >
            <div style="flex: 1; min-width: 0;">
              <div class="hist-title">{{ s.title || '未命名对话' }}</div>
              <div class="faint" style="font-size: 10.5px;">{{ s.context_label || '通用' }} · {{ s.messages.length }} 条</div>
            </div>
            <div style="display: flex; gap: 2px;" @click.stop>
              <DouButton size="xs" variant="ghost" @click="store.promptRenameSession(s.id)">
                <DouIcon><EditIcon /></DouIcon>
              </DouButton>
              <DouButton size="xs" variant="ghost" tone="danger" @click="store.confirmDeleteSession(s.id)">
                <DouIcon><TrashIcon /></DouIcon>
              </DouButton>
            </div>
          </div>
          <DouEmpty v-if="!filteredSessions.length" size="sm" title="暂无匹配对话" />
        </div>
      </div>

      <!-- Empty Welcome View -->
      <div v-if="!store.activeSession.value || !store.activeSession.value.messages.length" class="chat-welcome">
        <div style="text-align: center;">
          <h2 style="margin: 0 0 6px; font-size: 18px; font-weight: 600;">AI 学习助教</h2>
          <p class="muted" style="margin: 0; font-size: 12.5px;">
            {{ store.context.label }} · 上下文窗口 {{ Math.round(store.contextWindow.value / 1024) }}K
          </p>
        </div>

        <DouChatSuggestions
          variant="card"
          :columns="mode === 'page' ? 2 : 1"
          :items="cardSuggestions"
          title="常用提问"
          style="width: 100%;"
          @select="(v) => submitText(v)"
        />
      </div>

      <!-- Active Conversation Thread -->
      <div v-else class="chat-list-wrap">
        <DouChatList auto-scroll show-scroll-button style="height: 100%;">
          <DouChatMessage
            v-for="(msg, idx) in store.activeSession.value.messages"
            :key="`${store.activeSession.value.id}-${idx}`"
            :sender="msg.role === 'user' ? 'user' : 'assistant'"
            :parts="messageParts(msg, idx === store.activeSession.value.messages.length - 1)"
            :loading="
              msg.role === 'assistant' &&
              store.streaming.value &&
              idx === store.activeSession.value.messages.length - 1 &&
              !msg.content &&
              !msg.thinking
            "
            markdown
            copyable
          />

          <div
            v-if="store.streaming.value && !store.activeSession.value.messages.at(-1)?.content"
            style="padding: 4px 12px 10px;"
          >
            <DouShimmer>正在结合当前上下文生成回复…</DouShimmer>
          </div>

          <div
            v-if="!store.streaming.value && store.activeSession.value.messages.at(-1)?.truncated"
            style="padding: 6px 0 12px;"
          >
            <DouButton
              size="xs"
              variant="outline"
              tone="primary"
              @click="submitText('请从上次中断处继续输出剩余内容。')"
            >
              触达单轮原生上限 · 点击继续生成
            </DouButton>
          </div>
        </DouChatList>
      </div>

      <!-- Unified Sleek Bottom Composer Dock -->
      <div class="chat-composer-wrap">
        <!-- Context toggles + active attachments -->
        <div class="composer-ctx-row">
          <div style="display: flex; align-items: center; gap: 5px; flex-wrap: wrap;">
            <DouCheckTag v-if="store.context.kind === 'lesson'" v-model:checked="store.includeLesson.value" size="sm" tone="primary">
              讲义
            </DouCheckTag>
            <DouCheckTag v-if="store.context.code" v-model:checked="store.includeCode.value" size="sm" tone="primary">
              代码
            </DouCheckTag>
            <DouCheckTag v-if="store.context.output" v-model:checked="store.includeOutput.value" size="sm" tone="primary">
              输出
            </DouCheckTag>
          </div>
          <DouSegmentedControl
            :model-value="store.mode.value"
            :options="modeOptions"
            size="sm"
            @update:model-value="(v) => (store.mode.value = v as AIMode)"
          />
        </div>

        <DouChatAttachments
          v-if="contextAttachments.length"
          :model-value="contextAttachments"
          removable
          @update:model-value="onAttachmentsChange"
        />

        <!-- Inline pop-up model switcher -->
        <div v-if="modelMenuOpen" class="model-pop">
          <div class="model-pop-head">
            <DouInput v-model="modelSearch" size="sm" clearable placeholder="搜索已拉取的模型…" style="flex: 1;" />
            <DouTooltip content="重新拉取上游模型">
              <DouButton size="xs" variant="outline" :loading="store.loadingModels.value" @click="store.fetchModels()">
                <DouIcon><RefreshIcon /></DouIcon>
              </DouButton>
            </DouTooltip>
            <DouButton size="xs" variant="ghost" @click="modelMenuOpen = false">
              <DouIcon><CloseIcon /></DouIcon>
            </DouButton>
          </div>
          <div class="model-pop-list">
            <button
              v-for="id in filteredModels"
              :key="id"
              type="button"
              class="model-pop-opt"
              :class="{ 'is-active': id === store.activeModel.value }"
              @click="pickModel(id)"
            >
              <span class="mono" style="font-size: 11.5px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">{{ id }}</span>
              <DouIcon v-if="id === store.activeModel.value" style="flex-shrink: 0; color: var(--dou-color-primary);"><CheckIcon /></DouIcon>
            </button>
            <div v-if="!filteredModels.length" class="faint" style="padding: 8px; font-size: 11.5px; text-align: center;">
              {{ store.modelsError.value || '暂无拉取结果，可在下方手动输入模型名' }}
            </div>
          </div>
          <div class="model-pop-foot">
            <DouInput
              v-model="customModelInput"
              size="sm"
              placeholder="自定义模型名，回车应用"
              style="flex: 1;"
              @keyup.enter="pickModel(customModelInput)"
            />
            <DouButton size="xs" variant="solid" :disabled="!customModelInput.trim()" @click="pickModel(customModelInput)">
              使用
            </DouButton>
          </div>
        </div>

        <DouChatInput
          v-model="draft"
          size="sm"
          :loading="store.streaming.value"
          :commands="slashCommands"
          submit-on="enter"
          placeholder="输入问题，Enter 发送，Shift+Enter 换行，输入 / 查看快捷指令…"
          @submit="submitText"
          @stop="store.abortStream()"
          @command="onSlashCommand"
        />

        <!-- Bottom Model & Reasoning Effort Toolbar -->
        <div class="composer-meta-bar">
          <button type="button" class="model-chip" @click="openModelPicker">
            <DouIcon style="font-size: 13px;"><CpuIcon /></DouIcon>
            <span class="mono">{{ shortModelLabel }}</span>
          </button>

          <div class="effort-wrap">
            <span class="faint" style="font-size: 11px;">思考</span>
            <DouSegmentedControl
              :model-value="store.reasoningEffort.value"
              :options="effortOptions"
              size="sm"
              @update:model-value="(v) => (store.reasoningEffort.value = v as ReasoningEffort)"
            />
          </div>
        </div>
      </div>
    </main>
  </div>
</template>

<style scoped>
.chat-drawer-wrap {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-height: 0;
}
.chat-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  height: 44px;
  padding: 0 10px 0 12px;
  border-bottom: 1px solid var(--dou-color-border-subtle);
  flex: 0 0 auto;
}
.chat-head-left {
  display: flex;
  align-items: center;
  gap: 4px;
  min-width: 0;
  flex: 1 1 auto;
}
.chat-head-right {
  display: flex;
  align-items: center;
  gap: 3px;
  flex: 0 0 auto;
}
.drawer-hist-panel {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 10px 12px;
  border-bottom: 1px solid var(--dou-color-border);
  background-color: var(--dou-color-bg-canvas);
  flex: 0 0 auto;
}
.hist-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 6px 8px;
  border-radius: var(--dou-radius-control);
  border: 1px solid transparent;
  cursor: pointer;
  transition: background-color var(--dou-motion-duration-fast) var(--dou-motion-easing);
}
.hist-row:hover {
  background-color: color-mix(in oklab, var(--dou-color-text) 5%, transparent);
}
.hist-row.is-current {
  background-color: var(--dou-color-bg-surface);
  border-color: var(--dou-color-border);
}
.hist-title {
  font-size: 12.5px;
  font-weight: 500;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.composer-ctx-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}
.composer-meta-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  padding-top: 2px;
}
.model-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  max-width: 210px;
  padding: 3px 8px;
  border-radius: 6px;
  border: 1px solid var(--dou-color-border);
  background-color: var(--dou-color-bg-canvas);
  color: var(--dou-color-text-secondary);
  font-size: 11.5px;
  cursor: pointer;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
  transition: border-color 120ms ease, color 120ms ease;
}
.model-chip:hover {
  border-color: var(--dou-color-primary);
  color: var(--dou-color-text);
}
.effort-wrap {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.model-pop {
  border: 1px solid var(--dou-color-border);
  border-radius: var(--dou-radius-control);
  background-color: var(--dou-color-bg-surface);
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.08);
  overflow: hidden;
}
.model-pop-head {
  display: flex;
  align-items: center;
  gap: 5px;
  padding: 6px;
  border-bottom: 1px solid var(--dou-color-border-subtle);
}
.model-pop-list {
  max-height: 180px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  padding: 4px;
  gap: 1px;
}
.model-pop-opt {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  width: 100%;
  border: 0;
  background: transparent;
  color: var(--dou-color-text);
  padding: 5px 8px;
  border-radius: 5px;
  cursor: pointer;
  text-align: left;
}
.model-pop-opt:hover {
  background-color: color-mix(in oklab, var(--dou-color-text) 6%, transparent);
}
.model-pop-opt.is-active {
  background-color: color-mix(in oklab, var(--dou-color-primary) 12%, transparent);
  color: var(--dou-color-primary);
}
.model-pop-foot {
  display: flex;
  align-items: center;
  gap: 5px;
  padding: 6px;
  border-top: 1px solid var(--dou-color-border-subtle);
  background-color: var(--dou-color-bg-canvas);
}
</style>
