<script setup lang="ts">
import { computed, ref } from 'vue'
import type { ChatAttachment, ChatSuggestion } from 'dou-ui'
import type { AIMode, ChatEntry } from '@/types'
import { useChatStore } from '@/stores/chatStore'
import {
  CodeIcon,
  CpuIcon,
  DownloadIcon,
  EditIcon,
  FileCodeIcon,
  HistoryIcon,
  MoreHorizontalIcon,
  PlusIcon,
  SearchIcon,
  ShieldCheckIcon,
  SparklesIcon,
  TrashIcon,
} from '@dou-ui/icons'

const props = defineProps<{
  mode: 'page' | 'drawer'
}>()

const emit = defineEmits<{
  openFullPage: []
}>()

const store = useChatStore()
const draft = ref('')
const historyFilter = ref<'all' | 'context'>('all')
const historySearch = ref('')
const drawerHistoryOpen = ref(false)

const modeOptions = [
  { value: 'tutor', label: '讲解' },
  { value: 'socratic', label: '引导' },
  { value: 'review', label: '审视' },
]

const isHardwareContext = computed(() => {
  const hint = `${store.context.kind} ${store.context.lessonId} ${store.context.lessonTitle} ${store.context.codeFilename}`.toLowerCase()
  return store.context.kind === 'lab' || /(ascend|cann|910b|gmm|kernel\.cpp|kernel\.asc)/.test(hint)
})

const cardSuggestions = computed<ChatSuggestion[]>(() => {
  if (isHardwareContext.value) {
    return [
      {
        label: '吃透本课核心机制',
        description: '结合当前硬件架构讲清底层原理与内存布局',
        value: '请结合当前课程的底层硬件架构，把最核心的机制讲透，并给一个清晰的工程类比。',
        icon: CpuIcon,
      },
      {
        label: '逐行代码审视排雷',
        description: '重点排查对齐、容量上限、同步配对与边界缺陷',
        value: '请逐行审视我当前的代码，重点指出内存对齐、片上容量、同步配对与边界处理的潜在缺陷。',
        icon: ShieldCheckIcon,
      },
      {
        label: '分块与流水线调优',
        description: '分析双缓冲掩盖与搬运/计算瓶颈',
        value: '请分析我当前实现的分块与流水线设计，指出核心瓶颈并给出可落地的优化步骤。',
        icon: CodeIcon,
      },
      {
        label: '模拟技术面试深挖',
        description: '围绕当前知识点生成 3 道追问与答题框架',
        value: '请扮演系统工程面试官，针对当前主题连续提出 3 道深挖工程细节的追问，并给出高分回答框架。',
        icon: SparklesIcon,
      },
    ]
  }
  return [
    {
      label: '吃透本课核心概念',
      description: '用清晰类比拆解底层原理与关键权衡',
      value: '请把当前课程最核心的原理与工程权衡讲透，并举一个贴近生产的例子。',
      icon: CpuIcon,
    },
    {
      label: '逐行审视当前代码',
      description: '排查逻辑漏洞、边界条件与复杂度隐患',
      value: '请逐行审视我当前的代码，指出潜在 Bug、边界遗漏和可改进的结构设计。',
      icon: ShieldCheckIcon,
    },
    {
      label: '性能与复杂度分析',
      description: '定位时间/空间瓶颈并给出优化思路',
      value: '请分析当前实现的时间与空间复杂度瓶颈，并给出分步优化建议。',
      icon: CodeIcon,
    },
    {
      label: '模拟技术面试追问',
      description: '围绕当前主题生成 3 道深挖追问与答题框架',
      value: '请扮演资深工程面试官，围绕当前主题提出 3 道深挖追问并给出参考答题框架。',
      icon: SparklesIcon,
    },
  ]
})

const slashCommands = computed(() => [
  { value: 'review', label: '/审视', description: '逐行审查当前代码与潜在缺陷', icon: ShieldCheckIcon },
  { value: 'perf', label: '/调优', description: '分析性能瓶颈与优化策略', icon: CpuIcon },
  { value: 'edge', label: '/边界', description: '排查边界输入、异常分支与数值精度陷阱', icon: FileCodeIcon },
  { value: 'interview', label: '/面试', description: '生成 3 道深挖追问与答题框架', icon: SparklesIcon },
])

const filteredSessions = computed(() => {
  const q = historySearch.value.trim().toLowerCase()
  return store.sessions.value
    .filter((s) => (historyFilter.value === 'context' ? s.context_key === store.context.key : true))
    .filter((s) => !q || (s.title || '').toLowerCase().includes(q) || (s.context_label || '').toLowerCase().includes(q))
    .slice()
    .sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0))
})

/** 将当前启用的上下文渲染为官方 DouChatAttachments 附件卡片 */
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
</script>

<template>
  <div :class="mode === 'page' ? 'chat-page' : 'chat-drawer-wrap'">
    <!-- Left History Rail (Standalone Full-Page Mode, authentic blocks/chat.vue) -->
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
      <!-- Chat Header Bar: clean 2-row layout in narrow drawer so title never squishes vertically -->
      <header v-if="mode === 'drawer'" class="chat-head-drawer">
        <div class="chat-head-drawer-row">
          <DouEditable
            v-if="store.activeSession.value"
            :model-value="store.activeSession.value.title"
            placeholder="未命名对话"
            style="font-weight: 600; font-size: 13.5px; flex: 1 1 auto; min-width: 0;"
            @update:model-value="(v) => store.activeSession.value && store.renameSession(store.activeSession.value.id, String(v))"
          />
          <span v-else style="font-weight: 600; font-size: 13.5px; flex: 1;">新对话</span>

          <DouButton size="xs" variant="outline" style="flex-shrink: 0;" @click="emit('openFullPage')">
            全屏展开
          </DouButton>
        </div>

        <div class="chat-head-drawer-row">
          <div style="display: flex; align-items: center; gap: 6px; flex-shrink: 0;">
            <DouButton
              size="xs"
              :variant="drawerHistoryOpen ? 'soft' : 'outline'"
              @click="drawerHistoryOpen = !drawerHistoryOpen"
            >
              <template #leading><DouIcon><HistoryIcon /></DouIcon></template>
              历史 ({{ store.sessions.value.length }})
            </DouButton>
            <DouButton size="xs" variant="outline" @click="store.createSession()">
              <template #leading><DouIcon><PlusIcon /></DouIcon></template>
              新对话
            </DouButton>
          </div>

          <div style="display: flex; align-items: center; gap: 6px; flex-shrink: 0;">
            <DouTooltip content="估算本次发往上游模型的上下文 Token 占用（服务端无 max_tokens 截断限制）">
              <DouChatContextMeter :used="store.estimatedTokens.value" :total="32768" show-label />
            </DouTooltip>
            <DouSegmentedControl
              :model-value="store.mode.value"
              :options="modeOptions"
              size="sm"
              @update:model-value="(v) => (store.mode.value = v as AIMode)"
            />
            <DouTooltip content="导出当前对话为 Markdown 笔记">
              <DouButton size="xs" variant="ghost" aria-label="导出笔记" @click="store.exportSessionMd()">
                <DouIcon><DownloadIcon /></DouIcon>
              </DouButton>
            </DouTooltip>
          </div>
        </div>
      </header>

      <header v-else class="chat-head">
        <div style="display: flex; align-items: center; gap: 8px; min-width: 0; flex: 1;">
          <DouEditable
            v-if="store.activeSession.value"
            :model-value="store.activeSession.value.title"
            placeholder="未命名对话"
            style="font-weight: 600; font-size: 13.5px; min-width: 0; flex: 1;"
            @update:model-value="(v) => store.activeSession.value && store.renameSession(store.activeSession.value.id, String(v))"
          />
          <span v-else style="font-weight: 600; font-size: 13.5px;">新对话</span>
        </div>

        <div style="display: flex; align-items: center; gap: 8px; flex: 0 0 auto;">
          <DouTooltip content="估算本次发往上游模型的上下文 Token 占用（服务端无 max_tokens 截断限制）">
            <DouChatContextMeter :used="store.estimatedTokens.value" :total="32768" show-label />
          </DouTooltip>

          <DouSegmentedControl
            :model-value="store.mode.value"
            :options="modeOptions"
            size="sm"
            @update:model-value="(v) => (store.mode.value = v as AIMode)"
          />

          <DouTooltip content="导出当前对话为 Markdown 笔记">
            <DouButton size="xs" variant="ghost" aria-label="导出笔记" @click="store.exportSessionMd()">
              <DouIcon><DownloadIcon /></DouIcon>
            </DouButton>
          </DouTooltip>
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
        <div style="max-height: 180px; overflow-y: auto; display: flex; flex-direction: column; gap: 2px;">
          <div
            v-for="s in filteredSessions"
            :key="s.id"
            class="hist-row"
            :class="{ 'is-current': s.id === store.activeSessionId.value }"
            @click="store.selectSession(s.id); drawerHistoryOpen = false"
          >
            <span class="hist-title">{{ s.title || '未命名对话' }}</span>
            <div style="display: flex; gap: 2px;" @click.stop>
              <DouButton size="xs" variant="ghost" @click="store.promptRenameSession(s.id)">
                <DouIcon><EditIcon /></DouIcon>
              </DouButton>
              <DouButton size="xs" variant="ghost" tone="danger" @click="store.confirmDeleteSession(s.id)">
                <DouIcon><TrashIcon /></DouIcon>
              </DouButton>
            </div>
          </div>
        </div>
      </div>

      <!-- Empty Welcome View (Official chat.vue centered composer + 2-column card suggestions) -->
      <div v-if="!store.activeSession.value || !store.activeSession.value.messages.length" class="chat-welcome">
        <div style="text-align: center;">
          <h2 style="margin: 0 0 6px; font-size: 20px; font-weight: 600;">AI 伴学助教</h2>
          <p class="muted" style="margin: 0; font-size: 13px;">
            当前上下文：{{ store.context.label }} · 无输出长度限制 · 对话自动持久化至服务端
          </p>
        </div>

        <div style="width: 100%;">
          <DouChatAttachments
            v-if="contextAttachments.length"
            :model-value="contextAttachments"
            removable
            style="margin-bottom: 8px;"
            @update:model-value="onAttachmentsChange"
          />
          <DouChatInput
            v-model="draft"
            :loading="store.streaming.value"
            :commands="slashCommands"
            submit-on="enter"
            placeholder="直接提问，Enter 发送，Shift+Enter 换行，输入 / 唤起快捷指令…"
            @submit="submitText"
            @stop="store.abortStream()"
            @command="onSlashCommand"
          />
        </div>

        <DouChatSuggestions
          variant="card"
          :columns="mode === 'page' ? 2 : 1"
          :items="cardSuggestions"
          title="试试这些高频工程提问"
          style="width: 100%;"
          @select="(v) => submitText(v)"
        />
      </div>

      <!-- Active Conversation Thread -->
      <template v-else>
        <div class="chat-list-wrap">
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
              <DouShimmer>正在结合当前课程与代码上下文推演回答…</DouShimmer>
            </div>

            <div
              v-if="!store.streaming.value && store.activeSession.value.messages.at(-1)?.truncated"
              style="padding: 6px 0 12px;"
            >
              <DouButton
                size="xs"
                variant="outline"
                tone="primary"
                @click="submitText('请从上次中断处无缝继续输出剩余内容。')"
              >
                模型触达单轮原生上限 · 点击无缝续写
              </DouButton>
            </div>
          </DouChatList>
        </div>

        <div class="chat-composer-wrap">
          <div style="display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;">
            <div style="display: flex; align-items: center; gap: 6px; flex-wrap: wrap;">
              <span class="faint" style="font-size: 11.5px;">附带上下文：</span>
              <DouCheckTag v-if="store.context.kind === 'lesson'" v-model:checked="store.includeLesson.value" size="sm" tone="primary">
                本课讲义
              </DouCheckTag>
              <DouCheckTag v-if="store.context.code" v-model:checked="store.includeCode.value" size="sm" tone="primary">
                当前代码
              </DouCheckTag>
              <DouCheckTag v-if="store.context.output" v-model:checked="store.includeOutput.value" size="sm" tone="primary">
                运行输出
              </DouCheckTag>
            </div>
          </div>

          <DouChatAttachments
            v-if="contextAttachments.length"
            :model-value="contextAttachments"
            removable
            @update:model-value="onAttachmentsChange"
          />

          <DouChatInput
            v-model="draft"
            size="sm"
            :loading="store.streaming.value"
            :commands="slashCommands"
            submit-on="enter"
            placeholder="继续追问，输入 / 唤起快捷指令…"
            @submit="submitText"
            @stop="store.abortStream()"
            @command="onSlashCommand"
          />
        </div>
      </template>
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
  gap: 10px;
  padding: 10px 16px;
  border-bottom: 1px solid var(--dou-color-border-subtle);
  flex: 0 0 auto;
  flex-wrap: wrap;
}
.chat-head-drawer {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 10px 14px;
  border-bottom: 1px solid var(--dou-color-border-subtle);
  flex: 0 0 auto;
}
.chat-head-drawer-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  min-width: 0;
}
.drawer-hist-panel {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 10px 14px;
  border-bottom: 1px solid var(--dou-color-border);
  background-color: var(--dou-color-bg-canvas);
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
</style>
