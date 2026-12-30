<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { DouCodeDiff, DouCodeEditor, python, type CodeSelection } from '@dou-ui/code'
import type { Exercise, RunResult } from '@/types'
import { ascendc } from '@/editor/ascendc'
import { createCannCodeExtension } from '@/editor/completion'
import { parseDiagnostics } from '@/editor/diagnostics'
import {
  ExternalLinkIcon,
  MapIcon,
  MaximizeIcon,
  PlayIcon,
  RotateCcwIcon,
  SparklesIcon,
  SquareStopIcon,
  WrapTextIcon,
} from '@dou-ui/icons'

const props = defineProps<{
  exercise: Exercise
  files: Record<string, string>
  starter: Record<string, string>
  lastPassedFiles: Record<string, string>
  activeFile: string
  saveState: string
  running: boolean
  runResult: RunResult | null
}>()

const emit = defineEmits<{
  'update:activeFile': [file: string]
  updateCode: [file: string, code: string]
  save: []
  run: []
  cancelRun: []
  resetStarter: []
  openZen: []
  openInLab: [code: string]
  askAi: [selection?: { text: string; startLine: number; endLine: number }]
}>()

const editorView = ref<'code' | 'diff'>('code')
const diffBase = ref<'starter' | 'passed'>('starter')
watch(
  () => props.exercise,
  () => {
    diffBase.value = 'starter'
  },
)
const wrapLines = ref(false)
const showMinimap = ref(false)
const fontSize = ref(13)
const selection = ref<CodeSelection | undefined>(undefined)

const isAscend = computed(() => {
  const lang = (props.exercise.language || '').toLowerCase()
  return lang === 'ascendc' || lang === 'cpp' || props.activeFile.endsWith('.cpp') || props.activeFile.endsWith('.h') || props.activeFile.endsWith('.asc')
})

const fileList = computed(() => Object.keys(props.files))

const currentCode = computed({
  get: () => props.files[props.activeFile] ?? '',
  set: (v: string) => emit('updateCode', props.activeFile, v),
})

const diffOriginal = computed(() => {
  if (diffBase.value === 'passed' && props.lastPassedFiles[props.activeFile]) {
    return props.lastPassedFiles[props.activeFile]!
  }
  return props.starter[props.activeFile] ?? ''
})

const hasLastPassed = computed(() => !!props.lastPassedFiles[props.activeFile])

const diagnostics = computed(() => {
  if (!props.runResult) return []
  const raw = [props.runResult.stderr, props.runResult.error, props.runResult.stdout].filter(Boolean).join('\n')
  return parseDiagnostics(currentCode.value, raw, isAscend.value)
})

const selectionSnippet = computed(() => {
  const sel = selection.value
  if (!sel || !sel.ranges.length) return null
  const r = sel.ranges[0]!
  const from = Math.min(r.anchor, r.head)
  const to = Math.max(r.anchor, r.head)
  if (to <= from) return null
  const text = currentCode.value.slice(from, to)
  if (!text.trim()) return null
  const startLine = (currentCode.value.slice(0, from).match(/\n/g) || []).length + 1
  const endLine = (currentCode.value.slice(0, to).match(/\n/g) || []).length + 1
  return { text, startLine, endLine }
})

const cursorLabel = computed(() => {
  const pos = selection.value?.ranges?.[0]?.head ?? 0
  const before = currentCode.value.slice(0, pos)
  const row = (before.match(/\n/g) || []).length + 1
  const col = pos - before.lastIndexOf('\n')
  return `行 ${row}, 列 ${col}`
})

const extensions = computed(() => [
  createCannCodeExtension({
    isCpp: () => isAscend.value,
    onRun: () => emit('run'),
    onSave: () => emit('save'),
    onAskSelection: () => emit('askAi', selectionSnippet.value || undefined),
  }),
])
</script>

<template>
  <div class="ed-pane">
    <div class="ed-head">
      <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
        <DouSegmentedControl
          v-if="fileList.length > 1"
          :model-value="activeFile"
          :options="fileList.map((f) => ({ value: f, label: f }))"
          size="sm"
          @update:model-value="(v) => emit('update:activeFile', String(v))"
        />
        <DouTag v-else size="sm" variant="outline" class="mono">{{ activeFile }}</DouTag>

        <DouSegmentedControl
          v-model="editorView"
          size="sm"
          :options="[
            { value: 'code', label: '编辑' },
            { value: 'diff', label: 'Diff 对比' },
          ]"
        />

        <DouSegmentedControl
          v-if="editorView === 'diff' && hasLastPassed"
          v-model="diffBase"
          size="sm"
          :options="[
            { value: 'starter', label: '对比基础模板' },
            { value: 'passed', label: '对比上次通过' },
          ]"
        />
        <DouTag v-else-if="editorView === 'diff'" size="sm" variant="outline">
          基准：基础模板
        </DouTag>
      </div>

      <DouToolbar size="sm">
        <DouButton
          v-if="selectionSnippet"
          size="xs"
          variant="soft"
          tone="primary"
          @click="emit('askAi', selectionSnippet)"
        >
          <template #leading><DouIcon><SparklesIcon /></DouIcon></template>
          问选区
          <template #trailing><DouKbd>⌘L</DouKbd></template>
        </DouButton>

        <DouButton v-if="running" size="xs" variant="soft" tone="danger" @click="emit('cancelRun')">
          <template #leading><DouIcon><SquareStopIcon /></DouIcon></template>
          取消
        </DouButton>

        <DouTooltip content="运行沙箱测试 (⌘↵)">
          <DouButton size="xs" variant="solid" :loading="running" @click="emit('run')">
            <template #leading><DouIcon><PlayIcon /></DouIcon></template>
            运行测试
          </DouButton>
        </DouTooltip>

        <DouToolbarSeparator />

        <DouTooltip :content="wrapLines ? '关闭自动换行' : '开启自动换行'">
          <DouToggle v-model:pressed="wrapLines" size="sm" aria-label="自动换行">
            <DouIcon><WrapTextIcon /></DouIcon>
          </DouToggle>
        </DouTooltip>

        <DouTooltip :content="showMinimap ? '隐藏 Minimap' : '显示代码缩略图'">
          <DouToggle v-model:pressed="showMinimap" size="sm" aria-label="代码缩略图">
            <DouIcon><MapIcon /></DouIcon>
          </DouToggle>
        </DouTooltip>

        <DouCopyButton :text="currentCode" size="sm" variant="ghost" />

        <DouPopconfirm
          title="恢复初始骨架代码？"
          description="当前文件未备份的修改将被初始骨架覆盖。"
          tone="danger"
          confirm-text="确认重置"
          :on-confirm="() => emit('resetStarter')"
        >
          <DouTooltip content="恢复初始骨架">
            <DouButton size="xs" variant="ghost" aria-label="重置骨架">
              <DouIcon><RotateCcwIcon /></DouIcon>
            </DouButton>
          </DouTooltip>
        </DouPopconfirm>

        <DouTooltip v-if="isAscend" content="带入 910B 实验室继续调优">
          <DouButton size="xs" variant="ghost" aria-label="在 910B 实验室打开" @click="emit('openInLab', currentCode)">
            <DouIcon><ExternalLinkIcon /></DouIcon>
          </DouButton>
        </DouTooltip>

        <DouTooltip content="纯净全屏编码（⌘⇧Z）">
          <DouButton size="xs" variant="ghost" aria-label="纯净编码" @click="emit('openZen')">
            <DouIcon><MaximizeIcon /></DouIcon>
          </DouButton>
        </DouTooltip>
      </DouToolbar>
    </div>

    <div
      class="ed-canvas"
      :style="{ '--dou-code-editor-font-size': `${fontSize}px`, '--dou-code-editor-line-height': `${Math.round(fontSize * 1.58)}px` }"
    >
      <div v-if="running" class="ed-run-beam" />

      <DouCodeEditor
        v-if="editorView === 'code'"
        v-model="currentCode"
        v-model:selection="selection"
        :language="isAscend ? ascendc : python"
        :extensions="extensions"
        :diagnostics="diagnostics"
        :bordered="false"
        :wrap="wrapLines"
        :minimap="showMinimap"
        :tab-size="4"
        aria-label="课程代码编辑器"
      />

      <DouCodeDiff
        v-else
        v-model="currentCode"
        :original="diffOriginal"
        :language="isAscend ? ascendc : python"
        :extensions="extensions"
        mode="auto"
        editable
        :bordered="false"
        :wrap="wrapLines"
        :tab-size="4"
      />
    </div>

    <div class="ed-foot">
      <div class="ed-foot-left">
        <span class="ed-foot-status">{{ saveState || '已就绪' }}</span>
        <span v-if="isAscend" class="faint ed-foot-hint">支持 Ascend C 实时检查 · ⌘. 一键修复</span>
      </div>
      <div class="ed-foot-right">
        <DouButton size="xs" variant="ghost" @click="fontSize = Math.max(11, fontSize - 1)">A-</DouButton>
        <span class="mono">{{ fontSize }}px</span>
        <DouButton size="xs" variant="ghost" @click="fontSize = Math.min(18, fontSize + 1)">A+</DouButton>
        <span class="mono">{{ cursorLabel }}</span>
        <span>限时 {{ exercise.timeout_sec || 20 }}s</span>
      </div>
    </div>
  </div>
</template>
