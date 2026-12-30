<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { toast } from 'dou-ui'
import { DouCodeDiff, DouCodeEditor, type CodeSelection } from '@dou-ui/code'
import type { LabRunMode, LabRunResult, LabTemplate } from '@/types'
import { api } from '@/api'
import { BLANK_LAB_TEMPLATE } from '@/data/templates'
import { ascendc } from '@/editor/ascendc'
import { createCannCodeExtension } from '@/editor/completion'
import { parseDiagnostics } from '@/editor/diagnostics'
import NpuTracePanel from './NpuTracePanel.vue'
import {
  CpuIcon,
  MapIcon,
  MaximizeIcon,
  PlayIcon,
  RotateCcwIcon,
  SparklesIcon,
  SquareStopIcon,
  TerminalIcon,
  WrapTextIcon,
} from '@dou-ui/icons'

const emit = defineEmits<{
  openZen: []
  templatesLoaded: [list: LabTemplate[]]
  askAi: [payload: { code: string; output: string; selection?: { text: string; startLine: number; endLine: number } }]
  stateSync: [payload: { templateId: string; title: string; code: string; starterCode: string; lastRun: LabRunResult | null }]
}>()

const templates = ref<LabTemplate[]>([BLANK_LAB_TEMPLATE])
const activeId = ref<string>(BLANK_LAB_TEMPLATE.id)
const code = ref<string>(BLANK_LAB_TEMPLATE.code)
const runMode = ref<LabRunMode>('cann_sim')
const running = ref(false)
const lastRun = ref<LabRunResult | null>(null)
const cycleHistoryMap = ref<Record<string, number[]>>({})

const modeLabel = computed(() => {
  if (runMode.value === 'cann_sim') return '官方 camodel'
  return '官方 CPU 孪生'
})

const runTooltip = computed(() => {
  if (runMode.value === 'cann_sim') return '使用官方 bisheng 编译并在 Ascend910B1 camodel + msprof 中运行 (⌘↵)'
  return '使用官方 tikicpulib::Ascend910B1 CPU 孪生模式编译运行 (⌘↵)'
})
const splitPct = ref(50)
const dashTab = ref<string>('trace')
const editorView = ref<'code' | 'diff'>('code')
const wrapLines = ref(false)
const showMinimap = ref(false)
const fontSize = ref(13)
const selection = ref<CodeSelection | undefined>(undefined)
let abortCtrl: AbortController | null = null

const draftKey = (id: string) => `lp.dou.lab.draft.${id}`

const activeTemplate = computed(
  () => templates.value.find((t) => t.id === activeId.value) || BLANK_LAB_TEMPLATE,
)

const selectOptions = computed(() =>
  templates.value.map((t) => ({
    value: t.id,
    label: `${t.title}${t.level ? ` · ${t.level}` : ''}`,
  })),
)

const diagnostics = computed(() => {
  if (!lastRun.value) return []
  const raw = [lastRun.value.compile_output, lastRun.value.stderr, lastRun.value.error].filter(Boolean).join('\n')
  return parseDiagnostics(code.value, raw, true)
})

const selectionSnippet = computed(() => {
  const sel = selection.value
  if (!sel || !sel.ranges.length) return null
  const r = sel.ranges[0]!
  const from = Math.min(r.anchor, r.head)
  const to = Math.max(r.anchor, r.head)
  if (to <= from) return null
  const text = code.value.slice(from, to)
  if (!text.trim()) return null
  const startLine = (code.value.slice(0, from).match(/\n/g) || []).length + 1
  const endLine = (code.value.slice(0, to).match(/\n/g) || []).length + 1
  return { text, startLine, endLine }
})

const extensions = [
  createCannCodeExtension({
    isCpp: () => true,
    onRun: () => runLab(),
    onSave: () => {
      persistDraft()
      toast.success('实验室草稿已保存', { duration: 1400 })
    },
    onAskSelection: () => askLabAi(selectionSnippet.value || undefined),
  }),
]

function persistDraft() {
  try { localStorage.setItem(draftKey(activeId.value), code.value) } catch { /* ignore */ }
}

function loadTemplate(id: string) {
  persistDraft()
  activeId.value = id
  const tpl = templates.value.find((t) => t.id === id) || BLANK_LAB_TEMPLATE
  runMode.value = tpl.mode || 'cann_sim'
  let saved = ''
  try { saved = localStorage.getItem(draftKey(id)) || '' } catch { /* ignore */ }
  code.value = saved || tpl.code
  lastRun.value = null
  emitSync()
}

function emitSync() {
  emit('stateSync', {
    templateId: activeId.value,
    title: activeTemplate.value.title,
    code: code.value,
    starterCode: activeTemplate.value.code,
    lastRun: lastRun.value,
  })
}

watch(code, () => {
  persistDraft()
  emitSync()
})

async function fetchTemplates() {
  try {
    const res = await api.labTemplates()
    templates.value = [BLANK_LAB_TEMPLATE, ...(res.templates || [])]
    emit('templatesLoaded', templates.value)
    loadTemplate(templates.value[1]?.id || BLANK_LAB_TEMPLATE.id)
  } catch (e) {
    toast.danger(`加载 910B 模板失败：${(e as Error).message}`)
    loadTemplate(BLANK_LAB_TEMPLATE.id)
  }
}

async function runLab() {
  if (running.value) return
  persistDraft()
  running.value = true
  abortCtrl = new AbortController()
  try {
    const res = await api.labRun(
      { code: code.value, template_id: activeId.value, language: 'ascendc', mode: runMode.value },
      abortCtrl.signal,
    )
    lastRun.value = res
    const cycObj = res.trace?.cycles
    const cyc = Number(
      (cycObj && typeof cycObj === 'object' ? (cycObj as Record<string, number>).total : cycObj) ??
      res.trace?.total_cycles ??
      0,
    )
    if (cyc > 0) {
      const prev = cycleHistoryMap.value[activeId.value] || []
      cycleHistoryMap.value[activeId.value] = [...prev.slice(-11), cyc]
    }
    emitSync()
    if (!res.compile_ok || !res.ok) {
      dashTab.value = res.trace ? 'trace' : 'console'
      toast.warning(res.compile_ok ? '算子运行未通过自检' : `${modeLabel.value} 编译报错`)
    } else {
      dashTab.value = 'trace'
      toast.success(`${modeLabel.value} 成功（${(res.duration_ms / 1000).toFixed(2)}s）`)
    }
  } catch (e) {
    if ((e as Error).name !== 'AbortError') toast.danger((e as Error).message)
  } finally {
    running.value = false
    abortCtrl = null
  }
}

function cancelRun() {
  abortCtrl?.abort()
  running.value = false
  toast('已取消本次 910B 仿真运行')
}

function resetTemplate() {
  code.value = activeTemplate.value.code
  try { localStorage.removeItem(draftKey(activeId.value)) } catch { /* ignore */ }
  toast.success('已恢复当前模板初始代码')
}

const cursorLabel = computed(() => {
  const pos = selection.value?.ranges?.[0]?.head ?? 0
  const before = code.value.slice(0, pos)
  const row = (before.match(/\n/g) || []).length + 1
  const col = pos - before.lastIndexOf('\n')
  return `行 ${row}, 列 ${col}`
})

function askLabAi(sel?: { text: string; startLine: number; endLine: number }) {
  const out = lastRun.value
    ? [lastRun.value.compile_output, lastRun.value.stderr, lastRun.value.stdout].filter(Boolean).join('\n')
    : ''
  emit('askAi', { code: code.value, output: out, selection: sel })
}

defineExpose({
  loadCodeIntoBlank(src: string) {
    try { localStorage.setItem(draftKey(BLANK_LAB_TEMPLATE.id), src) } catch { /* ignore */ }
    loadTemplate(BLANK_LAB_TEMPLATE.id)
    code.value = src
  },
  loadTemplate,
  setCode: (v: string) => { code.value = v },
  runLab,
})

onMounted(fetchTemplates)
</script>

<template>
  <div style="display: flex; flex-direction: column; height: 100%; gap: 12px; min-height: 0;">
    <!-- 12px rounded DouCard Header Bar -->
    <DouCard padding="sm" style="flex: 0 0 auto;">
      <div style="display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;">
        <div style="display: flex; align-items: center; gap: 10px; min-width: 0; flex: 1;">
          <DouSelect
            :model-value="activeId"
            :options="selectOptions"
            size="sm"
            style="width: 300px;"
            @update:model-value="(v) => v && loadTemplate(String(v))"
          />
          <span class="muted" style="font-size: 12.5px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" :title="activeTemplate.description">
            {{ activeTemplate.description }}
          </span>
        </div>

        <DouToolbar size="sm">
          <DouSegmentedControl
            v-model="runMode"
            size="sm"
            :options="[
              { value: 'cann_sim', label: '官方 camodel' },
              { value: 'cann_cpu', label: '官方 CPU 孪生' },
            ]"
          />
          <DouButton v-if="running" size="sm" variant="soft" tone="danger" @click="cancelRun">
            <template #leading><DouIcon><SquareStopIcon /></DouIcon></template>
            取消
          </DouButton>
          <DouTooltip :content="runTooltip">
            <DouButton size="sm" variant="solid" :loading="running" @click="runLab">
              <template #leading><DouIcon><PlayIcon /></DouIcon></template>
              编译并仿真
            </DouButton>
          </DouTooltip>
          <DouButton size="sm" variant="outline" @click="askLabAi()">
            <template #leading><DouIcon><SparklesIcon /></DouIcon></template>
            AI 诊断
          </DouButton>
        </DouToolbar>
      </div>
    </DouCard>

    <div style="flex: 1 1 auto; min-height: 0;">
      <DouSplitter v-model="splitPct" direction="horizontal" unit="percent" :min="28" :max="72" style="height: 100%; width: 100%;">
        <template #start>
          <div style="height: 100%; padding-right: 6px;">
            <div class="ed-pane" style="border: 1px solid var(--dou-color-border); border-radius: var(--dou-radius-container); overflow: hidden;">
              <div class="ed-head">
                <div style="display: flex; align-items: center; gap: 8px;">
                  <DouTag size="sm" variant="outline" class="mono">kernel.cpp</DouTag>
                  <DouSegmentedControl
                    v-model="editorView"
                    size="sm"
                    :options="[
                      { value: 'code', label: '编辑' },
                      { value: 'diff', label: '对比基础模板' },
                    ]"
                  />
                </div>

                <DouToolbar size="sm">
                  <DouButton v-if="selectionSnippet" size="xs" variant="soft" tone="primary" @click="askLabAi(selectionSnippet)">
                    <template #leading><DouIcon><SparklesIcon /></DouIcon></template>
                    问选区
                  </DouButton>
                  <DouTooltip content="自动换行">
                    <DouToggle v-model:pressed="wrapLines" size="sm"><DouIcon><WrapTextIcon /></DouIcon></DouToggle>
                  </DouTooltip>
                  <DouTooltip content="代码缩略图 (Minimap)">
                    <DouToggle v-model:pressed="showMinimap" size="sm"><DouIcon><MapIcon /></DouIcon></DouToggle>
                  </DouTooltip>
                  <DouCopyButton :text="code" size="sm" variant="ghost" />
                  <DouPopconfirm
                    title="恢复当前模板初始代码？"
                    description="你的修改将被模板原版覆盖。"
                    tone="danger"
                    confirm-text="确认恢复"
                    :on-confirm="resetTemplate"
                  >
                    <DouTooltip content="恢复模板初始代码">
                      <DouButton size="xs" variant="ghost"><DouIcon><RotateCcwIcon /></DouIcon></DouButton>
                    </DouTooltip>
                  </DouPopconfirm>
                  <DouTooltip content="纯净全屏编码">
                    <DouButton size="xs" variant="ghost" @click="emit('openZen')"><DouIcon><MaximizeIcon /></DouIcon></DouButton>
                  </DouTooltip>
                </DouToolbar>
              </div>

              <div class="ed-canvas" :style="{ '--dou-code-editor-font-size': `${fontSize}px`, '--dou-code-editor-line-height': `${Math.round(fontSize * 1.58)}px` }">
                <div v-if="running" class="ed-run-beam" />
                <DouCodeEditor
                  v-if="editorView === 'code'"
                  v-model="code"
                  v-model:selection="selection"
                  :language="ascendc"
                  :extensions="extensions"
                  :diagnostics="diagnostics"
                  :bordered="false"
                  :wrap="wrapLines"
                  :minimap="showMinimap"
                  :tab-size="4"
                  aria-label="910B 实验室编辑器"
                />
                <DouCodeDiff
                  v-else
                  v-model="code"
                  :original="activeTemplate.code"
                  :language="ascendc"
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
                  <span class="ed-foot-status">{{ running ? `${modeLabel} 运行中…` : '草稿已自动保存' }}</span>
                  <span class="faint ed-foot-hint">支持 Ascend C 实时检查 · ⌘. 一键修复</span>
                </div>
                <div class="ed-foot-right">
                  <DouButton size="xs" variant="ghost" @click="fontSize = Math.max(11, fontSize - 1)">A-</DouButton>
                  <span class="mono">{{ fontSize }}px</span>
                  <DouButton size="xs" variant="ghost" @click="fontSize = Math.min(18, fontSize + 1)">A+</DouButton>
                  <span class="mono">{{ cursorLabel }}</span>
                </div>
              </div>
            </div>
          </div>
        </template>

        <template #end>
          <div style="height: 100%; padding-left: 6px;">
            <div class="ed-pane" style="border: 1px solid var(--dou-color-border); border-radius: var(--dou-radius-container); overflow: hidden;">
              <DouTabs v-model="dashTab" size="sm" height="100%" style="padding: 0 12px;">
                <DouTabPanel value="trace" label="910B 硬件通路与图表" :icon="CpuIcon">
                  <div style="height: 100%; overflow-y: auto;">
                    <div v-if="activeTemplate.challenge" style="padding: 12px 14px 0;">
                      <DouAlert tone="primary" title="本模板性能/功能挑战">{{ activeTemplate.challenge }}</DouAlert>
                    </div>
                    <NpuTracePanel :trace="lastRun?.trace" :run-result="lastRun" :cycle-history="cycleHistoryMap[activeId]" />
                  </div>
                </DouTabPanel>

                <DouTabPanel value="console" label="编译与标准输出" :icon="TerminalIcon">
                  <div style="padding: 14px 0; display: flex; flex-direction: column; gap: 10px; overflow-y: auto; height: 100%;">
                    <DouAlert v-if="lastRun?.error" tone="danger" title="运行异常" show-icon>{{ lastRun.error }}</DouAlert>
                    <div v-if="lastRun?.compile_output">
                      <div class="faint" style="font-size: 11.5px; margin-bottom: 4px;">{{ lastRun.engine === 'cann_sim' ? 'bisheng / cmake 编译输出' : 'tikicpulib / cmake 编译输出' }}</div>
                      <pre class="console-pre is-err">{{ lastRun.compile_output }}</pre>
                    </div>
                    <div v-if="lastRun?.stderr">
                      <div class="faint" style="font-size: 11.5px; margin-bottom: 4px;">stderr</div>
                      <pre class="console-pre is-err">{{ lastRun.stderr }}</pre>
                    </div>
                    <div v-if="lastRun?.stdout">
                      <div class="faint" style="font-size: 11.5px; margin-bottom: 4px;">stdout</div>
                      <pre class="console-pre">{{ lastRun.stdout }}</pre>
                    </div>
                    <DouEmpty v-if="!lastRun" size="sm" title="等待编译仿真" description="点击右上角「编译并仿真」或按 ⌘↵。" />
                  </div>
                </DouTabPanel>
              </DouTabs>
            </div>
          </div>
        </template>
      </DouSplitter>
    </div>
  </div>
</template>
