<script setup lang="ts">
import { computed, ref } from 'vue'
import { toast } from 'dou-ui'
import { DouCodeDiff, DouCodeEditor, python, type CodeSelection } from '@dou-ui/code'
import type { ExerciseCase, LabRunResult, LessonDetail, RunResult, ThemeMode, ZenTarget } from '@/types'
import { api } from '@/api'
import { BLANK_LAB_TEMPLATE, BLANK_PYTHON_TEMPLATE, CHEATSHEET_910B } from '@/data/templates'
import { ascendc } from '@/editor/ascendc'
import { createCannCodeExtension } from '@/editor/completion'
import { parseDiagnostics } from '@/editor/diagnostics'
import { themeLabel } from '@/themes'
import NpuTracePanel from './NpuTracePanel.vue'
import TestResultsPanel from './TestResultsPanel.vue'
import {
  ArrowLeftIcon,
  BookOpenIcon,
  CpuIcon,
  MapIcon,
  MaximizeIcon,
  MinimizeIcon,
  MoonIcon,
  PlayIcon,
  SparklesIcon,
  SunIcon,
  TerminalIcon,
} from '@dou-ui/icons'

const props = defineProps<{
  theme: ThemeMode
  lesson: LessonDetail | null
  courseCode: string
  courseStarter: string
  courseFile: string
  courseIsAscend: boolean
  labCode: string
  labStarter?: string
  cases?: ExerciseCase[]
  courseRunResult: RunResult | null
}>()

const emit = defineEmits<{
  exit: []
  cycleTheme: []
  'update:courseCode': [val: string]
  'update:labCode': [val: string]
  saveCourse: []
  runCourse: []
  askAi: [payload: { code: string; output: string; selection?: { text: string; startLine: number; endLine: number } }]
}>()

const target = ref<ZenTarget>(props.lesson?.exercise ? 'course' : 'scratch_cpp')
const editorView = ref<'code' | 'diff'>('code')
const scratchCpp = ref<string>(localStorage.getItem('lp.dou.zen.cpp') || BLANK_LAB_TEMPLATE.code)
const scratchPy = ref<string>(localStorage.getItem('lp.dou.zen.py') || BLANK_PYTHON_TEMPLATE)
const fullWidth = ref(false)
const showMinimap = ref(true)
const showRef = ref(false)
const resultOpen = ref(false)
const resultTab = ref<string>('tests')
const running = ref(false)
const scratchResult = ref<LabRunResult | null>(null)
const selection = ref<CodeSelection | undefined>(undefined)

const targetOptions = computed(() => [
  ...(props.lesson?.exercise ? [{ value: 'course', label: `当前课 · ${props.courseFile || '练习'}` }] : []),
  { value: 'lab', label: '910B 实验室' },
  { value: 'scratch_cpp', label: 'Ascend C 自由草稿' },
  { value: 'scratch_py', label: 'Python 自由草稿' },
])

const isCpp = computed(() => {
  if (target.value === 'course') return props.courseIsAscend
  if (target.value === 'scratch_py') return false
  return true
})

const activeCode = computed({
  get() {
    if (target.value === 'course') return props.courseCode
    if (target.value === 'lab') return props.labCode
    if (target.value === 'scratch_py') return scratchPy.value
    return scratchCpp.value
  },
  set(v: string) {
    if (target.value === 'course') emit('update:courseCode', v)
    else if (target.value === 'lab') emit('update:labCode', v)
    else if (target.value === 'scratch_py') {
      scratchPy.value = v
      try { localStorage.setItem('lp.dou.zen.py', v) } catch { /* ignore */ }
    } else {
      scratchCpp.value = v
      try { localStorage.setItem('lp.dou.zen.cpp', v) } catch { /* ignore */ }
    }
  },
})

const diffOriginal = computed(() => {
  if (target.value === 'course') return props.courseStarter
  if (target.value === 'lab') return props.labStarter || BLANK_LAB_TEMPLATE.code
  if (target.value === 'scratch_py') return BLANK_PYTHON_TEMPLATE
  return BLANK_LAB_TEMPLATE.code
})

const activeOutput = computed(() => {
  if (target.value === 'course' && props.courseRunResult) {
    return [props.courseRunResult.stderr, props.courseRunResult.stdout, props.courseRunResult.error].filter(Boolean).join('\n')
  }
  if (scratchResult.value) {
    return [scratchResult.value.compile_output, scratchResult.value.stderr, scratchResult.value.stdout, scratchResult.value.error]
      .filter(Boolean)
      .join('\n')
  }
  return ''
})

const diagnostics = computed(() => parseDiagnostics(activeCode.value, activeOutput.value, isCpp.value))

const activeTrace = computed(() =>
  target.value === 'course' ? props.courseRunResult?.trace || null : scratchResult.value?.trace || null,
)

const selectionSnippet = computed(() => {
  const sel = selection.value
  if (!sel || !sel.ranges.length) return null
  const r = sel.ranges[0]!
  const from = Math.min(r.anchor, r.head)
  const to = Math.max(r.anchor, r.head)
  if (to <= from) return null
  const text = activeCode.value.slice(from, to)
  if (!text.trim()) return null
  const startLine = (activeCode.value.slice(0, from).match(/\n/g) || []).length + 1
  const endLine = (activeCode.value.slice(0, to).match(/\n/g) || []).length + 1
  return { text, startLine, endLine }
})

const extensions = computed(() => [
  createCannCodeExtension({
    isCpp: () => isCpp.value,
    onRun: () => runZen(),
    onSave: () => {
      if (target.value === 'course') emit('saveCourse')
      else toast.success('草稿已自动保存', { duration: 1200 })
    },
    onAskSelection: () => emit('askAi', { code: activeCode.value, output: activeOutput.value, selection: selectionSnippet.value || undefined }),
  }),
])

async function runZen() {
  if (target.value === 'course') {
    resultOpen.value = true
    resultTab.value = 'tests'
    emit('runCourse')
    return
  }
  if (running.value) return
  running.value = true
  try {
    const lang = target.value === 'scratch_py' ? 'python' : 'ascendc'
    const res = await api.labRun({ code: activeCode.value, language: lang })
    scratchResult.value = res
    resultOpen.value = true
    resultTab.value = res.trace ? 'trace' : 'console'
    if (res.ok) toast.success(`运行通过（${(res.duration_ms / 1000).toFixed(2)}s）`)
    else toast.warning('运行未通过，请查看底部输出')
  } catch (e) {
    toast.danger((e as Error).message)
  } finally {
    running.value = false
  }
}

defineExpose({
  setTarget(t: ZenTarget) {
    target.value = t
  },
})
</script>

<template>
  <div class="zen-shell">
    <DouLayoutHeader :height="48" bordered class="lp-header">
      <div class="lp-header-left">
        <DouButton size="sm" variant="ghost" style="flex-shrink: 0;" @click="emit('exit')">
          <template #leading><DouIcon><ArrowLeftIcon /></DouIcon></template>
          退出纯净编码
        </DouButton>
        <DouDivider direction="vertical" style="height: 18px; flex-shrink: 0;" />
        <DouSelect
          :model-value="target"
          :options="targetOptions"
          size="sm"
          style="width: 210px; flex-shrink: 0;"
          @update:model-value="(v) => v && (target = v as ZenTarget)"
        />
        <DouSegmentedControl
          v-model="editorView"
          size="sm"
          style="flex-shrink: 0;"
          :options="[
            { value: 'code', label: '编辑' },
            { value: 'diff', label: 'Diff' },
          ]"
        />
      </div>

      <DouToolbar size="sm">
        <DouButton
          v-if="selectionSnippet"
          size="sm"
          variant="soft"
          tone="primary"
          @click="emit('askAi', { code: activeCode, output: activeOutput, selection: selectionSnippet })"
        >
          <template #leading><DouIcon><SparklesIcon /></DouIcon></template>
          问选区
        </DouButton>

        <DouTooltip content="编译并运行测试 (⌘↵)">
          <DouButton size="sm" variant="solid" :loading="running" @click="runZen">
            <template #leading><DouIcon><PlayIcon /></DouIcon></template>
            运行
          </DouButton>
        </DouTooltip>

        <DouToolbarSeparator />

        <DouToggle v-model:pressed="resultOpen" size="sm">
          <DouIcon><TerminalIcon /></DouIcon>
        </DouToggle>
        <DouToggle v-model:pressed="showRef" size="sm">
          <DouIcon><BookOpenIcon /></DouIcon>
        </DouToggle>
        <DouToggle v-model:pressed="showMinimap" size="sm">
          <DouIcon><MapIcon /></DouIcon>
        </DouToggle>
        <DouCopyButton :text="activeCode" size="sm" variant="ghost" />

        <DouTooltip :content="fullWidth ? '切换 1140px 居中阅读宽' : '铺满全屏宽度'">
          <DouButton size="sm" variant="ghost" @click="fullWidth = !fullWidth">
            <DouIcon>
              <MinimizeIcon v-if="fullWidth" />
              <MaximizeIcon v-else />
            </DouIcon>
          </DouButton>
        </DouTooltip>

        <DouTooltip :content="`主题：${themeLabel(theme)}`">
          <DouButton size="sm" variant="ghost" @click="emit('cycleTheme')">
            <DouIcon>
              <SunIcon v-if="theme === 'light'" />
              <BookOpenIcon v-else-if="theme === 'sepia'" />
              <MoonIcon v-else />
            </DouIcon>
          </DouButton>
        </DouTooltip>

        <DouButton size="sm" variant="outline" @click="emit('askAi', { code: activeCode, output: activeOutput })">
          <template #leading><DouIcon><SparklesIcon /></DouIcon></template>
          AI 抽屉
        </DouButton>
      </DouToolbar>
    </DouLayoutHeader>

    <div class="zen-body">
      <div class="zen-stage" :class="{ 'is-full': fullWidth }">
        <div class="zen-frame">
          <div class="ed-canvas" style="--dou-code-editor-font-size: 13.5px; --dou-code-editor-line-height: 22px;">
            <div v-if="running" class="ed-run-beam" />
            <DouCodeEditor
              v-if="editorView === 'code'"
              v-model="activeCode"
              v-model:selection="selection"
              :language="isCpp ? ascendc : python"
              :extensions="extensions"
              :diagnostics="diagnostics"
              :bordered="false"
              :minimap="showMinimap"
              :tab-size="4"
              aria-label="纯净编码工作台编辑器"
            />
            <DouCodeDiff
              v-else
              v-model="activeCode"
              :original="diffOriginal"
              :language="isCpp ? ascendc : python"
              :extensions="extensions"
              mode="auto"
              editable
              :bordered="false"
              :tab-size="4"
            />
          </div>
        </div>
      </div>

      <aside v-if="showRef" class="zen-ref">
        <DouCard v-if="lesson" :title="lesson.title" padding="sm" style="margin-bottom: 14px;">
          <p class="muted" style="margin: 0; font-size: 12.5px;">
            {{ lesson.summary || '按 ⌘↵ 运行验证，按 ⌘L 将选中代码送入 AI 伴学。' }}
          </p>
        </DouCard>

        <div class="faint" style="font-size: 12px; font-weight: 600; margin-bottom: 8px;">Ascend 910B 工程速查卡</div>
        <div style="display: flex; flex-direction: column; gap: 8px;">
          <DouCard v-for="item in CHEATSHEET_910B" :key="item.title" :title="item.title" padding="sm">
            <div class="muted" style="font-size: 12.5px; line-height: 1.55;">{{ item.body }}</div>
          </DouCard>
        </div>
      </aside>
    </div>

    <DouDrawer v-model:open="resultOpen" placement="bottom" title="纯净编码 · 运行诊断" :size="360">
      <DouTabs v-model="resultTab" size="sm" height="100%">
        <DouTabPanel v-if="target === 'course'" value="tests" label="判题结果与输入用例">
          <TestResultsPanel
            :run-result="courseRunResult"
            :cases="cases || []"
            :prev-pass-count="null"
            @ask-ai-on-error="emit('askAi', { code: activeCode, output: activeOutput })"
          />
        </DouTabPanel>
        <DouTabPanel v-if="isCpp" value="trace" label="910B 硬件轨迹" :icon="CpuIcon">
          <div style="height: 100%; overflow-y: auto;">
            <NpuTracePanel
              :trace="activeTrace"
              :run-result="target === 'course' ? courseRunResult : scratchResult"
            />
          </div>
        </DouTabPanel>
        <DouTabPanel value="console" label="标准输出" :icon="TerminalIcon">
          <div style="padding: 12px 0; height: 100%; overflow-y: auto;">
            <pre v-if="activeOutput" class="console-pre">{{ activeOutput }}</pre>
            <DouEmpty v-else size="sm" title="暂无输出" />
          </div>
        </DouTabPanel>
      </DouTabs>
    </DouDrawer>
  </div>
</template>
