<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { toast } from 'dou-ui'
import { createCodeHighlighter, json, python, shell } from '@dou-ui/code'
import type {
  HealthStatus,
  LabRunResult,
  LabTemplate,
  LearnLayout,
  LessonDetail,
  LessonProgress,
  LessonStub,
  QuizAnswerState,
  ReviewAnswerState,
  RunResult,
  SourceLandmark,
  ThemeMode,
  WorkMode,
  ZenTarget,
} from './types'
import { api } from './api'
import { ascendc } from './editor/ascendc'
import { applyTheme, loadSavedTheme, nextTheme } from './themes'
import { CATEGORY_ORDER } from './data/templates'
import { useChatStore } from './stores/chatStore'
import CommandPalette from './components/CommandPalette.vue'
import SidebarNav from './components/SidebarNav.vue'
import TopBar from './components/TopBar.vue'
import LessonReader from './components/LessonReader.vue'
import ExerciseEditorPanel from './components/ExerciseEditorPanel.vue'
import TestResultsPanel from './components/TestResultsPanel.vue'
import NpuTracePanel from './components/NpuTracePanel.vue'
import LabView from './components/LabView.vue'
import ChatWorkspace from './components/ChatWorkspace.vue'
import ZenView from './components/ZenView.vue'
import AiDrawer from './components/AiDrawer.vue'
import DashboardDialog from './components/DashboardDialog.vue'
import SettingsDialog from './components/SettingsDialog.vue'
import { CheckCircleIcon, CpuIcon, TerminalIcon } from '@dou-ui/icons'

// 全局注册一次高亮器，所有 DouMarkdown / DouCodeBlock 共享统一 WCAG AA 语法高亮
const codeHighlight = createCodeHighlighter([python, ascendc, shell, json])
const providerDefaults = {
  DouCodeBlock: { highlight: codeHighlight },
}

const chatStore = useChatStore()

const theme = ref<ThemeMode>(loadSavedTheme())
const workMode = ref<WorkMode>('learn')
const prevWorkMode = ref<'learn' | 'lab' | 'chat'>('learn')
const sidebarCollapsed = ref(window.innerWidth <= 960)

const health = ref<HealthStatus | null>(null)
const lessons = ref<LessonStub[]>([])
const progress = ref<Record<string, LessonProgress>>({})
const labTemplates = ref<LabTemplate[]>([])
const sourceLandmarks = ref<SourceLandmark[]>([])

const activeLesson = ref<LessonDetail | null>(null)
const starterFiles = ref<Record<string, string>>({})
const codeFiles = ref<Record<string, string>>({})
const lastPassedFiles = ref<Record<string, string>>({})
const activeFile = ref('')
const quizResults = ref<Record<string, QuizAnswerState>>({})
const reviewResults = ref<Record<string, ReviewAnswerState>>({})

const saveState = ref('')
const courseRunning = ref(false)
const courseRunResult = ref<RunResult | null>(null)
const courseCycleHistory = ref<number[]>([])
const prevPassCount = ref<number | null>(null)
let courseAbort: AbortController | null = null
let saveTimer: ReturnType<typeof setTimeout> | null = null

const readingProgress = ref(0)

// Overlays & dockable AI pane
const commandOpen = ref(false)
const aiDrawerOpen = ref(false)
const AI_DOCK_KEY = 'lp.dou.ai.dock'
const AI_WIDTH_KEY = 'lp.dou.ai.width'
const aiDocked = ref(
  localStorage.getItem(AI_DOCK_KEY) === null
    ? window.innerWidth >= 1100
    : localStorage.getItem(AI_DOCK_KEY) === '1',
)
const aiWidth = ref(Math.min(760, Math.max(360, Number(localStorage.getItem(AI_WIDTH_KEY)) || 440)))
watch(aiDocked, (v) => {
  try { localStorage.setItem(AI_DOCK_KEY, v ? '1' : '0') } catch { /* ignore */ }
})
watch(aiWidth, (v) => {
  try { localStorage.setItem(AI_WIDTH_KEY, String(Math.round(v))) } catch { /* ignore */ }
})
const dashboardOpen = ref(false)
const settingsOpen = ref(false)

// Clean persistent splitter layout (replaces DouDock)
const LEARN_LAYOUT_KEY = 'lp.dou.learn.layout'
const SPLIT_X_KEY = 'lp.dou.split.x'
const SPLIT_Y_KEY = 'lp.dou.split.y'

const savedLayout = localStorage.getItem(LEARN_LAYOUT_KEY)
const learnLayout = ref<LearnLayout>(
  savedLayout === 'read' || savedLayout === 'code' || savedLayout === 'split' ? savedLayout : 'split',
)
const splitX = ref(Math.min(72, Math.max(28, Number(localStorage.getItem(SPLIT_X_KEY)) || 48)))
const splitY = ref(Math.min(78, Math.max(30, Number(localStorage.getItem(SPLIT_Y_KEY)) || 62)))
const outTab = ref<string>('tests')

watch(learnLayout, (v) => {
  try { localStorage.setItem(LEARN_LAYOUT_KEY, v) } catch { /* ignore */ }
})
watch(splitX, (v) => {
  try { localStorage.setItem(SPLIT_X_KEY, String(Math.round(v))) } catch { /* ignore */ }
})
watch(splitY, (v) => {
  try { localStorage.setItem(SPLIT_Y_KEY, String(Math.round(v))) } catch { /* ignore */ }
})

// Lab mirror for Zen & AI context
const labState = ref<{ templateId: string; title: string; code: string; starterCode: string; lastRun: LabRunResult | null }>({
  templateId: '__blank__',
  title: '910B 算子实验室',
  code: '',
  starterCode: '',
  lastRun: null,
})

// Component refs
const sidebarRef = ref<InstanceType<typeof SidebarNav> | null>(null)
const lessonReaderRef = ref<InstanceType<typeof LessonReader> | null>(null)
const labRef = ref<InstanceType<typeof LabView> | null>(null)
const zenRef = ref<InstanceType<typeof ZenView> | null>(null)

const hasExercise = computed(() => !!activeLesson.value?.exercise)
const courseIsAscend = computed(() => {
  const lang = (activeLesson.value?.exercise?.language || '').toLowerCase()
  return lang === 'ascendc' || lang === 'cpp' || activeFile.value.endsWith('.cpp')
})

function setLearnLayout(layout: LearnLayout) {
  if (workMode.value !== 'learn') setWorkMode('learn')
  learnLayout.value = layout
}

// ---------------------------------------------------------------------------
// Lesson Ordering & Sync with Shared Chat Store
// ---------------------------------------------------------------------------
const orderedLessons = computed(() =>
  lessons.value.slice().sort((a, b) => {
    const ia = CATEGORY_ORDER.indexOf(a.category || '')
    const ib = CATEGORY_ORDER.indexOf(b.category || '')
    const ca = ia === -1 ? 999 : ia
    const cb = ib === -1 ? 999 : ib
    if (ca !== cb) return ca - cb
    return a.order - b.order
  }),
)

const currentIdx = computed(() =>
  activeLesson.value ? orderedLessons.value.findIndex((l) => l.id === activeLesson.value!.id) : -1,
)
const prevLesson = computed(() => (currentIdx.value > 0 ? orderedLessons.value[currentIdx.value - 1]! : null))
const nextLesson = computed(() =>
  currentIdx.value >= 0 && currentIdx.value < orderedLessons.value.length - 1
    ? orderedLessons.value[currentIdx.value + 1]!
    : null,
)
const activeLessonStatus = computed<'todo' | 'reading' | 'done'>(() =>
  activeLesson.value ? progress.value[activeLesson.value.id]?.status || 'todo' : 'todo',
)

function syncChatContext() {
  const kind = workMode.value === 'lab' ? 'lab' : workMode.value === 'zen' ? 'zen' : 'lesson'
  const code = kind === 'lab' ? labState.value.code : codeFiles.value[activeFile.value] || ''
  const output =
    kind === 'lab' && labState.value.lastRun
      ? [labState.value.lastRun.compile_output, labState.value.lastRun.stderr, labState.value.lastRun.stdout, labState.value.lastRun.error]
          .filter(Boolean)
          .join('\n')
      : courseRunResult.value
        ? [courseRunResult.value.stderr, courseRunResult.value.stdout, courseRunResult.value.error].filter(Boolean).join('\n')
        : ''

  chatStore.updateContext({
    kind,
    key: kind === 'lab' ? `lab:${labState.value.templateId}` : `lesson:${activeLesson.value?.id || 'home'}`,
    label:
      kind === 'lab'
        ? `910B 实验室 · ${labState.value.title}`
        : activeLesson.value
          ? `课程 · ${activeLesson.value.title}`
          : '系统实训平台',
    lessonId: activeLesson.value?.id || '',
    lessonTitle: activeLesson.value?.title || '',
    code,
    codeFilename: kind === 'lab' ? 'kernel.cpp' : activeFile.value || 'solution',
    output,
  })
}

watch([workMode, activeLesson, activeFile, courseRunResult, labState], syncChatContext, { deep: true })

// ---------------------------------------------------------------------------
// Actions
// ---------------------------------------------------------------------------
function cycleTheme() {
  theme.value = nextTheme(theme.value)
  applyTheme(theme.value)
}

function setWorkMode(mode: WorkMode, zenTarget?: ZenTarget) {
  if (mode === 'zen') {
    if (workMode.value !== 'zen') prevWorkMode.value = workMode.value
    workMode.value = 'zen'
    if (zenTarget) window.setTimeout(() => zenRef.value?.setTarget(zenTarget), 0)
  } else {
    workMode.value = mode
    if (mode === 'chat') aiDrawerOpen.value = false
  }
  try {
    const hash =
      mode === 'zen'
        ? '#/zen'
        : mode === 'lab'
          ? '#/lab'
          : mode === 'chat'
            ? '#/chat'
            : activeLesson.value
              ? `#/lesson/${encodeURIComponent(activeLesson.value.id)}`
              : ''
    if (hash && location.hash !== hash) history.replaceState(null, '', hash)
  } catch {
    /* ignore */
  }
}

async function refreshHealth() {
  try { health.value = await api.health() } catch { /* ignore */ }
}

async function refreshProgress() {
  try { progress.value = await api.progress() } catch { /* ignore */ }
}

async function openLesson(id: string) {
  if (saveTimer) {
    clearTimeout(saveTimer)
    saveTimer = null
    await saveCourseCode(false)
  }
  try {
    const res = await api.lesson(id)
    activeLesson.value = res.lesson
    starterFiles.value = { ...(res.starter || {}) }
    codeFiles.value = { ...(res.starter || {}), ...(res.saved || {}) }
    lastPassedFiles.value = progress.value[id]?.passed && res.saved ? { ...res.saved } : {}
    activeFile.value = Object.keys(codeFiles.value)[0] || ''
    quizResults.value = res.quiz_results || {}
    reviewResults.value = res.review_results || {}
    courseRunResult.value = null
    courseCycleHistory.value = []
    prevPassCount.value = null
    outTab.value = 'tests'
    saveState.value = res.saved ? '已恢复上次代码' : ''
    chatStore.updateContext({ selection: null })
    localStorage.setItem('lp.dou.lastLesson', id)
    document.title = `${res.lesson.title} · 系统实训平台`

    if (!progress.value[id] || progress.value[id]!.status === 'todo') {
      api.saveProgress({ lesson_id: id, status: 'reading' }).then(refreshProgress).catch(() => {})
    }
    if (workMode.value === 'learn') {
      history.replaceState(null, '', `#/lesson/${encodeURIComponent(id)}`)
    }
  } catch (e) {
    toast.danger(`加载课程失败：${(e as Error).message}`)
  }
}

async function toggleLessonComplete() {
  if (!activeLesson.value) return
  const id = activeLesson.value.id
  const nextStatus = activeLessonStatus.value === 'done' ? 'reading' : 'done'
  try {
    await api.saveProgress({ lesson_id: id, status: nextStatus })
    await refreshProgress()
    toast.success(nextStatus === 'done' ? '已标记为学完' : '已改为学习中')
  } catch (e) {
    toast.danger((e as Error).message)
  }
}

function onUpdateCourseCode(file: string, code: string) {
  codeFiles.value[file] = code
  saveState.value = '未保存…'
  if (saveTimer) clearTimeout(saveTimer)
  saveTimer = setTimeout(() => {
    saveTimer = null
    saveCourseCode(false)
  }, 1100)
}

async function saveCourseCode(showNotice = true) {
  if (!activeLesson.value?.exercise) return
  try {
    await api.saveProgress({ lesson_id: activeLesson.value.id, files: codeFiles.value })
    saveState.value = '已保存'
    if (showNotice) toast.success('代码已保存', { duration: 1300 })
  } catch (e) {
    saveState.value = '保存失败'
    if (showNotice) toast.danger((e as Error).message)
  }
}

async function runCourseTests() {
  if (!activeLesson.value?.exercise || courseRunning.value) return
  await saveCourseCode(false)
  if (courseRunResult.value?.tests?.length) {
    prevPassCount.value = courseRunResult.value.tests.filter((t) => t.pass).length
  }
  courseRunning.value = true
  courseAbort = new AbortController()
  try {
    const res = await api.runLesson(
      { lesson_id: activeLesson.value.id, files: codeFiles.value },
      courseAbort.signal,
    )
    courseRunResult.value = res
    const cyc = Number(res.trace?.total_cycles ?? (typeof res.trace?.cycles === 'number' ? res.trace.cycles : (res.trace?.cycles as Record<string, unknown> | undefined)?.total) ?? 0)
    if (cyc > 0) courseCycleHistory.value = [...courseCycleHistory.value.slice(-11), cyc]
    if (res.ok) lastPassedFiles.value = { ...codeFiles.value }
    await refreshProgress()

    if (!res.ok && !res.tests?.length && (res.stderr || res.error)) {
      outTab.value = 'console'
    } else {
      outTab.value = 'tests'
    }

    const passed = (res.tests || []).filter((t) => t.pass).length
    const total = (res.tests || []).length
    if (res.ok) toast.success(total ? `全部通过 (${passed}/${total})` : '运行通过')
    else toast.warning(total ? `通过 ${passed}/${total} 项，请查看诊断` : '运行未通过')
  } catch (e) {
    if ((e as Error).name !== 'AbortError') toast.danger((e as Error).message)
  } finally {
    courseRunning.value = false
    courseAbort = null
  }
}

function cancelCourseRun() {
  courseAbort?.abort()
  courseRunning.value = false
  toast('已中止本次运行')
}

async function resetStarter() {
  if (!activeFile.value) return
  codeFiles.value[activeFile.value] = starterFiles.value[activeFile.value] ?? ''
  await saveCourseCode(false)
  toast.success(`已将 ${activeFile.value} 恢复为初始骨架`)
}

function openCodeInLab(src: string) {
  setWorkMode('lab')
  window.setTimeout(() => labRef.value?.loadCodeIntoBlank(src), 30)
  toast.success('已带入 910B 实验室（空白工作区）')
}

function openAiQuick(opts?: {
  prompt?: string
  selection?: { text: string; startLine: number; endLine: number } | null
  includeCode?: boolean
  includeOutput?: boolean
  sourceRef?: string
  sourceSnippet?: string
}) {
  if (opts?.selection !== undefined) chatStore.updateContext({ selection: opts.selection })
  if (opts?.sourceRef !== undefined) chatStore.updateContext({ sourceRef: opts.sourceRef, sourceSnippet: opts.sourceSnippet || '' })
  if (opts?.includeCode !== undefined) chatStore.includeCode.value = opts.includeCode
  if (opts?.includeOutput !== undefined) chatStore.includeOutput.value = opts.includeOutput
  if (workMode.value !== 'chat') aiDrawerOpen.value = true
  if (opts?.prompt) chatStore.sendMessage(opts.prompt)
}

function jumpLandmark(lm: SourceLandmark) {
  setWorkMode('learn')
  if (learnLayout.value === 'code') learnLayout.value = 'split'
  window.setTimeout(() => lessonReaderRef.value?.openSourceLandmark(lm), 50)
}

function onGlobalKeydown(e: KeyboardEvent) {
  if (e.isComposing) return
  const target = e.target as HTMLElement | null
  const isTyping = !!(target && (target.matches('input, textarea, select') || target.isContentEditable))

  if ((e.metaKey || e.ctrlKey) && e.shiftKey && (e.key === 'z' || e.key === 'Z')) {
    e.preventDefault()
    if (workMode.value === 'zen') setWorkMode(prevWorkMode.value)
    else setWorkMode('zen')
    return
  }
  if ((e.metaKey || e.ctrlKey) && !e.shiftKey && !e.altKey && (e.key === 'j' || e.key === 'J')) {
    e.preventDefault()
    if (workMode.value === 'chat') setWorkMode('learn')
    else aiDrawerOpen.value = !aiDrawerOpen.value
    return
  }
  if ((e.metaKey || e.ctrlKey) && e.shiftKey && ['Digit1', 'Digit2', 'Digit3'].includes(e.code)) {
    e.preventDefault()
    setLearnLayout(e.code === 'Digit1' ? 'split' : e.code === 'Digit2' ? 'read' : 'code')
    return
  }
  if (e.key === '/' && !isTyping && !e.metaKey && !e.ctrlKey && workMode.value !== 'zen') {
    e.preventDefault()
    sidebarCollapsed.value = false
    window.setTimeout(() => sidebarRef.value?.focusSearch(), 40)
  }
}

function openLabTemplate(id: string) {
  setWorkMode('lab')
  window.setTimeout(() => labRef.value?.loadTemplate(id), 30)
}

async function syncFromHash() {
  const hash = decodeURIComponent(location.hash || '')
  if (hash.startsWith('#/lab')) {
    if (workMode.value !== 'lab') setWorkMode('lab')
    return
  }
  if (hash.startsWith('#/chat')) {
    if (workMode.value !== 'chat') setWorkMode('chat')
    return
  }
  if (hash.startsWith('#/zen')) {
    if (workMode.value !== 'zen') setWorkMode('zen')
    return
  }
  const lessonMatch = hash.match(/^#\/lesson\/(.+)$/)
  if (lessonMatch?.[1]) {
    const targetId = lessonMatch[1]
    if (workMode.value !== 'learn') setWorkMode('learn')
    if (activeLesson.value?.id !== targetId && lessons.value.some((l) => l.id === targetId)) {
      await openLesson(targetId)
    }
  }
}

async function boot() {
  applyTheme(theme.value)
  chatStore.loadSessions()
  chatStore.loadConfig()
  try {
    const [listRes, h, srcRes] = await Promise.all([
      api.lessons(),
      api.health(),
      api.sources().catch(() => ({ files: [], landmarks: [] })),
    ])
    lessons.value = listRes.lessons || []
    progress.value = listRes.progress || {}
    health.value = h
    sourceLandmarks.value = srcRes.landmarks || []

    const hash = decodeURIComponent(location.hash || '')
    const lessonMatch = hash.match(/^#\/lesson\/(.+)$/)
    const lastId = localStorage.getItem('lp.dou.lastLesson') || ''
    const first =
      lessons.value.find((l) => l.id === (lessonMatch?.[1] || '')) ||
      lessons.value.find((l) => l.id === lastId) ||
      lessons.value.find((l) => l.id === '60-cann-roadmap-and-resources') ||
      orderedLessons.value[0]

    if (first) await openLesson(first.id)
    if (hash.startsWith('#/lab')) setWorkMode('lab')
    else if (hash.startsWith('#/chat')) setWorkMode('chat')
    else if (hash.startsWith('#/zen')) setWorkMode('zen')
  } catch (e) {
    toast.danger(`平台初始化失败：${(e as Error).message}`)
  }
}

onMounted(() => {
  window.addEventListener('keydown', onGlobalKeydown)
  window.addEventListener('hashchange', syncFromHash)
  boot()
})

onBeforeUnmount(() => {
  window.removeEventListener('keydown', onGlobalKeydown)
  window.removeEventListener('hashchange', syncFromHash)
})
</script>

<template>
  <DouConfigProvider :defaults="providerDefaults">
    <DouToastViewport stacked />

    <!-- Global ⌘K Command Palette -->
    <CommandPalette
      v-model:open="commandOpen"
      :lessons="lessons"
      :progress="progress"
      :lab-templates="labTemplates"
      :landmarks="sourceLandmarks"
      :theme="theme"
      @select-lesson="(id) => { setWorkMode('learn'); openLesson(id) }"
      @select-lab-template="openLabTemplate"
      @jump-landmark="jumpLandmark"
      @set-work-mode="(m) => setWorkMode(m)"
      @set-learn-layout="setLearnLayout"
      @cycle-theme="cycleTheme"
      @open-dashboard="dashboardOpen = true"
      @open-settings="settingsOpen = true"
      @toggle-ai-drawer="aiDrawerOpen = !aiDrawerOpen"
    />

    <!-- Fullscreen Pure Coding Mode (⌘⇧Z) -->
    <ZenView
      v-if="workMode === 'zen'"
      ref="zenRef"
      :theme="theme"
      :lesson="activeLesson"
      :course-code="codeFiles[activeFile] || ''"
      :course-starter="starterFiles[activeFile] || ''"
      :course-file="activeFile"
      :course-is-ascend="courseIsAscend"
      :lab-code="labState.code"
      :lab-starter="labState.starterCode"
      :cases="activeLesson?.exercise?.cases || []"
      :course-run-result="courseRunResult"
      @exit="setWorkMode(prevWorkMode)"
      @cycle-theme="cycleTheme"
      @update:course-code="(v) => activeFile && onUpdateCourseCode(activeFile, v)"
      @update:lab-code="(v) => { labState.code = v; labRef?.setCode(v) }"
      @save-course="saveCourseCode(true)"
      @run-course="runCourseTests"
      @ask-ai="(p) => openAiQuick({ selection: p.selection || null, includeCode: true, includeOutput: !!p.output })"
    />

    <!-- Root Application Shell -->
    <DouLayout v-else class="lp-layout">
      <SidebarNav
        ref="sidebarRef"
        v-model:collapsed="sidebarCollapsed"
        :lessons="lessons"
        :progress="progress"
        :active-lesson-id="activeLesson?.id || ''"
        :health="health"
        @select-lesson="(id) => { if (workMode !== 'learn') setWorkMode('learn'); openLesson(id) }"
        @open-dashboard="dashboardOpen = true"
        @open-settings="settingsOpen = true"
        @refresh-health="refreshHealth"
      />

      <div class="lp-main-wrap">
        <TopBar
          :sidebar-collapsed="sidebarCollapsed"
          :work-mode="workMode"
          :learn-layout="learnLayout"
          :lesson-title="activeLesson?.title || '交互式编程与系统实训平台'"
          :theme="theme"
          :reading-progress="readingProgress"
          :ai-drawer-open="aiDrawerOpen"
          :has-exercise="hasExercise"
          @expand-sidebar="sidebarCollapsed = false"
          @update:work-mode="(m) => setWorkMode(m)"
          @update:learn-layout="setLearnLayout"
          @open-command="commandOpen = true"
          @cycle-theme="cycleTheme"
          @toggle-ai-drawer="aiDrawerOpen = !aiDrawerOpen"
        />

        <div class="lp-stage-row">
        <DouLayoutMain class="lp-stage">
          <!-- Mode 1: Course Learning — Clean Card / DouSplitter Workbench -->
          <template v-if="workMode === 'learn'">
            <!-- Reading-only lesson or Read-only layout: clean full card with NO tab chrome -->
            <div v-if="!hasExercise || learnLayout === 'read'" class="lp-surface-card">
              <LessonReader
                ref="lessonReaderRef"
                :lesson="activeLesson"
                :status="activeLessonStatus"
                :initial-quiz-results="quizResults"
                :initial-review-results="reviewResults"
                :prev-lesson="prevLesson"
                :next-lesson="nextLesson"
                @toggle-complete="toggleLessonComplete"
                @select-lesson="openLesson"
                @progress-updated="refreshProgress"
                @landmarks-loaded="(l) => (sourceLandmarks = l)"
                @ask-about-source="(p) => openAiQuick({ sourceRef: p.refText, sourceSnippet: p.snippet, includeCode: false })"
                @ask-ai-about-lesson="(p) => openAiQuick({ prompt: p, includeCode: false })"
                @reading-progress="(pct) => (readingProgress = pct)"
              />
            </div>

            <!-- Code-focused layout: Editor top + Diagnostics bottom -->
            <div v-else-if="learnLayout === 'code'" class="lp-split-wrap">
              <DouSplitter v-model="splitY" direction="vertical" unit="percent" :min="30" :max="78" style="height: 100%; width: 100%;">
                <template #start>
                  <div style="height: 100%; padding-bottom: 5px;">
                    <div class="lp-split-card">
                      <ExerciseEditorPanel
                        v-if="activeLesson?.exercise"
                        :exercise="activeLesson.exercise"
                        :files="codeFiles"
                        :starter="starterFiles"
                        :last-passed-files="lastPassedFiles"
                        :active-file="activeFile"
                        :save-state="saveState"
                        :running="courseRunning"
                        :run-result="courseRunResult"
                        @update:active-file="(f) => (activeFile = f)"
                        @update-code="onUpdateCourseCode"
                        @save="saveCourseCode(true)"
                        @run="runCourseTests"
                        @cancel-run="cancelCourseRun"
                        @reset-starter="resetStarter"
                        @open-zen="setWorkMode('zen', 'course')"
                        @open-in-lab="openCodeInLab"
                        @ask-ai="(sel) => openAiQuick({ selection: sel || null, includeCode: true })"
                      />
                    </div>
                  </div>
                </template>
                <template #end>
                  <div style="height: 100%; padding-top: 5px;">
                    <div class="lp-split-card">
                      <DouTabs v-model="outTab" size="sm" height="100%" class="lp-out-tabs">
                        <DouTabPanel value="tests" label="测试与输入用例" :icon="CheckCircleIcon">
                          <TestResultsPanel
                            :run-result="courseRunResult"
                            :cases="activeLesson?.exercise?.cases || []"
                            :prev-pass-count="prevPassCount"
                            @ask-ai-on-error="openAiQuick({ includeCode: true, includeOutput: true })"
                          />
                        </DouTabPanel>
                        <DouTabPanel v-if="courseIsAscend" value="trace" label="910B 硬件轨迹" :icon="CpuIcon">
                          <div style="height: 100%; overflow-y: auto;">
                            <NpuTracePanel
                              :trace="courseRunResult?.trace"
                              :run-result="courseRunResult"
                              :cycle-history="courseCycleHistory"
                            />
                          </div>
                        </DouTabPanel>
                        <DouTabPanel value="console" label="标准输出" :icon="TerminalIcon">
                          <div style="height: 100%; overflow-y: auto; padding: 14px 0; display: flex; flex-direction: column; gap: 10px;">
                            <div v-if="courseRunResult?.stderr">
                              <div class="faint" style="font-size: 11.5px; margin-bottom: 4px;">stderr / 编译诊断</div>
                              <pre class="console-pre is-err">{{ courseRunResult.stderr }}</pre>
                            </div>
                            <div v-if="courseRunResult?.stdout">
                              <div class="faint" style="font-size: 11.5px; margin-bottom: 4px;">stdout</div>
                              <pre class="console-pre">{{ courseRunResult.stdout }}</pre>
                            </div>
                            <DouEmpty v-if="!courseRunResult?.stdout && !courseRunResult?.stderr" size="sm" title="暂无控制台输出" description="运行测试后 stdout / stderr 会实时显示在这里。" />
                          </div>
                        </DouTabPanel>
                      </DouTabs>
                    </div>
                  </div>
                </template>
              </DouSplitter>
            </div>

            <!-- Classic Split layout: Lesson left | Editor top + Diagnostics bottom -->
            <div v-else class="lp-split-wrap">
              <DouSplitter v-model="splitX" direction="horizontal" unit="percent" :min="28" :max="72" style="height: 100%; width: 100%;">
                <template #start>
                  <div style="height: 100%; padding-right: 5px;">
                    <div class="lp-split-card">
                      <LessonReader
                        ref="lessonReaderRef"
                        :lesson="activeLesson"
                        :status="activeLessonStatus"
                        :initial-quiz-results="quizResults"
                        :initial-review-results="reviewResults"
                        :prev-lesson="prevLesson"
                        :next-lesson="nextLesson"
                        @toggle-complete="toggleLessonComplete"
                        @select-lesson="openLesson"
                        @progress-updated="refreshProgress"
                        @landmarks-loaded="(l) => (sourceLandmarks = l)"
                        @ask-about-source="(p) => openAiQuick({ sourceRef: p.refText, sourceSnippet: p.snippet, includeCode: false })"
                        @ask-ai-about-lesson="(p) => openAiQuick({ prompt: p, includeCode: false })"
                        @reading-progress="(pct) => (readingProgress = pct)"
                      />
                    </div>
                  </div>
                </template>
                <template #end>
                  <div style="height: 100%; padding-left: 5px;">
                    <DouSplitter v-model="splitY" direction="vertical" unit="percent" :min="30" :max="78" style="height: 100%; width: 100%;">
                      <template #start>
                        <div style="height: 100%; padding-bottom: 5px;">
                          <div class="lp-split-card">
                            <ExerciseEditorPanel
                              v-if="activeLesson?.exercise"
                              :exercise="activeLesson.exercise"
                              :files="codeFiles"
                              :starter="starterFiles"
                              :last-passed-files="lastPassedFiles"
                              :active-file="activeFile"
                              :save-state="saveState"
                              :running="courseRunning"
                              :run-result="courseRunResult"
                              @update:active-file="(f) => (activeFile = f)"
                              @update-code="onUpdateCourseCode"
                              @save="saveCourseCode(true)"
                              @run="runCourseTests"
                              @cancel-run="cancelCourseRun"
                              @reset-starter="resetStarter"
                              @open-zen="setWorkMode('zen', 'course')"
                              @open-in-lab="openCodeInLab"
                              @ask-ai="(sel) => openAiQuick({ selection: sel || null, includeCode: true })"
                            />
                          </div>
                        </div>
                      </template>
                      <template #end>
                        <div style="height: 100%; padding-top: 5px;">
                          <div class="lp-split-card">
                            <DouTabs v-model="outTab" size="sm" height="100%" class="lp-out-tabs">
                              <DouTabPanel value="tests" label="测试与输入用例" :icon="CheckCircleIcon">
                                <TestResultsPanel
                                  :run-result="courseRunResult"
                                  :cases="activeLesson?.exercise?.cases || []"
                                  :prev-pass-count="prevPassCount"
                                  @ask-ai-on-error="openAiQuick({ includeCode: true, includeOutput: true })"
                                />
                              </DouTabPanel>
                              <DouTabPanel v-if="courseIsAscend" value="trace" label="910B 硬件轨迹" :icon="CpuIcon">
                                <div style="height: 100%; overflow-y: auto;">
                                  <NpuTracePanel
                                    :trace="courseRunResult?.trace"
                                    :run-result="courseRunResult"
                                    :cycle-history="courseCycleHistory"
                                  />
                                </div>
                              </DouTabPanel>
                              <DouTabPanel value="console" label="标准输出" :icon="TerminalIcon">
                                <div style="height: 100%; overflow-y: auto; padding: 14px 0; display: flex; flex-direction: column; gap: 10px;">
                                  <div v-if="courseRunResult?.stderr">
                                    <div class="faint" style="font-size: 11.5px; margin-bottom: 4px;">stderr / 编译诊断</div>
                                    <pre class="console-pre is-err">{{ courseRunResult.stderr }}</pre>
                                  </div>
                                  <div v-if="courseRunResult?.stdout">
                                    <div class="faint" style="font-size: 11.5px; margin-bottom: 4px;">stdout</div>
                                    <pre class="console-pre">{{ courseRunResult.stdout }}</pre>
                                  </div>
                                  <DouEmpty v-if="!courseRunResult?.stdout && !courseRunResult?.stderr" size="sm" title="暂无控制台输出" description="运行测试后 stdout / stderr 会实时显示在这里。" />
                                </div>
                              </DouTabPanel>
                            </DouTabs>
                          </div>
                        </div>
                      </template>
                    </DouSplitter>
                  </div>
                </template>
              </DouSplitter>
            </div>
          </template>

          <!-- Mode 2: 910B Operator Simulator Lab -->
          <LabView
            v-show="workMode === 'lab'"
            ref="labRef"
            @templates-loaded="(l) => (labTemplates = l)"
            @open-zen="setWorkMode('zen', 'lab')"
            @state-sync="(s) => (labState = s)"
            @ask-ai="(p) => openAiQuick({ selection: p.selection || null, includeCode: true, includeOutput: !!p.output })"
          />

          <!-- Mode 3: Standalone Full-Page AI Companion -->
          <ChatWorkspace v-if="workMode === 'chat'" mode="page" />
        </DouLayoutMain>

        <!-- Docked side-by-side AI pane inside workspace row -->
        <AiDrawer
          v-if="workMode !== 'chat' && aiDocked"
          v-model:open="aiDrawerOpen"
          v-model:docked="aiDocked"
          v-model:width="aiWidth"
          @open-full-page="setWorkMode('chat')"
        />
        </div>
      </div>
    </DouLayout>

    <!-- Floating overlay AI drawer when undocked -->
    <AiDrawer
      v-if="workMode !== 'chat' && !aiDocked"
      v-model:open="aiDrawerOpen"
      v-model:docked="aiDocked"
      v-model:width="aiWidth"
      @open-full-page="setWorkMode('chat')"
    />

    <!-- Growth Dashboard & Settings Dialogs -->
    <DashboardDialog
      v-model:open="dashboardOpen"
      :lessons="lessons"
      :progress="progress"
      @open-lesson="(id) => { setWorkMode('learn'); openLesson(id) }"
    />

    <SettingsDialog v-model:open="settingsOpen" @updated="refreshHealth" />
  </DouConfigProvider>
</template>
