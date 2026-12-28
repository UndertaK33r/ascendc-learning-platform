<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { toast, type AnchorItem } from 'dou-ui'
import { DouCodeEditor, defineCodeExtension, type CodeDecoration, type CodeGutterMarker } from '@dou-ui/code'
import type { LessonDetail, LessonStub, QuizAnswerState, ReviewAnswerState, ReviewItem, SourceLandmark } from '@/types'
import { api } from '@/api'
import { ascendc } from '@/editor/ascendc'
import { parseSourceRef, preprocessLessonMarkdown, renderKatex } from '@/utils/lessonMarkdown'
import SourcePanel from './SourcePanel.vue'
import {
  ArrowLeftIcon,
  ArrowRightIcon,
  CheckCircleIcon,
  CheckIcon,
  FileCodeIcon,
  ListTreeIcon,
  PanelRightCloseIcon,
  PanelRightOpenIcon,
  SparklesIcon,
} from '@dou-ui/icons'

const props = defineProps<{
  lesson: LessonDetail | null
  status: 'todo' | 'reading' | 'done'
  initialQuizResults: Record<string, QuizAnswerState>
  initialReviewResults: Record<string, ReviewAnswerState>
  prevLesson: LessonStub | null
  nextLesson: LessonStub | null
}>()

const emit = defineEmits<{
  toggleComplete: []
  selectLesson: [id: string]
  progressUpdated: []
  askAiAboutLesson: [prompt: string]
  askAboutSource: [payload: { refText: string; snippet: string }]
  landmarksLoaded: [landmarks: SourceLandmark[]]
  readingProgress: [pct: number]
}>()

const sourceDrawerOpen = ref(false)
const sourcePanelRef = ref<InstanceType<typeof SourcePanel> | null>(null)

const hasSourceRefs = computed(() => {
  const md = props.lesson?.markdown || ''
  return md.includes('[[src:') || !!(props.lesson?.review?.some((r) => r.source_ref))
})

function openSourceRef(refText?: string) {
  sourceDrawerOpen.value = true
  window.setTimeout(() => {
    if (refText) sourcePanelRef.value?.jumpRef(refText)
  }, 40)
}

function openSourceLandmark(lm: SourceLandmark) {
  sourceDrawerOpen.value = true
  window.setTimeout(() => {
    sourcePanelRef.value?.jumpLandmark(lm)
  }, 40)
}

defineExpose({ openSourceRef, openSourceLandmark })

const TOC_STORAGE_KEY = 'lp.dou.toc.collapsed'

const layoutRef = ref<HTMLElement | null>(null)
const scrollRef = ref<HTMLElement | null>(null)
const paneWidth = ref(960)
const tocCollapsed = ref(localStorage.getItem(TOC_STORAGE_KEY) === '1')
const tocPopoverOpen = ref(false)
const anchorItems = ref<AnchorItem[]>([])
const activeAnchor = ref('')
let scrollRaf = 0
let resizeObs: ResizeObserver | null = null

const quizDrafts = ref<Record<string, string>>({})
const quizResults = ref<Record<string, QuizAnswerState>>({})
const quizSubmitting = ref(false)

const reviewSelectedLines = ref<Record<string, number[]>>({})
const reviewSelectedCat = ref<Record<string, string>>({})
const reviewResults = ref<Record<string, ReviewAnswerState>>({})
const reviewSubmitting = ref<Record<string, boolean>>({})

const scrollTargetFn = () => scrollRef.value

const canPinToc = computed(() => paneWidth.value >= 820)
const showSideToc = computed(() => anchorItems.value.length > 0 && canPinToc.value && !tocCollapsed.value)

function setTocCollapsed(next: boolean) {
  tocCollapsed.value = next
  try {
    localStorage.setItem(TOC_STORAGE_KEY, next ? '1' : '0')
  } catch {
    /* ignore */
  }
}

const processedMarkdown = computed(() => preprocessLessonMarkdown(props.lesson?.markdown || ''))

// 提取整课 Markdown 中的全部图片地址，供 DouImage previewList 一键画廊翻阅
const lessonImages = computed(() => {
  const md = props.lesson?.markdown || ''
  const out: Array<{ src: string; alt: string }> = []
  const re = /!\[([^\]]*)\]\(([^)\s]+)(?:\s+"([^"]*)")?\)/g
  let m: RegExpExecArray | null
  while ((m = re.exec(md)) !== null) {
    out.push({ src: m[2]!, alt: m[3] || m[1] || '教学架构图' })
  }
  return out
})

// 精简两级面包屑，避免把长课名塞进面包屑导致折行裁切
const breadcrumbs = computed(() => {
  if (!props.lesson) return []
  return [
    { label: '课程目录' },
    { label: props.lesson.category || '未分类' },
  ]
})

const estMinutes = computed(() => Math.max(2, Math.round((props.lesson?.markdown || '').length / 520)))

function decodeSafe(raw: string): string {
  try {
    return decodeURIComponent(raw)
  } catch {
    return raw
  }
}

watch(
  () => props.lesson?.id,
  async () => {
    quizDrafts.value = {}
    quizResults.value = { ...props.initialQuizResults }
    for (const [qid, res] of Object.entries(props.initialQuizResults)) {
      if (res.answer) quizDrafts.value[qid] = res.answer
    }
    reviewSelectedLines.value = {}
    reviewSelectedCat.value = {}
    reviewResults.value = { ...props.initialReviewResults }
    for (const [rid, res] of Object.entries(props.initialReviewResults)) {
      reviewSelectedLines.value[rid] = [...(res.selected_lines || [])]
      reviewSelectedCat.value[rid] = res.category || ''
    }
    if (scrollRef.value) scrollRef.value.scrollTop = 0
    await nextTick()
    buildAnchors()
    reportProgress()
  },
  { immediate: true },
)

onMounted(() => {
  if (layoutRef.value && typeof ResizeObserver !== 'undefined') {
    paneWidth.value = layoutRef.value.clientWidth || 960
    resizeObs = new ResizeObserver((entries) => {
      const w = entries[0]?.contentRect.width
      if (typeof w === 'number' && w > 0) paneWidth.value = Math.round(w)
    })
    resizeObs.observe(layoutRef.value)
  }
})

onBeforeUnmount(() => {
  resizeObs?.disconnect()
  resizeObs = null
  if (scrollRaf) cancelAnimationFrame(scrollRaf)
})

function buildAnchors() {
  const root = scrollRef.value
  if (!root) return
  const els = [...root.querySelectorAll<HTMLElement>('.lesson-md h2')]
  const list: AnchorItem[] = els.map((el, i) => {
    const id = `lesson-sec-${i}`
    el.id = id
    return { href: `#${id}`, title: el.textContent?.trim() || `第 ${i + 1} 节` }
  })
  if (props.lesson?.review?.length) list.push({ href: '#review-section', title: '代码审视挑战' })
  if (props.lesson?.quiz?.length) list.push({ href: '#quiz-section', title: '课后自测' })
  anchorItems.value = list
}

function reportProgress() {
  const root = scrollRef.value
  if (!root) return
  const total = root.scrollHeight - root.clientHeight
  const pct = total > 0 ? Math.min(100, Math.max(0, Math.round((root.scrollTop / total) * 100))) : 0
  emit('readingProgress', pct)
}

function onScroll() {
  if (scrollRaf) return
  scrollRaf = requestAnimationFrame(() => {
    scrollRaf = 0
    reportProgress()
  })
}

function toggleReviewLine(reviewId: string, actualLine: number) {
  const cur = new Set(reviewSelectedLines.value[reviewId] || [])
  if (cur.has(actualLine)) cur.delete(actualLine)
  else cur.add(actualLine)
  reviewSelectedLines.value[reviewId] = [...cur].sort((a, b) => a - b)
}

/**
 * 为每道代码审视题构建基于 @dou-ui/code 原生 CodeGutter + CodeDecoration 的交互式审视扩展：
 * 点击行号槽标红嫌疑行，提交后实时高亮「命中绿 / 漏选红」。
 */
function reviewExtensionFor(item: ReviewItem) {
  return [
    defineCodeExtension({
      name: `review-${item.id}`,
      gutters: [
        {
          name: 'suspect',
          width: 22,
          markers(ctx): CodeGutterMarker[] {
            const picked = new Set(reviewSelectedLines.value[item.id] || [])
            const res = reviewResults.value[item.id]
            const expected = new Set(res?.expected_lines || [])
            const out: CodeGutterMarker[] = []
            for (let ln = 1; ln <= ctx.doc.lines; ln++) {
              const actual = item.start_line + ln - 1
              if (res && expected.has(actual)) {
                out.push({
                  line: ln,
                  text: picked.has(actual) ? '✓' : '!',
                  title: picked.has(actual) ? `L${actual} 命中真实缺陷行` : `L${actual} 真实缺陷行（漏选）`,
                })
              } else if (picked.has(actual)) {
                out.push({
                  line: ln,
                  text: '●',
                  title: `已标记嫌疑行 L${actual}（再次点击取消）`,
                })
              }
            }
            return out
          },
          hoverMarker: {
            text: '○',
            title: (ln) => `点击标记/取消嫌疑行 L${item.start_line + ln - 1}`,
          },
          onPress(ln) {
            toggleReviewLine(item.id, item.start_line + ln - 1)
          },
        },
      ],
      decorations(ctx): CodeDecoration[] {
        const picked = new Set(reviewSelectedLines.value[item.id] || [])
        const res = reviewResults.value[item.id]
        const expected = new Set(res?.expected_lines || [])
        const out: CodeDecoration[] = []
        for (let ln = 1; ln <= ctx.doc.lines; ln++) {
          const actual = item.start_line + ln - 1
          if (res && expected.has(actual)) {
            out.push({ type: 'line', line: ln, class: picked.has(actual) ? 'review-line-hit' : 'review-line-miss' })
          } else if (picked.has(actual)) {
            out.push({ type: 'line', line: ln, class: 'review-line-picked' })
          }
        }
        return out
      },
    }),
  ]
}

async function submitReview(reviewId: string) {
  if (!props.lesson) return
  const lines = reviewSelectedLines.value[reviewId] || []
  const category = reviewSelectedCat.value[reviewId] || ''
  if (!lines.length && !category) {
    toast.warning('请先点击代码左侧行号槽标记嫌疑行，或选择缺陷分类')
    return
  }
  reviewSubmitting.value[reviewId] = true
  try {
    const res = await api.reviewCheck({
      lesson_id: props.lesson.id,
      review_id: reviewId,
      lines,
      category,
    })
    reviewResults.value[reviewId] = { ...res, selected_lines: lines, category }
    if (res.passed) toast.success('代码审视精准命中！')
    else toast('已解锁完整缺陷剖析，请对比复盘')
    emit('progressUpdated')
  } catch (e) {
    toast.danger((e as Error).message)
  } finally {
    reviewSubmitting.value[reviewId] = false
  }
}

async function submitQuiz() {
  if (!props.lesson?.quiz?.length) return
  const answers: Record<string, string> = {}
  for (const q of props.lesson.quiz) {
    const v = (quizDrafts.value[q.id] || '').trim()
    if (v) answers[q.id] = v
  }
  if (!Object.keys(answers).length) {
    toast.warning('请至少作答一道题再提交')
    return
  }
  quizSubmitting.value = true
  try {
    const res = await api.quizCheck({ lesson_id: props.lesson.id, answers })
    for (const r of res.results) {
      quizResults.value[r.id] = {
        id: r.id,
        answer: answers[r.id] || '',
        correct: r.correct,
        expected: r.expected,
        explain: r.explain,
      }
    }
    toast.success(`已批改 ${res.answered} 题${res.total ? `（客观题通过 ${res.pass}/${res.total}）` : ''}`)
    emit('progressUpdated')
  } catch (e) {
    toast.danger((e as Error).message)
  } finally {
    quizSubmitting.value = false
  }
}

function optionLetter(opt: string, idx: number): string {
  const m = opt.match(/^([A-H])[.、:\s]/)
  return m ? m[1]! : String.fromCharCode(65 + idx)
}
</script>

<template>
  <div ref="layoutRef" class="reader-layout">
    <div ref="scrollRef" class="reader-scroll" @scroll.passive="onScroll">
      <div v-if="!lesson" class="reader-inner" style="padding-top: 48px;">
        <DouEmpty title="请从左侧选择一节课程" description="支持 ⌘K 全局模糊直达全部课程、实验室模板与参考源码地标。" />
      </div>

      <article v-else class="reader-inner">
        <header class="reader-hero">
          <div class="reader-hero-top">
            <DouBreadcrumb :items="breadcrumbs" />
            <span class="faint" style="font-size: 12px; white-space: nowrap;">约 {{ estMinutes }} 分钟阅读</span>
          </div>

          <h1 class="reader-hero-title">{{ lesson.title }}</h1>

          <p v-if="lesson.summary" class="muted" style="margin: 0; font-size: 13.5px; line-height: 1.65;">
            {{ lesson.summary }}
          </p>

          <div class="reader-hero-actions">
            <div v-if="lesson.tags?.length" style="display: flex; flex-wrap: wrap; gap: 6px;">
              <DouTag v-for="t in lesson.tags" :key="t" size="sm" variant="outline">{{ t }}</DouTag>
            </div>
            <span v-else />

            <div style="display: flex; align-items: center; gap: 6px; flex-wrap: wrap;">
              <!-- 当右侧目录已收起或分屏较窄时，提供轻量弹出目录（不挤占讲义宽度） -->
              <DouPopover
                v-if="anchorItems.length && !showSideToc"
                v-model:open="tocPopoverOpen"
                placement="bottom-end"
                trigger="click"
                :width="268"
              >
                <DouButton variant="outline" size="sm">
                  <template #leading><DouIcon><ListTreeIcon /></DouIcon></template>
                  目录 ({{ anchorItems.length }})
                </DouButton>
                <template #content="{ close }">
                  <div class="reader-toc-popover">
                    <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; padding: 0 4px;">
                      <span class="faint" style="font-size: 11.5px; font-weight: 600;">本课目录</span>
                      <DouButton
                        v-if="canPinToc"
                        size="xs"
                        variant="ghost"
                        @click="setTocCollapsed(false); close()"
                      >
                        <template #leading><DouIcon><PanelRightOpenIcon /></DouIcon></template>
                        固定到右侧
                      </DouButton>
                    </div>
                    <DouAnchor
                      v-model="activeAnchor"
                      :items="anchorItems"
                      :target="scrollTargetFn"
                      :offset="24"
                      :update-hash="false"
                      @click="close()"
                    />
                  </div>
                </template>
              </DouPopover>

              <DouButton
                v-if="hasSourceRefs"
                variant="outline"
                size="sm"
                @click="openSourceRef()"
              >
                <template #leading><DouIcon><FileCodeIcon /></DouIcon></template>
                参考源码
              </DouButton>

              <DouButton
                variant="outline"
                size="sm"
                @click="emit('askAiAboutLesson', '请帮我提炼本课最核心的 3 个工程要点，并给出面试高频追问。')"
              >
                <template #leading><DouIcon><SparklesIcon /></DouIcon></template>
                AI 总结要点
              </DouButton>

              <DouButton
                :variant="status === 'done' ? 'soft' : 'solid'"
                :tone="status === 'done' ? 'success' : 'neutral'"
                size="sm"
                @click="emit('toggleComplete')"
              >
                <template #leading>
                  <DouIcon>
                    <CheckCircleIcon v-if="status === 'done'" />
                    <CheckIcon v-else />
                  </DouIcon>
                </template>
                {{ status === 'done' ? '已学完' : '标记学完' }}
              </DouButton>
            </div>
          </div>
        </header>

        <DouDivider style="margin: 0 0 22px;" />

        <!-- Editorial Markdown: instant render (smooth=false), clickable [[src:...]] chips, KaTeX math, DouImage gallery -->
        <div class="lesson-md">
          <DouMarkdown :content="processedMarkdown" :smooth="false" link-target="_blank">
            <template #link="{ href, title, external, children }">
              <button
                v-if="href && href.startsWith('#src:')"
                type="button"
                class="src-ref-chip"
                :title="`点击在讲义侧边抽屉打开源码：${decodeSafe(href.slice(5))}`"
                @click="openSourceRef(decodeSafe(href.slice(5)))"
              >
                <FileCodeIcon />
                <span><component :is="children" /></span>
              </button>
              <span
                v-else-if="href && href.startsWith('#math:')"
                class="math-inline"
                v-html="renderKatex(decodeSafe(href.slice(6)), false)"
              />
              <a
                v-else
                class="dou-markdown__link"
                :href="href"
                :title="title"
                :target="external ? '_blank' : undefined"
                :rel="external ? 'noopener noreferrer' : undefined"
              >
                <component :is="children" />
              </a>
            </template>

            <template #code-math="{ code }">
              <div class="math-block" v-html="renderKatex(code, true)" />
            </template>

            <template #image="{ src, alt, title }">
              <figure class="lesson-figure-card">
                <DouImage
                  :src="src"
                  :alt="alt || title || '教学图解'"
                  max-width="100%"
                  fit="contain"
                  lazy
                  preview
                  downloadable
                  :preview-list="lessonImages"
                />
                <figcaption v-if="title || alt" class="faint" style="font-size: 12px; text-align: center;">
                  {{ title || alt }}（点击图片可全屏缩放与翻阅本课全部图解）
                </figcaption>
              </figure>
            </template>
          </DouMarkdown>
        </div>

        <!-- Interactive Code Review powered by DouCodeEditor + CodeGutter + DouCheckTag + DouDescriptions -->
        <section v-if="lesson.review?.length" id="review-section" style="margin-top: 36px; padding-top: 24px; border-top: 1px solid var(--dou-color-border);">
          <div class="review-sec-head">
            <h2 style="margin: 0; font-size: 18px; font-weight: 600;">代码审视挑战（抓真 Bug）</h2>
            <DouTag size="sm" tone="primary">{{ lesson.review.length }} 题 · 点击左侧行号槽标记嫌疑行</DouTag>
          </div>

          <div style="display: flex; flex-direction: column; gap: 16px;">
            <DouCard
              v-for="(item, idx) in lesson.review"
              :key="item.id"
              :title="`#${idx + 1} ${item.title}`"
              padding="md"
              class="review-card"
            >
              <template v-if="item.source_ref" #extra>
                <DouButton
                  size="xs"
                  variant="outline"
                  @click="openSourceRef(parseSourceRef(item.source_ref).target)"
                >
                  <template #leading><DouIcon><FileCodeIcon /></DouIcon></template>
                  <span class="mono">{{ parseSourceRef(item.source_ref).display }}</span>
                </DouButton>
              </template>

              <p class="muted" style="margin: 0 0 12px; font-size: 13px; line-height: 1.6;">{{ item.scenario }}</p>

              <DouCodeEditor
                :model-value="item.code.replace(/\n$/, '')"
                :language="ascendc"
                :extensions="reviewExtensionFor(item)"
                readonly
                :scroll-y="false"
                :searchable="false"
                :foldable="false"
                aria-label="代码审视片段"
              />

              <div style="display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-top: 12px;">
                <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 6px;">
                  <span class="muted" style="font-size: 12.5px; white-space: nowrap;">缺陷分类：</span>
                  <DouCheckTag
                    v-for="cat in item.categories"
                    :key="cat"
                    size="sm"
                    tone="primary"
                    :checked="reviewSelectedCat[item.id] === cat"
                    @update:checked="(ok: boolean) => (reviewSelectedCat[item.id] = ok ? cat : '')"
                  >
                    {{ cat }}
                  </DouCheckTag>
                </div>

                <div style="display: flex; align-items: center; gap: 8px; flex-shrink: 0;">
                  <span
                    v-if="reviewSelectedLines[item.id]?.length"
                    class="mono faint"
                    style="font-size: 12px; white-space: nowrap;"
                  >
                    已标：L{{ reviewSelectedLines[item.id]!.join(', L') }}
                  </span>
                  <DouButton size="sm" variant="solid" :loading="reviewSubmitting[item.id]" @click="submitReview(item.id)">
                    提交审视
                  </DouButton>
                </div>
              </div>

              <div v-if="reviewResults[item.id]" style="margin-top: 14px;">
                <DouAlert
                  :tone="reviewResults[item.id]!.passed ? 'success' : 'warning'"
                  :title="reviewResults[item.id]!.passed ? '审视通过：嫌疑行与缺陷分类精准命中' : '已解锁完整缺陷剖析，请对比复盘'"
                  show-icon
                  style="margin-bottom: 10px;"
                />
                <DouDescriptions variant="table" :columns="1" layout="horizontal" :label-width="96">
                  <DouDescriptionsItem label="真实缺陷行">
                    <span class="mono" style="white-space: nowrap;">L{{ (reviewResults[item.id]!.expected_lines || []).join(', L') }}</span>
                  </DouDescriptionsItem>
                  <DouDescriptionsItem label="正确分类">
                    <DouTag size="sm" tone="primary">{{ reviewResults[item.id]!.expected_category }}</DouTag>
                  </DouDescriptionsItem>
                  <DouDescriptionsItem v-if="reviewResults[item.id]!.trigger" label="触发条件">
                    {{ reviewResults[item.id]!.trigger }}
                  </DouDescriptionsItem>
                  <DouDescriptionsItem v-if="reviewResults[item.id]!.impact" label="后果影响">
                    {{ reviewResults[item.id]!.impact }}
                  </DouDescriptionsItem>
                  <DouDescriptionsItem v-if="reviewResults[item.id]!.fix" label="修复方案">
                    {{ reviewResults[item.id]!.fix }}
                  </DouDescriptionsItem>
                </DouDescriptions>
              </div>
            </DouCard>
          </div>
        </section>

        <!-- Interactive Self-Check Quiz powered by DouRadioGroup + DouRadio + DouTextarea -->
        <section v-if="lesson.quiz?.length" id="quiz-section" style="margin-top: 36px; padding-top: 24px; border-top: 1px solid var(--dou-color-border);">
          <div class="review-sec-head">
            <h2 style="margin: 0; font-size: 18px; font-weight: 600;">课后自测</h2>
            <DouButton size="sm" variant="solid" :loading="quizSubmitting" @click="submitQuiz">提交并查看解析</DouButton>
          </div>

          <div style="display: flex; flex-direction: column; gap: 14px;">
            <DouCard v-for="(q, idx) in lesson.quiz" :key="q.id" padding="md">
              <div style="font-weight: 500; font-size: 14px; color: var(--dou-color-text); margin-bottom: 12px; line-height: 1.6;">
                {{ idx + 1 }}. {{ q.prompt }}
              </div>

              <DouRadioGroup
                v-if="q.type === 'choice' && q.options?.length"
                v-model="quizDrafts[q.id]"
                direction="vertical"
              >
                <DouRadio
                  v-for="(opt, oIdx) in q.options"
                  :key="oIdx"
                  :value="optionLetter(opt, oIdx)"
                >
                  {{ opt }}
                </DouRadio>
              </DouRadioGroup>

              <DouTextarea v-else v-model="quizDrafts[q.id]" :rows="3" placeholder="写下你的推导思路或核心结论，提交后解锁参考解析…" />

              <div v-if="quizResults[q.id]" style="margin-top: 12px;">
                <DouAlert
                  :tone="quizResults[q.id]!.correct === true ? 'success' : quizResults[q.id]!.correct === false ? 'danger' : 'primary'"
                  :title="
                    quizResults[q.id]!.correct === true
                      ? '回答正确'
                      : quizResults[q.id]!.correct === false
                        ? `回答有误（参考答案：${quizResults[q.id]!.expected || ''}）`
                        : '参考解答已解锁'
                  "
                  show-icon
                >
                  <div style="font-size: 13px; white-space: pre-wrap;">
                    <div v-if="q.type === 'text' && quizResults[q.id]!.expected" style="margin-bottom: 6px;">
                      <strong>参考答案：</strong>{{ quizResults[q.id]!.expected }}
                    </div>
                    <div v-if="quizResults[q.id]!.explain">{{ quizResults[q.id]!.explain }}</div>
                  </div>
                </DouAlert>
              </div>
            </DouCard>
          </div>
        </section>

        <nav class="reader-nav">
          <DouButton
            v-if="prevLesson"
            variant="outline"
            class="reader-nav-btn"
            :title="`上一课：${prevLesson.title}`"
            @click="emit('selectLesson', prevLesson.id)"
          >
            <template #leading><DouIcon><ArrowLeftIcon /></DouIcon></template>
            上一课：{{ prevLesson.title }}
          </DouButton>
          <span v-else />

          <DouButton
            v-if="nextLesson"
            variant="solid"
            class="reader-nav-btn"
            :title="`下一课：${nextLesson.title}`"
            @click="emit('selectLesson', nextLesson.id)"
          >
            下一课：{{ nextLesson.title }}
            <template #trailing><DouIcon><ArrowRightIcon /></DouIcon></template>
          </DouButton>
        </nav>
      </article>

      <DouBackTop :target="scrollTargetFn" :visibility-height="360" />
    </div>

    <!-- Collapsible Official DouAnchor Table of Contents (auto-hides on narrow split panes) -->
    <aside v-if="showSideToc" class="reader-toc-rail">
      <div class="reader-toc-head">
        <span class="faint" style="font-size: 11.5px; font-weight: 600;">本课目录</span>
        <DouTooltip content="收起右侧目录">
          <DouButton
            variant="ghost"
            size="xs"
            aria-label="收起本课目录"
            @click="setTocCollapsed(true)"
          >
            <DouIcon><PanelRightCloseIcon /></DouIcon>
          </DouButton>
        </DouTooltip>
      </div>
      <DouAnchor
        v-model="activeAnchor"
        :items="anchorItems"
        :target="scrollTargetFn"
        :offset="24"
        :update-hash="false"
      />
    </aside>

    <!-- Integrated Reference Source Drawer inside Lesson Reader -->
    <DouDrawer
      v-model:open="sourceDrawerOpen"
      placement="right"
      title="课程参考源码"
      :size="660"
      resizable
    >
      <SourcePanel
        ref="sourcePanelRef"
        @landmarks-loaded="(l) => emit('landmarksLoaded', l)"
        @ask-about-source="(p) => emit('askAboutSource', p)"
      />
    </DouDrawer>
  </div>
</template>
