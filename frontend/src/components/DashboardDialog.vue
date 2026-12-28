<script setup lang="ts">
import { computed } from 'vue'
import type { CalendarHeatmapDatum, GraphEdge, GraphNode, ProgressGroupItem } from 'dou-ui'
import { DouChart, DouChartAxis, DouChartBar, DouChartTooltip } from '@dou-ui/chart'
import type { LessonProgress, LessonStub } from '@/types'
import { CATEGORY_ORDER } from '@/data/templates'
import { ArrowRightIcon } from '@dou-ui/icons'

const open = defineModel<boolean>('open', { default: false })
const props = defineProps<{
  lessons: LessonStub[]
  progress: Record<string, LessonProgress>
}>()
const emit = defineEmits<{
  openLesson: [id: string]
}>()

const stats = computed(() => {
  const total = props.lessons.length
  let done = 0
  let reading = 0
  let exercisesDone = 0
  let exercisesTotal = 0
  let totalRuns = 0
  for (const l of props.lessons) {
    const p = props.progress[l.id]
    if (p?.status === 'done') done++
    else if (p?.status === 'reading') reading++
    if (p?.runs) totalRuns += p.runs
    if (l.exercise || l.has_exercise) {
      exercisesTotal++
      if (p?.passed) exercisesDone++
    }
  }
  const todo = Math.max(0, total - done - reading)
  const pct = total ? Math.round((done / total) * 100) : 0
  return { total, done, reading, todo, pct, exercisesDone, exercisesTotal, totalRuns }
})

const statusGroup = computed<ProgressGroupItem[]>(() => [
  { value: stats.value.done, label: `已学完 (${stats.value.done})`, tone: 'success' },
  { value: stats.value.reading, label: `在学 (${stats.value.reading})`, tone: 'primary' },
  { value: stats.value.todo, label: `待学 (${stats.value.todo})`, tone: 'neutral' },
])

/** 聚合 progress.json 中真实日期戳，生成官方 DouCalendarHeatmap 打卡热力图数据 */
const heatmapData = computed<CalendarHeatmapDatum[]>(() => {
  const counts = new Map<string, number>()
  const addTs = (iso?: string) => {
    if (!iso) return
    const day = iso.slice(0, 10)
    if (/^\d{4}-\d{2}-\d{2}$/.test(day)) {
      counts.set(day, (counts.get(day) || 0) + 1)
    }
  }
  for (const p of Object.values(props.progress)) {
    addTs(p.updated)
    if (p.quiz) for (const q of Object.values(p.quiz)) addTs(q.at)
    if (p.review) for (const r of Object.values(p.review)) addTs(r.at)
  }
  return [...counts.entries()].map(([date, value]) => ({ date, value }))
})

const heatmapStart = computed(() => {
  const d = new Date()
  d.setMonth(d.getMonth() - 4, 1)
  return d.toISOString().slice(0, 10)
})

const recent14Spark = computed(() => {
  const map = new Map(heatmapData.value.map((d) => [d.date, d.value]))
  const out: number[] = []
  for (let i = 13; i >= 0; i--) {
    const d = new Date()
    d.setDate(d.getDate() - i)
    out.push(map.get(d.toISOString().slice(0, 10)) || 0)
  }
  return out
})

const categoryRows = computed(() => {
  const map = new Map<string, LessonStub[]>()
  for (const l of props.lessons) {
    const cat = l.category || '未分类'
    if (!map.has(cat)) map.set(cat, [])
    map.get(cat)!.push(l)
  }
  const ordered = [...map.keys()].sort((a, b) => {
    const ia = CATEGORY_ORDER.indexOf(a)
    const ib = CATEGORY_ORDER.indexOf(b)
    if (ia !== -1 && ib !== -1) return ia - ib
    if (ia !== -1) return -1
    if (ib !== -1) return 1
    return a.localeCompare(b, 'zh-CN')
  })
  return ordered.map((cat, idx) => {
    const items = map.get(cat)!.slice().sort((a, b) => a.order - b.order)
    const done = items.filter((l) => props.progress[l.id]?.status === 'done').length
    const reading = items.filter((l) => props.progress[l.id]?.status === 'reading').length
    const next = items.find((l) => props.progress[l.id]?.status !== 'done') || items[0]
    const shortName = cat.replace(/（.*?）/g, '').trim()
    return {
      id: `stage-${idx}`,
      cat,
      shortName,
      total: items.length,
      done,
      reading,
      pct: items.length ? Math.round((done / items.length) * 100) : 0,
      next,
    }
  })
})

const careerNodes = computed<GraphNode[]>(() =>
  categoryRows.value.map((r, idx) => ({
    id: r.id,
    label: r.shortName,
    extra: `${r.done}/${r.total}`,
    kind: idx === categoryRows.value.length - 1 ? 'milestone' : 'task',
    status: r.done === r.total && r.total > 0 ? 'done' : r.done > 0 || r.reading > 0 ? 'running' : 'pending',
  })),
)

const careerEdges = computed<GraphEdge[]>(() =>
  categoryRows.value.slice(0, -1).map((r, idx) => ({
    from: r.id,
    to: categoryRows.value[idx + 1]!.id,
  })),
)

const chartRows = computed(() =>
  categoryRows.value.map((r) => ({ stage: r.shortName, 完成率: r.pct })),
)

const chartHeight = computed(() => Math.max(260, chartRows.value.length * 30 + 44))

function pickLesson(id?: string) {
  if (!id) return
  open.value = false
  emit('openLesson', id)
}

function onSelectNode(node: GraphNode) {
  const row = categoryRows.value.find((r) => r.id === node.id)
  if (row?.next) pickLesson(row.next.id)
}
</script>

<template>
  <DouDialog v-model:open="open" title="学习成长概览" :width="940" centered>
    <div style="display: grid; grid-template-columns: minmax(0, 1fr); align-content: start; gap: 16px; max-height: 78vh; overflow-y: auto; padding-right: 4px;">
      <!-- KPI Row -->
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px;">
        <DouCard padding="sm">
          <DouStatistic title="总完成进度" :value="stats.pct" suffix="%" />
          <div class="faint" style="font-size: 12px; margin-top: 4px;">{{ stats.done }} / {{ stats.total }} 节课</div>
        </DouCard>
        <DouCard padding="sm">
          <DouStatistic title="实训判题通过" :value="stats.exercisesDone" :suffix="` / ${stats.exercisesTotal}`" />
          <div class="faint" style="font-size: 12px; margin-top: 4px;">多语言沙箱判题</div>
        </DouCard>
        <DouCard padding="sm">
          <DouStatistic title="累计沙箱运行" :value="stats.totalRuns" suffix="次" />
          <div class="faint" style="font-size: 12px; margin-top: 4px;">动手即沉淀</div>
        </DouCard>
        <DouCard padding="sm">
          <DouStatistic title="近 14 日活跃" :value="recent14Spark.reduce((a, b) => a + b, 0)" suffix="次" />
          <DouSparkline :data="recent14Spark" type="bar" :height="26" style="margin-top: 4px;" />
        </DouCard>
      </div>

      <!-- Overall ProgressGroup -->
      <DouCard title="课程状态分布" padding="sm">
        <DouProgressGroup :items="statusGroup" size="md" legend tooltip />
      </DouCard>

      <!-- Learning Roadmap DAG via DouNodeGraph -->
      <DouCard title="学习路线图（点击任一模块节点直达下一节未学课程）" padding="sm">
        <div style="width: 100%; min-width: 0; overflow: hidden;">
          <DouNodeGraph
            :nodes="careerNodes"
            :edges="careerEdges"
            direction="horizontal"
            highlight="hover"
            selectable
            pannable
            :height="120"
            size="sm"
            @node-click="onSelectNode"
          />
        </div>
      </DouCard>

      <!-- Full-width Heatmap -->
      <DouCard title="学习打卡热力图" padding="sm">
        <div style="overflow-x: auto; padding-bottom: 2px;">
          <DouCalendarHeatmap :data="heatmapData" :start="heatmapStart" tone="success" legend />
        </div>
      </DouCard>

      <!-- Full-width Horizontal Bar Chart -->
      <DouCard title="各模块完成率 (%)" padding="sm">
        <DouChart :data="chartRows" x="stage" :height="chartHeight" horizontal>
          <DouChartAxis for="y" :min="0" :max="100" />
          <DouChartBar y="完成率" name="完成率 (%)" />
          <DouChartTooltip />
        </DouChart>
      </DouCard>

      <!-- Quick Resume Rows -->
      <DouCard title="分模块快速继续" padding="sm">
        <div style="display: flex; flex-direction: column; gap: 8px;">
          <div
            v-for="row in categoryRows"
            :key="row.cat"
            style="display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 7px 10px; border-radius: var(--dou-radius-control); background: var(--dou-color-bg-canvas);"
          >
            <span style="font-size: 13px; font-weight: 500; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">{{ row.cat }}</span>
            <div style="display: flex; align-items: center; gap: 10px; flex-shrink: 0;">
              <span class="mono faint" style="font-size: 12px; white-space: nowrap;">{{ row.done }}/{{ row.total }} ({{ row.pct }}%)</span>
              <DouButton v-if="row.next" size="xs" variant="outline" @click="pickLesson(row.next.id)">
                {{ row.done === row.total ? '复习' : '继续学习' }}
                <template #trailing><DouIcon><ArrowRightIcon /></DouIcon></template>
              </DouButton>
            </div>
          </div>
        </div>
      </DouCard>
    </div>
  </DouDialog>
</template>
