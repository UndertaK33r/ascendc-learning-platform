<script setup lang="ts">
import { computed, ref } from 'vue'
import type { GraphEdge, GraphNode, ProgressGroupItem } from 'dou-ui'
import { DouChart, DouChartAxis, DouChartBar, DouChartTooltip } from '@dou-ui/chart'
import type { LabRunResult, NPUTrace, RunResult } from '@/types'
import {
  formatBytes,
  normalizeTrace,
  NPU_LANES,
  type NormalizedEvent,
} from '@/utils/npuTrace'
import { AlertTriangleIcon, CheckCircleIcon, CpuIcon, XCircleIcon } from '@dou-ui/icons'

const props = defineProps<{
  trace: NPUTrace | null | undefined
  runResult?: RunResult | LabRunResult | null
  cycleHistory?: number[]
  emptyText?: string
}>()

const hoveredEv = ref<NormalizedEvent | null>(null)
const openSections = ref<Array<string | number>>(['flow', 'chart'])
const showBuffers = ref(false)

const info = computed(() => normalizeTrace(props.trace, props.runResult))

const passedLamps = computed(() => info.value.lamps.filter((l) => l.state === 'ok').length)
const badLamps = computed(() => info.value.lamps.filter((l) => l.state === 'bad').length)

const laneGroupItems = computed<ProgressGroupItem[]>(() =>
  NPU_LANES.filter((l) => info.value.laneTotals[l.key] > 0).map((l) => ({
    value: info.value.laneTotals[l.key],
    label: `${l.label} (${info.value.laneTotals[l.key].toLocaleString()}c)`,
    color: l.color,
  })),
)

const chartRows = computed(() =>
  NPU_LANES.map((l) => ({
    lane: l.label,
    cycles: info.value.laneTotals[l.key],
  })),
)

const laneRows = computed(() => {
  const span = Math.max(1, info.value.ganttSpan)
  return NPU_LANES.map((lane) => {
    const items = info.value.events
      .filter((ev) => ev.lane === lane.key)
      .map((ev) => {
        const leftPct = Math.min(99.2, (ev.start / span) * 100)
        const rawWidth = (ev.dur / span) * 100
        const widthPct = Math.max(1.2, Math.min(100 - leftPct, rawWidth))
        return { raw: ev, leftPct, widthPct }
      })
    return {
      ...lane,
      total: info.value.laneTotals[lane.key],
      items,
    }
  })
})

const hwNodes = computed<GraphNode[]>(() => {
  const lt = info.value.laneTotals
  const ub = info.value.banks.find((b) => b.key === 'UB')
  const l1 = info.value.banks.find((b) => b.key === 'L1')
  const l0c = info.value.banks.find((b) => b.key === 'L0C')

  return [
    { id: 'gm_in', label: 'GM 输入', status: 'done', extra: 'HBM' },
    { id: 'mte2', label: 'MTE2 搬入', status: lt.MTE2 > 0 ? 'done' : 'pending', extra: lt.MTE2 ? `${lt.MTE2}c` : '空闲' },
    {
      id: 'ub',
      label: 'UB 缓冲',
      status: ub?.over ? 'error' : ub && ub.used > 0 ? 'done' : 'pending',
      extra: ub ? `${formatBytes(ub.used)}/${formatBytes(ub.cap)}` : '0 B',
    },
    {
      id: 'l1',
      label: 'L1 缓冲',
      status: l1?.over ? 'error' : l1 && l1.used > 0 ? 'done' : 'pending',
      extra: l1 ? `${formatBytes(l1.used)}/${formatBytes(l1.cap)}` : '0 B',
    },
    { id: 'vector', label: 'Vector 单元', status: lt.Vector > 0 ? 'done' : 'pending', extra: lt.Vector ? `${lt.Vector}c` : '空闲' },
    { id: 'cube', label: 'Cube 矩阵核', status: lt.Cube > 0 ? 'done' : 'pending', extra: lt.Cube ? `${lt.Cube}c` : '空闲' },
    { id: 'mte3', label: 'MTE3 搬出', status: lt.MTE3 > 0 ? 'done' : 'pending', extra: lt.MTE3 ? `${lt.MTE3}c` : '空闲' },
    {
      id: 'fixpipe',
      label: 'Fixpipe 随路',
      status: lt.Fixpipe > 0 || (l0c && l0c.used > 0) ? 'done' : 'pending',
      extra: lt.Fixpipe ? `${lt.Fixpipe}c` : '空闲',
    },
    {
      id: 'gm_out',
      label: 'GM 输出',
      kind: 'milestone',
      status: badLamps.value > 0 ? 'error' : 'done',
      extra: info.value.totalCycles ? `${info.value.totalCycles}c` : '—',
    },
  ]
})

const hwEdges: GraphEdge[] = [
  { from: 'gm_in', to: 'mte2' },
  { from: 'mte2', to: 'ub' },
  { from: 'mte2', to: 'l1' },
  { from: 'ub', to: 'vector' },
  { from: 'l1', to: 'cube' },
  { from: 'vector', to: 'mte3' },
  { from: 'cube', to: 'fixpipe' },
  { from: 'mte3', to: 'gm_out' },
  { from: 'fixpipe', to: 'gm_out' },
]

const cycleTrend = computed(() => {
  const h = props.cycleHistory || []
  if (h.length < 2) return undefined
  return h[h.length - 1]! <= h[h.length - 2]! ? 'down' : 'up'
})
</script>

<template>
  <div v-if="!info.hasTrace && !info.hasRun" style="padding: 24px 12px;">
    <DouEmpty
      size="sm"
      title="暂无 Ascend 910B 硬件轨迹"
      :description="emptyText || '运行 Ascend C 算子后，此处将实时点亮六盏硬件审计灯、五区 SRAM 水位、六泳道事件甘特图与核内数据通路。'"
    >
      <template #icon><DouIcon><CpuIcon /></DouIcon></template>
    </DouEmpty>
  </div>

  <div v-else class="npu-wrap">
    <!-- 1. Top KPI Row -->
    <div class="npu-kpi-grid">
      <DouCard padding="sm">
        <DouStatistic
          title="总周期 (Cycles)"
          :value="info.totalCycles || '—'"
          :trend="cycleTrend"
          :up-is-good="false"
        />
        <DouSparkline
          v-if="cycleHistory && cycleHistory.length >= 2"
          :data="cycleHistory"
          type="area"
          :height="26"
          style="margin-top: 6px;"
        />
      </DouCard>

      <DouCard padding="sm">
        <DouStatistic
          title="流水并发重叠度"
          :value="info.totalCycles > 0 ? `${info.overlapRatio}×` : '—'"
        />
        <div class="faint mono" style="font-size: 11.5px; margin-top: 4px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
          {{ info.kernelLabel }} · {{ info.events.length }} 事件
        </div>
      </DouCard>

      <DouCard padding="sm">
        <DouStatistic title="硬件审计灯" :value="passedLamps" suffix=" / 6" />
        <div style="margin-top: 4px;">
          <DouTag size="sm" :tone="badLamps > 0 ? 'danger' : info.hasTrace ? 'success' : 'neutral'">
            {{ badLamps > 0 ? `${badLamps} 项违规` : info.hasTrace ? '910B 红线全绿' : '无轨迹数据' }}
          </DouTag>
        </div>
      </DouCard>
    </div>

    <!-- 2. Six Hardware Audit Lamps -->
    <DouCard title="六项硬件审计状态" padding="sm">
      <div class="npu-lamps-grid">
        <div
          v-for="l in info.lamps"
          :key="l.key"
          class="npu-lamp"
          :class="`is-${l.state}`"
        >
          <DouIcon class="npu-lamp-ico">
            <CheckCircleIcon v-if="l.state === 'ok'" />
            <XCircleIcon v-else-if="l.state === 'bad'" />
            <AlertTriangleIcon v-else-if="l.state === 'warn'" />
            <CpuIcon v-else />
          </DouIcon>
          <div style="min-width: 0;">
            <div class="npu-lamp-label">{{ l.label }}</div>
            <div class="npu-lamp-text">{{ l.text }}</div>
          </div>
        </div>
      </div>
    </DouCard>

    <!-- 3. Five Independent SRAM Banks + Collapsible TBuf/TQue Table -->
    <DouCard v-if="info.hasTrace" title="片上 SRAM 五区水位" padding="sm">
      <template v-if="info.buffers.length" #extra>
        <DouButton size="xs" variant="outline" @click="showBuffers = !showBuffers">
          {{ showBuffers ? '收起缓冲明细' : `TBuf/TQue 明细 (${info.buffers.length})` }}
        </DouButton>
      </template>

      <div class="npu-banks-grid">
        <div v-for="b in info.banks" :key="b.key" class="npu-bank-row" :class="{ 'is-over': b.over }">
          <div class="npu-bank-head">
            <span class="mono" style="font-weight: 600; font-size: 12px;">{{ b.label }}</span>
            <span class="mono faint" style="font-size: 11.5px;">
              {{ formatBytes(b.used) }} / {{ formatBytes(b.cap) }}
              <strong v-if="b.over" style="color: var(--dou-color-danger-text);"> (超限)</strong>
              <span v-else> ({{ Math.round(b.pct) }}%)</span>
            </span>
          </div>
          <DouProgress
            :value="b.pct"
            :tone="b.over ? 'danger' : b.pct > 85 ? 'warning' : 'primary'"
            size="sm"
          />
        </div>
      </div>

      <div v-if="showBuffers && info.buffers.length" class="npu-buf-table-wrap">
        <table class="npu-buf-table mono">
          <thead>
            <tr>
              <th>缓冲名</th>
              <th>类型</th>
              <th>空间</th>
              <th>深度</th>
              <th>字节数</th>
              <th>32B 对齐</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(buf, idx) in info.buffers" :key="`${idx}-${buf.name}`">
              <td>{{ buf.name }}</td>
              <td>{{ buf.kind }}</td>
              <td>{{ buf.pos }}</td>
              <td>{{ buf.depth }}</td>
              <td>{{ formatBytes(buf.bytes) }} ({{ buf.bytes }} B)</td>
              <td>
                <DouTag size="sm" :tone="buf.aligned ? 'success' : 'danger'">
                  {{ buf.aligned ? '对齐' : '未对齐' }}
                </DouTag>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </DouCard>

    <!-- 4. Always-Visible 6-Lane Gantt Timeline + Ruler + Hover Strip -->
    <DouCard v-if="info.hasTrace" title="六泳道流水线甘特时间轴" padding="sm">
      <template #extra>
        <span class="mono faint" style="font-size: 11.5px;">
          总周期 {{ info.totalCycles.toLocaleString() }}c · 重叠度 {{ info.overlapRatio }}×
          <template v-if="info.eventsTruncated"> · 前 {{ info.events.length }} 条事件</template>
        </span>
      </template>

      <div class="npu-gantt-box">
        <div class="npu-ruler-row">
          <span class="npu-lane-meta faint">Cycle</span>
          <div class="npu-ruler">
            <span
              v-for="(tick, idx) in info.ticks"
              :key="idx"
              class="mono faint"
              :style="{ left: `${idx * 25}%` }"
            >{{ tick }}</span>
          </div>
        </div>

        <div v-for="lane in laneRows" :key="lane.key" class="lane-row">
          <div class="npu-lane-meta">
            <span class="mono" style="font-size: 11.5px; font-weight: 600;">{{ lane.label }}</span>
            <span class="faint" style="font-size: 10px;">{{ lane.total > 0 ? `${lane.total}c` : lane.desc }}</span>
          </div>
          <div class="lane-track">
            <div
              v-for="(ev, idx) in lane.items"
              :key="idx"
              class="lane-bar"
              :style="{ left: `${ev.leftPct}%`, width: `${ev.widthPct}%`, backgroundColor: lane.color }"
              :title="`${ev.raw.op} [${ev.raw.start}, ${ev.raw.end}] (${ev.raw.dur}c)`"
              @mouseenter="hoveredEv = ev.raw"
              @mouseleave="hoveredEv = null"
            >
              <span v-if="ev.widthPct >= 7" class="lane-bar-label mono">{{ ev.raw.op }}</span>
            </div>
          </div>
        </div>

        <div class="npu-hover-strip mono">
          <template v-if="hoveredEv">
            <strong>{{ hoveredEv.op }}</strong>
            <span>[{{ hoveredEv.lane }}]</span>
            <span>周期 [{{ hoveredEv.start }}, {{ hoveredEv.end }}] ({{ hoveredEv.dur }}c)</span>
            <span v-if="hoveredEv.bytes > 0">数据 {{ formatBytes(hoveredEv.bytes) }}</span>
            <span v-if="hoveredEv.core !== undefined">Core {{ hoveredEv.core }}</span>
            <span v-if="hoveredEv.detail" class="muted">{{ hoveredEv.detail }}</span>
          </template>
          <span v-else class="faint">悬停任意泳道事件条，查看起止周期、搬运字节数与核号明细</span>
        </div>
      </div>

      <div v-if="laneGroupItems.length" style="margin-top: 10px;">
        <DouProgressGroup :items="laneGroupItems" size="sm" legend tooltip />
      </div>
    </DouCard>

    <!-- 5. Hazards & Warnings -->
    <DouAlert
      v-if="info.hazards.length"
      tone="danger"
      :title="`检测到 ${info.hazards.length} 项硬件冒险`"
      show-icon
    >
      <div style="display: flex; flex-direction: column; gap: 4px; font-size: 12.5px;">
        <div v-for="(h, idx) in info.hazards" :key="idx">
          <DouTag v-if="h.tag" size="sm" tone="danger" style="margin-right: 6px;">{{ h.tag }}</DouTag>
          <span>{{ h.msg }}</span>
        </div>
      </div>
    </DouAlert>

    <DouAlert
      v-if="info.warnings.length"
      tone="warning"
      :title="`存在 ${info.warnings.length} 条性能 / 对齐提示`"
      show-icon
    >
      <div style="display: flex; flex-direction: column; gap: 4px; font-size: 12.5px;">
        <div v-for="(w, idx) in info.warnings" :key="idx">
          <DouTag v-if="w.tag" size="sm" tone="warning" style="margin-right: 6px;">{{ w.tag }}</DouTag>
          <span>{{ w.msg }}</span>
        </div>
      </div>
    </DouAlert>

    <DouAlert
      v-if="info.hasTrace && !info.hazards.length && !info.warnings.length && badLamps === 0"
      tone="success"
      title="未检测到硬件冒险、对齐违规或同步告警"
      show-icon
    />

    <!-- 6. Collapsible DouNodeGraph + DouChartBar -->
    <DouCollapse v-if="info.hasTrace" v-model="openSections" bordered>
      <DouCollapseItem value="flow" title="达芬奇核内硬件数据通路（悬停高亮上下游路径）">
        <div style="width: 100%; min-width: 0; overflow: hidden;">
          <DouNodeGraph
            :nodes="hwNodes"
            :edges="hwEdges"
            direction="horizontal"
            highlight="hover"
            pannable
            :height="148"
            size="sm"
          />
        </div>
      </DouCollapseItem>

      <DouCollapseItem value="chart" title="六泳道累计周期对比柱状图">
        <DouChart :data="chartRows" x="lane" :height="190" aria-label="910B 六泳道周期柱状图">
          <DouChartAxis for="y" title="Cycles" />
          <DouChartBar y="cycles" name="累计周期" />
          <DouChartTooltip />
        </DouChart>
      </DouCollapseItem>
    </DouCollapse>
  </div>
</template>

<style scoped>
.npu-wrap {
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 14px;
}
.npu-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 10px;
}
.npu-lamps-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(136px, 1fr));
  gap: 8px;
}
.npu-lamp {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 10px;
  border-radius: var(--dou-radius-control);
  border: 1px solid var(--dou-color-border);
  background-color: var(--dou-color-bg-canvas);
}
.npu-lamp-ico {
  flex-shrink: 0;
  color: var(--dou-color-text-tertiary);
}
.npu-lamp.is-ok {
  border-color: color-mix(in oklab, var(--dou-color-success) 32%, var(--dou-color-border));
  background-color: color-mix(in oklab, var(--dou-color-success-soft) 55%, var(--dou-color-bg-surface));
}
.npu-lamp.is-ok .npu-lamp-ico {
  color: var(--dou-color-success-text);
}
.npu-lamp.is-bad {
  border-color: color-mix(in oklab, var(--dou-color-danger) 38%, var(--dou-color-border));
  background-color: color-mix(in oklab, var(--dou-color-danger-soft) 65%, var(--dou-color-bg-surface));
}
.npu-lamp.is-bad .npu-lamp-ico {
  color: var(--dou-color-danger-text);
}
.npu-lamp.is-warn .npu-lamp-ico {
  color: var(--dou-color-warning-text);
}
.npu-lamp-label {
  font-size: 11.5px;
  color: var(--dou-color-text-secondary);
}
.npu-lamp-text {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--dou-color-text);
  white-space: nowrap;
}
.npu-banks-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px 14px;
}
.npu-bank-row {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.npu-bank-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}
.npu-buf-table-wrap {
  margin-top: 12px;
  overflow-x: auto;
  border-top: 1px solid var(--dou-color-border-subtle);
  padding-top: 10px;
}
.npu-buf-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 11.5px;
}
.npu-buf-table th,
.npu-buf-table td {
  text-align: left;
  padding: 5px 8px;
  border-bottom: 1px solid var(--dou-color-border-subtle);
  white-space: nowrap;
}
.npu-buf-table th {
  color: var(--dou-color-text-secondary);
  font-weight: 600;
}
.npu-gantt-box {
  border: 1px solid var(--dou-color-border);
  border-radius: var(--dou-radius-control);
  padding: 10px 12px;
  background-color: var(--dou-color-bg-canvas);
}
.npu-ruler-row {
  display: grid;
  grid-template-columns: 82px 1fr;
  align-items: center;
  gap: 8px;
  margin-bottom: 6px;
}
.npu-ruler {
  position: relative;
  height: 16px;
  font-size: 10.5px;
}
.npu-ruler span {
  position: absolute;
  top: 0;
  white-space: nowrap;
  transform: translateX(-50%);
}
.npu-ruler span:first-child {
  transform: none;
}
.npu-ruler span:last-child {
  transform: translateX(-100%);
}
.lane-row {
  display: grid;
  grid-template-columns: 82px 1fr;
  align-items: center;
  gap: 8px;
  margin-bottom: 6px;
}
.npu-lane-meta {
  display: flex;
  flex-direction: column;
  line-height: 1.25;
  min-width: 0;
}
.lane-track {
  position: relative;
  height: 22px;
  border-radius: 5px;
  background-color: var(--dou-color-bg-muted);
  overflow: hidden;
}
.lane-bar {
  position: absolute;
  top: 2px;
  bottom: 2px;
  min-width: 4px;
  border-radius: 4px;
  display: flex;
  align-items: center;
  padding: 0 5px;
  overflow: hidden;
  cursor: default;
}
.lane-bar-label {
  font-size: 10px;
  font-weight: 600;
  color: #fff;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.npu-hover-strip {
  margin-top: 8px;
  padding: 6px 10px;
  border-radius: 5px;
  background-color: var(--dou-color-bg-surface);
  border: 1px solid var(--dou-color-border-subtle);
  font-size: 11.5px;
  display: flex;
  flex-wrap: wrap;
  gap: 6px 12px;
  min-height: 28px;
  align-items: center;
}
</style>
