import type { LabRunResult, NPUTrace, RunResult } from '@/types'

export const NPU_BANKS = [
  { key: 'L1', label: 'L1', cap: 512 * 1024, color: 'var(--dou-color-chart-6)' },
  { key: 'L0A', label: 'L0A', cap: 64 * 1024, color: 'var(--dou-color-chart-4)' },
  { key: 'L0B', label: 'L0B', cap: 64 * 1024, color: 'var(--dou-color-chart-3)' },
  { key: 'L0C', label: 'L0C', cap: 256 * 1024, color: 'var(--dou-color-chart-5)' },
  { key: 'UB', label: 'UB', cap: 192 * 1024, color: 'var(--dou-color-chart-2)' },
] as const

export const NPU_LANES = [
  { key: 'MTE2', label: 'MTE2', desc: 'GM → L1 / UB', color: 'var(--dou-color-chart-2)' },
  { key: 'MTE1', label: 'MTE1', desc: 'L1 → L0A / L0B', color: 'var(--dou-color-chart-6)' },
  { key: 'Cube', label: 'Cube', desc: '矩阵乘累加', color: 'var(--dou-color-chart-4)' },
  { key: 'Fixpipe', label: 'Fixpipe', desc: 'L0C 量化搬出', color: 'var(--dou-color-chart-3)' },
  { key: 'Vector', label: 'Vector', desc: 'UB 向量计算', color: 'var(--dou-color-chart-5)' },
  { key: 'MTE3', label: 'MTE3', desc: 'UB → GM', color: 'var(--dou-color-chart-7)' },
] as const

export type LaneKey = (typeof NPU_LANES)[number]['key']
export type LampState = 'ok' | 'bad' | 'warn' | 'idle'

export interface NormalizedBank {
  key: string
  label: string
  used: number
  cap: number
  pct: number
  over: boolean
  color: string
}

export interface NormalizedBuffer {
  name: string
  kind: string
  pos: string
  bytes: number
  depth: number
  aligned: boolean
}

export interface NormalizedEvent {
  lane: LaneKey
  op: string
  start: number
  end: number
  dur: number
  bytes: number
  detail: string
  core?: string | number
}

export interface NormalizedDiag {
  tag: string
  msg: string
}

export interface NormalizedLamp {
  key: string
  label: string
  state: LampState
  text: string
}

export interface NormalizedTrace {
  hasTrace: boolean
  hasRun: boolean
  kernelLabel: string
  raw: Record<string, unknown>
  lamps: NormalizedLamp[]
  banks: NormalizedBank[]
  buffers: NormalizedBuffer[]
  events: NormalizedEvent[]
  totalCycles: number
  ganttSpan: number
  eventsTruncated: boolean
  laneTotals: Record<LaneKey, number>
  sumPipeCycles: number
  overlapRatio: string
  warnings: NormalizedDiag[]
  hazards: NormalizedDiag[]
  ticks: number[]
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(bytes % (1024 * 1024) === 0 ? 0 : 1)} MiB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(bytes % 1024 === 0 ? 0 : 1)} KiB`
  return `${Math.round(bytes)} B`
}

function canonicalLane(raw: unknown): LaneKey | null {
  const s = String(raw || '').toUpperCase()
  if (!s) return null
  if (s.includes('MTE2')) return 'MTE2'
  if (s.includes('MTE1')) return 'MTE1'
  if (s.includes('CUBE') || s === 'M' || s.includes('MMAD')) return 'Cube'
  if (s.includes('FIX')) return 'Fixpipe'
  if (s.includes('VEC') || s === 'V') return 'Vector'
  if (s.includes('MTE3')) return 'MTE3'
  return null
}

function readBoolField(obj: Record<string, unknown> | undefined, keys: string[]): boolean | undefined {
  if (!obj || typeof obj !== 'object') return undefined
  for (const k of keys) {
    if (typeof obj[k] === 'boolean') return obj[k] as boolean
  }
  return undefined
}

function fmtDiag(item: unknown): NormalizedDiag {
  if (typeof item === 'string') return { tag: '', msg: item }
  if (item && typeof item === 'object') {
    const rec = item as Record<string, unknown>
    const tag = String(rec.type || rec.kind || rec.code || rec.pipe || '')
    const msg = String(rec.message || rec.msg || rec.detail || rec.desc || JSON.stringify(rec))
    return { tag, msg }
  }
  return { tag: '', msg: String(item) }
}

function parsePassFailLines(stdout?: string): Array<{ pass: boolean }> {
  if (!stdout) return []
  const out: Array<{ pass: boolean }> = []
  for (const line of stdout.split('\n')) {
    const s = line.trim()
    if (s.startsWith('[PASS]')) out.push({ pass: true })
    else if (s.startsWith('[FAIL]')) out.push({ pass: false })
  }
  return out
}

export function normalizeTrace(
  rawTrace: NPUTrace | string | null | undefined,
  runRes?: RunResult | LabRunResult | null,
): NormalizedTrace {
  let trace: unknown = rawTrace
  if (typeof trace === 'string') {
    try {
      trace = JSON.parse(trace)
    } catch {
      trace = null
    }
  }
  const hasTrace = !!(trace && typeof trace === 'object' && !Array.isArray(trace))
  const hasRun = !!runRes
  const t = (hasTrace ? trace : {}) as Record<string, unknown>

  // 1. 片上 SRAM 五大独立 Bank 水位（L1 512K / L0A 64K / L0B 64K / L0C 256K / UB 192K）
  const memRaw = t.memory || t.sram || t.mem
  const memObj = memRaw && typeof memRaw === 'object' && !Array.isArray(memRaw)
    ? (memRaw as Record<string, unknown>)
    : {}
  const banksMap = (memObj.banks || memObj.peaks || memObj.usage || memObj) as Record<string, unknown>

  const banks: NormalizedBank[] = NPU_BANKS.map((def) => {
    let used = 0
    let cap: number = def.cap
    if (Array.isArray(memRaw)) {
      const hit = (memRaw as Array<Record<string, unknown>>).find(
        (x) => String(x.name || x.bank || x.pos || '').toUpperCase() === def.key,
      )
      if (hit) {
        used = Number(hit.peak_bytes ?? hit.used_bytes ?? hit.used ?? hit.peak ?? hit.bytes ?? 0) || 0
        cap = Number(hit.capacity_bytes ?? hit.cap_bytes ?? hit.capacity ?? hit.cap ?? def.cap) || def.cap
      }
    } else {
      const kLow = def.key.toLowerCase()
      const entry =
        banksMap[def.key] ??
        banksMap[kLow] ??
        banksMap[`${kLow}_bytes`] ??
        t[`${kLow}_bytes`] ??
        t[`${kLow}_peak_bytes`] ??
        t[`${kLow}_peak`]
      if (typeof entry === 'number') {
        used = entry
      } else if (entry && typeof entry === 'object') {
        const rec = entry as Record<string, unknown>
        used = Number(rec.peak_bytes ?? rec.used_bytes ?? rec.peak ?? rec.used ?? rec.bytes ?? 0) || 0
        cap = Number(rec.capacity_bytes ?? rec.cap_bytes ?? rec.capacity ?? rec.cap ?? def.cap) || def.cap
      }
    }
    return {
      key: def.key,
      label: def.label,
      color: def.color,
      used,
      cap,
      pct: cap > 0 ? Math.min(100, (used / cap) * 100) : 0,
      over: used > cap,
    }
  })

  // 2. TBuf / TQue 逐缓冲明细
  const rawBufs = t.buffers || t.allocations || t.tbufs || memObj.buffers || memObj.allocations || memObj.items || []
  const buffers: NormalizedBuffer[] = Array.isArray(rawBufs)
    ? (rawBufs as Array<Record<string, unknown>>).map((b, idx) => {
        const bytes = Number(b.bytes ?? b.size ?? b.total_bytes ?? 0) || 0
        const pos = String(b.pool || b.pos || b.position || b.bank || b.space || b.level || 'UB').toUpperCase()
        const depth = Number(b.count ?? b.depth ?? b.buf_num ?? 1) || 1
        const aligned = typeof b.aligned === 'boolean' ? b.aligned : bytes % 32 === 0
        return {
          name: String(b.name || b.id || `buf_${idx}`),
          kind: String(b.kind || b.type || (depth > 1 ? 'TQue' : 'TBuf')),
          pos,
          bytes,
          depth,
          aligned,
        }
      })
    : []

  // 3. 事件与流水线周期
  const rawEvents = Array.isArray(t.events) ? t.events : Array.isArray(t.timeline) ? t.timeline : []
  const events: NormalizedEvent[] = []
  let maxEnd = 0
  for (const item of rawEvents as Array<Record<string, unknown>>) {
    const lane = canonicalLane(item.pipe || item.pipeline || item.lane || item.unit || item.stage)
    if (!lane) continue
    const start = Math.max(0, Number(item.start ?? item.start_cycle ?? item.begin ?? item.t0 ?? 0) || 0)
    const durRaw = Number(item.dur ?? item.cycles ?? item.duration)
    const endRaw = Number(item.end ?? item.end_cycle ?? item.finish ?? item.t1)
    const end =
      Number.isFinite(endRaw) && endRaw > start
        ? endRaw
        : start + (Number.isFinite(durRaw) && durRaw > 0 ? durRaw : 1)
    if (end > maxEnd) maxEnd = end
    events.push({
      lane,
      op: String(item.op || item.name || item.kind || item.label || lane),
      start,
      end,
      dur: Math.max(1, end - start),
      bytes: Number(item.bytes ?? item.size ?? 0) || 0,
      detail: String(item.detail || item.desc || item.info || item.note || ''),
      core: item.core !== undefined ? (item.core as string | number) : (item.block as string | number | undefined),
    })
  }

  const cycObj = t.cycles && typeof t.cycles === 'object' ? (t.cycles as Record<string, unknown>) : null
  const reportedTotal = cycObj
    ? Number(cycObj.total ?? cycObj.wall ?? 0) || 0
    : Number(t.total_cycles ?? (typeof t.cycles === 'number' ? t.cycles : 0) ?? t.wall_cycles ?? 0) || 0
  const totalCycles = Math.max(maxEnd, reportedTotal)
  const eventsTruncated = events.length >= 160 && maxEnd > 0 && maxEnd < totalCycles
  const ganttSpan = eventsTruncated ? maxEnd : Math.max(maxEnd, totalCycles, 1)

  const laneTotals: Record<LaneKey, number> = {
    MTE2: 0,
    MTE1: 0,
    Cube: 0,
    Fixpipe: 0,
    Vector: 0,
    MTE3: 0,
  }
  if (cycObj) {
    laneTotals.MTE2 = Number(cycObj.mte2 ?? cycObj.MTE2 ?? 0) || 0
    laneTotals.MTE1 = Number(cycObj.mte1 ?? cycObj.MTE1 ?? 0) || 0
    laneTotals.Cube = Number(cycObj.cube ?? cycObj.Cube ?? 0) || 0
    laneTotals.Fixpipe = Number(cycObj.fixpipe ?? cycObj.Fixpipe ?? 0) || 0
    laneTotals.Vector = Number(cycObj.vector ?? cycObj.Vector ?? 0) || 0
    laneTotals.MTE3 = Number(cycObj.mte3 ?? cycObj.MTE3 ?? 0) || 0
  }
  if (!Object.values(laneTotals).some((v) => v > 0)) {
    for (const ev of events) {
      laneTotals[ev.lane] = (laneTotals[ev.lane] || 0) + ev.dur
    }
  }

  const sumPipeCycles = Object.values(laneTotals).reduce((a, b) => a + b, 0)
  const overlapRatio = totalCycles > 0 ? (sumPipeCycles / totalCycles).toFixed(2) : '0.00'
  const rulerMax = events.length ? ganttSpan : totalCycles
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((r) => Math.round(rulerMax * r))

  // 4. 冒险与告警
  const warnings = (Array.isArray(t.warnings) ? t.warnings : []).map(fmtDiag)
  const hazards = (Array.isArray(t.hazards) ? t.hazards : []).map(fmtDiag)

  // 5. 六盏硬件审计灯
  const checksObj = (
    (t.checks && typeof t.checks === 'object' && !Array.isArray(t.checks) ? t.checks : undefined) ||
    (t.audit && typeof t.audit === 'object' && !Array.isArray(t.audit) ? t.audit : undefined) ||
    (t.hardware_checks && typeof t.hardware_checks === 'object' ? t.hardware_checks : undefined) ||
    t
  ) as Record<string, unknown>

  const testArr = runRes && 'tests' in runRes && Array.isArray(runRes.tests) && runRes.tests.length
    ? runRes.tests
    : runRes
      ? parsePassFailLines(runRes.stdout)
      : []

  let compileState: LampState = hasTrace ? 'ok' : 'idle'
  let compileText = hasTrace ? '编译通过' : '待运行'
  if (hasRun && runRes) {
    const cOk =
      'compile_ok' in runRes && typeof runRes.compile_ok === 'boolean'
        ? runRes.compile_ok
        : readBoolField(checksObj, ['compile_ok']) ?? (!runRes.error || hasTrace)
    compileState = cOk ? 'ok' : 'bad'
    compileText = cOk ? '编译通过' : '编译失败'
  }

  let numericState: LampState = 'idle'
  let numericText = hasTrace ? '待对拍' : '待运行'
  if (hasRun && runRes) {
    if (compileState === 'bad') {
      numericState = 'idle'
      numericText = '未执行'
    } else if (testArr.length) {
      const passCnt = testArr.filter((x) => x.pass).length
      const allPass = passCnt === testArr.length && runRes.ok
      numericState = allPass ? 'ok' : 'bad'
      numericText = `${passCnt}/${testArr.length} 通过`
    } else {
      const nOk = readBoolField(checksObj, ['numeric_ok', 'numerical_ok', 'verify_ok']) ?? !!runRes.ok
      numericState = nOk ? 'ok' : 'bad'
      numericText = nOk ? '校验通过' : `退出码 ${runRes.exit_code ?? '?'}`
    }
  }

  const pickCheck = (keys: string[], fallbackOk?: boolean): { state: LampState; text: string } => {
    if (!hasTrace) return { state: 'idle', text: hasRun ? '无轨迹' : '待运行' }
    const v = readBoolField(checksObj, keys) ?? readBoolField(t, keys)
    const val = v !== undefined ? v : fallbackOk
    if (val === undefined) return { state: 'ok', text: '未触发异常' }
    return val ? { state: 'ok', text: '通过' } : { state: 'bad', text: '检测到违规' }
  }

  const memCheck = pickCheck(['memory_ok', 'sram_ok', 'capacity_ok'], !banks.some((b) => b.over))
  const alignCheck = pickCheck(['align_ok', 'alignment_ok', 'align32_ok'], buffers.length ? buffers.every((b) => b.aligned) : true)
  const syncCheck = pickCheck(['sync_ok', 'pipeline_sync_ok', 'barrier_ok'], hazards.length === 0)
  const crossCheck = pickCheck(['crosscore_ok', 'cross_core_ok', 'aic_aiv_ok'], true)

  const lamps: NormalizedLamp[] = [
    { key: 'compile', label: '编译状态', state: compileState, text: compileText },
    { key: 'numeric', label: '数值对拍', state: numericState, text: numericText },
    { key: 'memory', label: '内存容量', state: memCheck.state, text: memCheck.text },
    { key: 'align', label: '32B 对齐', state: alignCheck.state, text: alignCheck.text },
    { key: 'sync', label: '流水同步', state: syncCheck.state, text: syncCheck.text },
    { key: 'crosscore', label: '跨核握手', state: crossCheck.state, text: crossCheck.text },
  ]

  const kernelLabel = String(t.arch || t.kernel || t.name || 'Ascend 910B')
  return {
    hasTrace,
    hasRun,
    kernelLabel,
    raw: t,
    lamps,
    banks,
    buffers,
    events,
    totalCycles,
    ganttSpan,
    eventsTruncated,
    laneTotals,
    sumPipeCycles,
    overlapRatio,
    warnings,
    hazards,
    ticks,
  }
}
