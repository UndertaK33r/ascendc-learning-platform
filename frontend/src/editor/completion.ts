import {
  defineCodeExtension,
  type CodeCompletion,
  type CodeCompletionKind,
  type CodeCompletionResult,
  type CodeExtension,
  type CodeHoverResult,
  type CodeSignatureResult,
} from '@dou-ui/code'
import { lintAscendC } from './ascendcLinter'

interface SigSpec {
  params: string[]
  tip: string
}

const SIGNATURES: Record<string, SigSpec> = {
  DataCopy: {
    params: ['dst', 'src', 'count'],
    tip: '910B 易错：第 1 参是目标 dst，第 2 参是源 src；搬运字节数须 32B 对齐（8×fp32 / 16×fp16 / 32×int8）',
  },
  DataCopyPad: {
    params: ['dst', 'src', 'copyParams', 'padParams'],
    tip: '非 32B 对齐尾块专用（GM↔UB）；copyParams.blockLen 单位为字节，避免越界污染相邻行',
  },
  InitBuffer: {
    params: ['que/tbuf', 'bufferNum', 'lenBytes'],
    tip: 'bufferNum=2 开启 Double Buffer 掩盖搬运延迟；lenBytes 为单槽字节数（须 32B 对齐，总 UB ≤ 192KB）',
  },
  SetGlobalBuffer: {
    params: ['gmPtr', 'bufferSize'],
    tip: 'bufferSize 是元素个数（非字节数）；多核切分时记得给指针加上 blockOffset_',
  },
  AllocTensor: {
    params: ['(无参)'],
    tip: '从 TQue 申请 LocalTensor；每次 AllocTensor 须与消费端 FreeTensor 严格成对，否则队列死锁',
  },
  EnQue: {
    params: ['tensor'],
    tip: '将就绪的 LocalTensor 推入 TQue，自动插入上游→下游流水线同步信号',
  },
  DeQue: {
    params: ['(无参)'],
    tip: '从 TQue 取出就绪 LocalTensor；计算或写回完毕后务必调用 FreeTensor 归还槽位',
  },
  FreeTensor: {
    params: ['tensor'],
    tip: '将 LocalTensor 归还 TQue；漏调会导致 Double Buffer 槽位泄漏并触发硬件审计报错',
  },
  Add: { params: ['dst', 'src0', 'src1', 'count'], tip: 'Vector 逐元素加：dst = src0 + src1；第 1 参永远是目标 dst' },
  Sub: { params: ['dst', 'src0', 'src1', 'count'], tip: 'Vector 逐元素减：dst = src0 - src1；第 1 参永远是目标 dst' },
  Mul: { params: ['dst', 'src0', 'src1', 'count'], tip: 'Vector 逐元素乘：dst = src0 * src1；常用于 per-channel / per-token 反量化' },
  Muls: { params: ['dst', 'src', 'scalar', 'count'], tip: 'Vector 标量乘：dst = src * scalar（scalar 须与 tensor 元素类型匹配）' },
  Adds: { params: ['dst', 'src', 'scalar', 'count'], tip: 'Vector 标量加：dst = src + scalar' },
  Cast: {
    params: ['dst', 'src', 'roundMode', 'count'],
    tip: '类型转换（INT32→FP32→FP16/BF16）；最终输出采用 RoundMode::CAST_RINT（就近偶数舍入）',
  },
  Duplicate: { params: ['dst', 'scalar', 'count'], tip: '将 LocalTensor 前 count 个元素填充为标量值（如清零或 -inf）' },
  Brcb: {
    params: ['dst', 'src', 'repeatTimes', 'repeatParams'],
    tip: '每 32B 内的 8 个元素各广播成一个 32B 块，常用于 per-token xScale 行级广播',
  },
  ReduceMax: { params: ['dst', 'src', 'workLocal', 'count', 'calIndex'], tip: '归约求最大值；需额外传入 workLocal 临时 UB 缓冲' },
  ReduceSum: { params: ['dst', 'src', 'workLocal', 'count'], tip: '归约求和；Softmax 分母累加建议在 FP32 中完成防下溢' },
  Mmad: {
    params: ['dstL0C', 'srcL0A', 'srcL0B', 'mmadParams'],
    tip: 'Cube 矩阵乘（INT8×INT8→INT32）；首 K 块置 cmatrixInitVal=true 清零，后续 K 块累加',
  },
  Fixpipe: {
    params: ['dstGM/L1', 'srcL0C', 'fixpipeParams'],
    tip: 'AIC 核 L0C 随路搬出；可融合反量化与类型转换，写回前需确保 M 流水完成',
  },
  SetFlag: {
    params: ['event', 'eventID'],
    tip: '显式硬同步：必须与同 event + eventID 的 WaitFlag 严格成对，切忌条件分支漏配对导致死锁',
  },
  WaitFlag: { params: ['event', 'eventID'], tip: '等待前驱流水完成；经典向量路径 MTE2_V → V_MTE3 → MTE3_MTE2' },
  PipeBarrier: { params: ['(模板参 PIPE_V / PIPE_ALL)'], tip: '同流水线内写后读（RAW）数据依赖屏障' },
  CrossCoreSetFlag: { params: ['mode', 'flagId'], tip: '910B 分离架构 AIC→AIV 跨核通知（1:2 核配比，须成对配平）' },
  CrossCoreWaitFlag: {
    params: ['flagId'],
    tip: '等待对端核跨核信号；MoE 空专家（M_e=0）跳过计算时切勿打破核间同步配对',
  },
  InitSocState: { params: ['(无参)'], tip: '静态 Tensor 核函数入口初始化全局状态寄存器；退出前须配套 PipeBarrier<PIPE_ALL>()' },
  DumpTensor: { params: ['tensor', 'desc', 'dumpSize', 'shapeInfo?'], tip: 'NPU 域打印 LocalTensor 或 GlobalTensor 内容；desc 为 uint32_t 调用点编号' },
  SetL2CacheHint: { params: ['mode'], tip: '设置 GlobalTensor 的 L2 Cache 策略，流式单次读取可尝试 CacheMode::CACHE_MODE_DISABLE' },
  LoadData: { params: ['dstLocal', 'srcLocal', 'loadDataParams'], tip: '将 L1 Buffer 中的分形数据搬入 L0A / L0B（Cube 乘前级准备）' },
  attention: { params: ['q', 'k', 'v', 'causal=False'], tip: 'q:[B,T,D], k/v:[B,S,D]；缩放因子 1/sqrt(D)，causal=True 注意 decode 偏移' },
  causal_mask: { params: ['T', 'S'], tip: '返回 [T,S] bool 矩阵，True 表示遮住：col > row + (S - T)' },
  softmax: { params: ['x', 'axis=-1'], tip: '先减最大值再 exp，保证数值稳定不溢出' },
}

const CPP_MEMBERS: Record<string, CodeCompletion[]> = {
  TQue: [
    { label: 'AllocTensor', kind: 'method', detail: '<T>()', snippet: 'AllocTensor<${1:float}>()', boost: 9 },
    { label: 'DeQue', kind: 'method', detail: '<T>()', snippet: 'DeQue<${1:float}>()', boost: 8 },
    { label: 'EnQue', kind: 'method', detail: '(tensor)', snippet: 'EnQue(${1:tensor})', boost: 7 },
    { label: 'FreeTensor', kind: 'method', detail: '(tensor)', snippet: 'FreeTensor(${1:tensor})', boost: 6 },
  ],
  TPipe: [
    { label: 'InitBuffer', kind: 'method', detail: '(que, num, bytes)', snippet: 'InitBuffer(${1:que}, ${2:2}, ${3:bytes})', boost: 9 },
    { label: 'Destroy', kind: 'method', insert: 'Destroy()', boost: 4 },
  ],
  TBuf: [
    { label: 'Get', kind: 'method', detail: '<T>()', snippet: 'Get<${1:float}>()', boost: 9 },
    { label: 'GetSize', kind: 'method', insert: 'GetSize()', boost: 5 },
  ],
  GlobalTensor: [
    { label: 'SetGlobalBuffer', kind: 'method', detail: '(ptr, len)', snippet: 'SetGlobalBuffer(${1:ptr}, ${2:len})', boost: 9 },
    { label: 'GetValue', kind: 'method', detail: '(idx)', snippet: 'GetValue(${1:idx})', boost: 6 },
    { label: 'SetValue', kind: 'method', detail: '(idx, val)', snippet: 'SetValue(${1:idx}, ${2:val})', boost: 5 },
    { label: 'GetSize', kind: 'method', insert: 'GetSize()', boost: 4 },
  ],
  LocalTensor: [
    { label: 'GetValue', kind: 'method', detail: '(idx)', snippet: 'GetValue(${1:idx})', boost: 7 },
    { label: 'SetValue', kind: 'method', detail: '(idx, val)', snippet: 'SetValue(${1:idx}, ${2:val})', boost: 6 },
    { label: 'GetSize', kind: 'method', insert: 'GetSize()', boost: 5 },
    { label: 'ReinterpretCast', kind: 'method', detail: '<T>()', snippet: 'ReinterpretCast<${1:float}>()', boost: 5 },
  ],
  vector: [
    { label: 'data', kind: 'method', insert: 'data()', boost: 8 },
    { label: 'size', kind: 'method', insert: 'size()', boost: 7 },
    { label: 'push_back', kind: 'method', snippet: 'push_back(${1:val})', boost: 6 },
    { label: 'resize', kind: 'method', snippet: 'resize(${1:n})', boost: 5 },
    { label: 'empty', kind: 'method', insert: 'empty()', boost: 4 },
  ],
}

const CPP_SCOPES: Record<string, CodeCompletion[]> = {
  QuePosition: ['VECIN', 'VECOUT', 'VECCALC', 'A1', 'B1', 'A2', 'B2', 'CO1', 'CO2', 'GM'].map((n) => ({
    label: n,
    kind: 'constant',
    detail: 'QuePosition',
  })),
  TPosition: ['VECIN', 'VECOUT', 'VECCALC', 'A1', 'B1', 'A2', 'B2', 'CO1', 'CO2', 'GM'].map((n) => ({
    label: n,
    kind: 'constant',
    detail: 'TPosition',
  })),
  HardEvent: ['MTE2_V', 'V_MTE3', 'MTE2_S', 'S_MTE2', 'V_S', 'S_V', 'MTE3_MTE2', 'MTE2_MTE1', 'MTE1_M', 'M_FIX', 'FIX_S'].map((n) => ({
    label: n,
    kind: 'constant',
    detail: 'HardEvent',
  })),
  RoundMode: ['CAST_NONE', 'CAST_RINT', 'CAST_FLOOR', 'CAST_CEIL', 'CAST_ROUND', 'CAST_TRUNC', 'CAST_ODD'].map((n) => ({
    label: n,
    kind: 'constant',
    detail: 'RoundMode',
  })),
  Hardware: ['UB', 'L1', 'L0A', 'L0B', 'L0C', 'BIAS'].map((n) => ({
    label: n,
    kind: 'constant',
    detail: 'Hardware',
  })),
  CacheMode: ['CACHE_MODE_NORMAL', 'CACHE_MODE_DISABLE'].map((n) => ({
    label: n,
    kind: 'constant',
    detail: 'CacheMode',
  })),
  matmul: [
    { label: 'MatmulType', kind: 'type', snippet: 'MatmulType<AscendC::TPosition::GM, CubeFormat::ND, ${1:half}>' },
    { label: 'MatmulImpl', kind: 'type', snippet: 'MatmulImpl<${1:AType}, ${2:BType}, ${3:CType}>' },
  ],
  AscendC: [
    { label: 'GetBlockIdx', kind: 'function', insert: 'GetBlockIdx()' },
    { label: 'GetBlockNum', kind: 'function', insert: 'GetBlockNum()' },
    { label: 'GetSubBlockIdx', kind: 'function', insert: 'GetSubBlockIdx()' },
    { label: 'SetKernelMode', kind: 'function', snippet: 'SetKernelMode(KernelMode::${1:AIV_MODE})' },
    { label: 'SetFlag', kind: 'function', snippet: 'SetFlag<AscendC::HardEvent::${1:MTE2_V}>(EVENT_ID0)' },
    { label: 'WaitFlag', kind: 'function', snippet: 'WaitFlag<AscendC::HardEvent::${1:MTE2_V}>(EVENT_ID0)' },
    { label: 'PipeBarrier', kind: 'function', snippet: 'PipeBarrier<${1:PIPE_V}>()' },
  ],
  std: ['vector', 'array', 'max', 'min', 'fabs', 'abs', 'sqrt', 'exp', 'log', 'printf', 'fill', 'memcpy'].map((n) => ({
    label: n,
    kind: n === 'vector' || n === 'array' ? 'type' : 'function',
    insert: n === 'vector' || n === 'array' ? n : `${n}()`,
  })),
}

const ASCENDC_APIS: CodeCompletion[] = Object.entries(SIGNATURES)
  .filter(([k]) => /^[A-Z]/.test(k))
  .map(([label, sig]) => ({
    label,
    kind: 'function' as CodeCompletionKind,
    detail: `(${sig.params.join(', ')})`,
    info: sig.tip,
    insert: `${label}(`,
  }))

const ASCENDC_KWS: CodeCompletion[] = [
  '__global__', '__aicore__', '__vector__', '__cube__', '__mix__', 'constexpr', 'const', 'auto', 'class', 'struct', 'public', 'private',
  'template', 'typename', 'void', 'bool', 'int', 'float', 'half', 'bfloat16_t', 'int8_t', 'uint8_t',
  'int16_t', 'uint16_t', 'int32_t', 'uint32_t', 'int64_t', 'uint64_t', 'GM_ADDR', 'LocalTensor',
  'GlobalTensor', 'TBuf', 'TQue', 'TPipe', 'QuePosition', 'HardEvent', 'RoundMode', 'AscendC', 'matmul',
  'LocalMemAllocator', 'Hardware', 'ShapeInfo', 'CacheMode', 'TCubeTiling', 'MatmulImpl', 'FixpipeParamsV220',
  'GetBlockIdx', 'GetBlockNum', 'GetSubBlockIdx',
  'aclInit', 'aclrtSetDevice', 'aclrtCreateStream', 'aclrtSynchronizeStream',
  'aclrtMalloc', 'aclrtMallocHost', 'aclrtMemcpy', 'aclrtFree', 'aclrtFreeHost',
  'aclrtDestroyStream', 'aclrtResetDevice', 'aclFinalize',
].map((label) => ({
  label,
  kind: (label.startsWith('acl') ? 'function' : /^[A-Z]/.test(label) ? 'type' : 'keyword') as CodeCompletionKind,
}))

const PY_NUMPY = [
  'arange', 'argmax', 'argmin', 'array', 'asarray', 'concatenate', 'cumsum', 'dot', 'einsum', 'empty',
  'exp', 'eye', 'float16', 'float32', 'full', 'int8', 'int32', 'int64', 'isfinite', 'linspace', 'log',
  'matmul', 'max', 'mean', 'min', 'ones', 'random', 'reshape', 'shape', 'sqrt', 'squeeze', 'stack',
  'sum', 'tile', 'transpose', 'where', 'zeros',
]
const PY_TORCH = [
  'all', 'arange', 'bfloat16', 'cumsum', 'empty', 'float16', 'float32', 'int8', 'int32', 'int64',
  'matmul', 'no_grad', 'ones', 'reshape', 'tensor', 'transpose', 'zeros',
]
const PY_KWS = [
  'False', 'None', 'True', 'and', 'as', 'assert', 'break', 'class', 'continue', 'def', 'elif', 'else',
  'except', 'finally', 'for', 'from', 'if', 'import', 'in', 'is', 'lambda', 'not', 'or', 'pass',
  'raise', 'return', 'try', 'while', 'with', 'yield',
]

function stripCommentsAndStrings(src: string, isCpp: boolean): string {
  const n = src.length
  const out = src.split('')
  let i = 0
  while (i < n) {
    const ch = src[i]!
    const next = src[i + 1]
    if (isCpp) {
      if (ch === '/' && next === '/') {
        while (i < n && src[i] !== '\n') out[i++] = ' '
        continue
      }
      if (ch === '/' && next === '*') {
        out[i++] = ' '
        out[i++] = ' '
        while (i < n && !(src[i] === '*' && src[i + 1] === '/')) {
          if (src[i] !== '\n') out[i] = ' '
          i++
        }
        if (i < n) { out[i++] = ' '; out[i++] = ' ' }
        continue
      }
    } else if (ch === '#') {
      while (i < n && src[i] !== '\n') out[i++] = ' '
      continue
    }
    if (ch === '"' || ch === "'") {
      const triple = !isCpp && src.slice(i, i + 3) === ch.repeat(3)
      const qLen = triple ? 3 : 1
      for (let k = 0; k < qLen && i < n; k++) out[i++] = ' '
      while (i < n) {
        if (src[i] === '\\') {
          out[i++] = ' '
          if (i < n && src[i] !== '\n') out[i++] = ' '
          continue
        }
        if (triple && src.slice(i, i + 3) === ch.repeat(3)) {
          for (let k = 0; k < 3; k++) out[i++] = ' '
          break
        }
        if (!triple && (src[i] === ch || src[i] === '\n')) {
          if (src[i] === ch) out[i++] = ' '
          break
        }
        if (src[i] !== '\n') out[i] = ' '
        i++
      }
      continue
    }
    i++
  }
  return out.join('')
}

function extractCppSymbols(src: string, wordFrom: number, wordTo: number) {
  const clean = stripCommentsAndStrings(src, true)
  const masked = clean.slice(0, wordFrom) + ' '.repeat(Math.max(0, wordTo - wordFrom)) + clean.slice(wordTo)
  const symbols = new Map<string, CodeCompletion>()
  const varTypes = new Map<string, string>()

  const put = (label: string, kind: CodeCompletionKind, detail?: string, boost = 12) => {
    if (!label || label.length < 2 || /^(if|for|while|switch|return|else|auto|const|void|class|struct|public|private)$/.test(label)) return
    if (!symbols.has(label)) {
      symbols.set(label, { label, kind, detail, boost })
    }
  }

  // Known Ascend C container types: TQue<...> a, b; GlobalTensor<float> xGm_; TPipe pipe_;
  const containerRe = /\b(TQue|TBuf|TPipe|GlobalTensor|LocalTensor|std::vector|vector)\s*(?:<[^;{}()]*>)?\s*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)/g
  let m: RegExpExecArray | null
  while ((m = containerRe.exec(masked)) !== null) {
    const rawType = m[1]!.replace(/^std::/, '')
    for (const part of m[2]!.split(',')) {
      const name = part.trim()
      if (/^[A-Za-z_]\w*$/.test(name)) {
        varTypes.set(name, rawType)
        put(name, name.endsWith('_') ? 'property' : 'variable', rawType, 18)
      }
    }
  }

  // auto xL = inQueueX_.AllocTensor<float>(); -> LocalTensor
  const autoRe = /\bauto\s*&?\s*([A-Za-z_]\w*)\s*=\s*([^\n;]+)/g
  while ((m = autoRe.exec(masked)) !== null) {
    const name = m[1]!
    const rhs = m[2]!
    const inferred = /\.(?:AllocTensor|DeQue|Get)\b/.test(rhs) ? 'LocalTensor' : 'auto'
    if (inferred !== 'auto') varTypes.set(name, inferred)
    put(name, 'variable', inferred, 16)
  }

  // Typed declarations & params: uint32_t tileLen_, GM_ADDR x, float maxErr
  const declRe = /\b(?:constexpr\s+|const\s+|static\s+)*(?:uint32_t|int32_t|int64_t|uint64_t|int16_t|uint16_t|int8_t|uint8_t|size_t|float|double|half|bfloat16_t|int|bool|GM_ADDR)\s*\*?\s*&?\s*([A-Za-z_]\w*(?:\s*(?:=\s*[^,);]+)?(?:\s*,\s*\*?\s*[A-Za-z_]\w*(?:\s*=\s*[^,);]+)?)*)?)/g
  while ((m = declRe.exec(masked)) !== null) {
    const first = m[1] || ''
    for (const seg of first.split(',')) {
      const nm = seg.replace(/=.*/, '').replace(/[*&]/g, '').trim()
      if (/^[A-Za-z_]\w*$/.test(nm)) {
        put(nm, nm.endsWith('_') ? 'property' : 'variable', nm.endsWith('_') ? '成员' : '变量', 15)
      }
    }
  }

  // Classes / structs / functions
  const clsRe = /\b(?:class|struct)\s+([A-Za-z_]\w*)/g
  while ((m = clsRe.exec(masked)) !== null) put(m[1]!, 'class', 'class', 14)

  const fnRe = /\b(?:void|int|bool|float|double|uint32_t|int32_t|size_t)\s+([A-Za-z_]\w*)\s*\(/g
  while ((m = fnRe.exec(masked)) !== null) put(m[1]!, 'function', '函数', 13)

  return { symbols, varTypes }
}

function extractPythonSymbols(src: string, wordFrom: number, wordTo: number) {
  const clean = stripCommentsAndStrings(src, false)
  const masked = clean.slice(0, wordFrom) + ' '.repeat(Math.max(0, wordTo - wordFrom)) + clean.slice(wordTo)
  const symbols = new Map<string, CodeCompletion>()
  const selfMembers = new Set<string>()
  const kwSet = new Set(PY_KWS)

  const put = (label: string, kind: CodeCompletionKind, detail?: string, boost = 14) => {
    if (!label || label.length < 2 || kwSet.has(label)) return
    if (!symbols.has(label)) symbols.set(label, { label, kind, detail, boost })
  }

  let m: RegExpExecArray | null
  const defRe = /\bdef\s+([A-Za-z_]\w*)\s*\(([^)]*)\)/g
  while ((m = defRe.exec(masked)) !== null) {
    put(m[1]!, 'function', 'def', 15)
    for (const rawP of m[2]!.split(',')) {
      const p = rawP.replace(/[:=].*/, '').replace(/^\*+/, '').trim()
      if (/^[A-Za-z_]\w*$/.test(p) && p !== 'self' && p !== 'cls') put(p, 'variable', '参数', 17)
    }
  }

  const clsRe = /\bclass\s+([A-Za-z_]\w*)/g
  while ((m = clsRe.exec(masked)) !== null) put(m[1]!, 'class', 'class', 15)

  const selfRe = /\bself\.([A-Za-z_]\w*)/g
  while ((m = selfRe.exec(masked)) !== null) selfMembers.add(m[1]!)

  // Assignments & tuple unpacking: a, b = ..., for i, end in ...
  const assignRe = /^[ \t]*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*(?::[^=\n]+)?=(?!=)/gm
  while ((m = assignRe.exec(masked)) !== null) {
    for (const seg of m[1]!.split(',')) {
      const nm = seg.trim()
      if (/^[A-Za-z_]\w*$/.test(nm)) put(nm, 'variable', '变量', 16)
    }
  }
  const forRe = /\bfor\s+([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s+in\b/g
  while ((m = forRe.exec(masked)) !== null) {
    for (const seg of m[1]!.split(',')) {
      const nm = seg.trim()
      if (/^[A-Za-z_]\w*$/.test(nm)) put(nm, 'variable', '循环变量', 16)
    }
  }
  const asRe = /\bas\s+([A-Za-z_]\w*)/g
  while ((m = asRe.exec(masked)) !== null) put(m[1]!, 'variable', '别名', 15)

  return { symbols, selfMembers }
}

function detectCallSignature(src: string, pos: number): CodeSignatureResult | null {
  let depthP = 0
  let depthB = 0
  let depthC = 0
  let argIndex = 0
  let openPos = -1
  let inStr = ''

  for (let i = pos - 1; i >= 0; i--) {
    const ch = src[i]!
    if (inStr) {
      if (ch === inStr && src[i - 1] !== '\\') inStr = ''
      continue
    }
    if (ch === '"' || ch === "'") { inStr = ch; continue }
    if (ch === ')') { depthP++; continue }
    if (ch === ']') { depthB++; continue }
    if (ch === '}') { depthC++; continue }
    if (ch === '[') { if (depthB > 0) depthB--; continue }
    if (ch === '{') { if (depthC > 0) depthC--; else break; continue }
    if (ch === '(') {
      if (depthP > 0) { depthP--; continue }
      openPos = i
      break
    }
    if (ch === ',' && !depthP && !depthB && !depthC) argIndex++
    if (ch === ';' && !depthP && !depthB && !depthC) break
  }
  if (openPos < 1) return null

  const before = src
    .slice(Math.max(0, openPos - 96), openPos)
    .trimEnd()
    .replace(/<[^<>()]*>\s*$/, '')
    .trimEnd()
  const fnM = before.match(/([A-Za-z_]\w*)$/)
  if (!fnM) return null
  const fnName = fnM[1]!
  const sig = SIGNATURES[fnName]
  if (!sig) return null

  let label = `${fnName}(`
  const params: Array<[number, number]> = []
  sig.params.forEach((p, idx) => {
    if (idx > 0) label += ', '
    const from = label.length
    label += p
    params.push([from, label.length])
  })
  label += ')'

  return {
    label,
    params,
    active: Math.min(argIndex, Math.max(0, params.length - 1)),
    info: sig.tip,
  }
}

export interface EditorExtensionOptions {
  isCpp: () => boolean
  onRun?: () => void
  onSave?: () => void
  onAskSelection?: () => void
}

/**
 * 为 @dou-ui/code DouCodeEditor 打造的 CANN / Ascend C / Python 智能扩展：
 * - 真变量 / 成员 / 枚举自动补全（不漏局部变量、不污染正在输入的变量名）
 * - 实时函数签名与 910B 易错提示卡（DataCopy / InitBuffer / Mmad / Fixpipe / CrossCoreSetFlag）
 * - 悬停文档（Hover）与高频快捷键（⌘↵ 运行 / ⌘S 保存 / ⌘L 选区问 AI）
 */
export function createCannCodeExtension(opts: EditorExtensionOptions): CodeExtension {
  return defineCodeExtension({
    name: 'cann-intellisense',
    completionTriggers: ['.', ':', '>'],
    lint(ctx) {
      if (!opts.isCpp()) return []
      return lintAscendC(ctx.doc.toString())
    },
    keymap: () => ({
      'Mod-Enter': () => {
        if (opts.onRun) { opts.onRun(); return true }
        return false
      },
      'Mod-s': () => {
        if (opts.onSave) { opts.onSave(); return true }
        return false
      },
      'Mod-l': () => {
        if (opts.onAskSelection) { opts.onAskSelection(); return true }
        return false
      },
    }),
    completion(req, ctx): CodeCompletionResult | null {
      const src = ctx.doc.toString()
      const isCpp = opts.isCpp()
      const beforeWord = src.slice(Math.max(0, req.word.from - 64), req.word.from)

      if (isCpp) {
        const { symbols, varTypes } = extractCppSymbols(src, req.word.from, req.word.to)

        // Scope completion: QuePosition::, HardEvent::, AscendC::, matmul::, std::
        const scopeM = beforeWord.match(/([A-Za-z_]\w*)::$/)
        if (scopeM) {
          const items = CPP_SCOPES[scopeM[1]!]
          if (items) return { from: req.word.from, options: items }
        }

        // Member completion: inQueueX_. / pipe_. / xGm_.
        const memM = beforeWord.match(/([A-Za-z_]\w*)(?:\.|->)$/)
        if (memM) {
          const objType = varTypes.get(memM[1]!)
          if (objType && CPP_MEMBERS[objType]) {
            return { from: req.word.from, options: CPP_MEMBERS[objType]! }
          }
          const allMembers = Object.values(CPP_MEMBERS).flat()
          return { from: req.word.from, options: allMembers }
        }

        if (!req.explicit && req.word.text.length < 1) return null
        const merged = [...symbols.values(), ...ASCENDC_APIS, ...ASCENDC_KWS]
        return { from: req.word.from, options: merged }
      } else {
        const { symbols, selfMembers } = extractPythonSymbols(src, req.word.from, req.word.to)
        const dotM = beforeWord.match(/([A-Za-z_]\w*)\.$/)
        if (dotM) {
          const target = dotM[1]!
          if (target === 'np' || target === 'numpy') {
            return { from: req.word.from, options: PY_NUMPY.map((label) => ({ label, kind: 'function', detail: 'numpy' })) }
          }
          if (target === 'torch') {
            return { from: req.word.from, options: PY_TORCH.map((label) => ({ label, kind: 'function', detail: 'torch' })) }
          }
          if (target === 'self') {
            return { from: req.word.from, options: [...selfMembers].map((label) => ({ label, kind: 'property', detail: 'self' })) }
          }
          return {
            from: req.word.from,
            options: ['shape', 'dtype', 'ndim', 'size', 'T', 'astype', 'reshape', 'transpose', 'sum', 'mean', 'max', 'min', 'to', 'tolist', 'copy'].map((label) => ({
              label,
              kind: 'property',
            })),
          }
        }
        if (!req.explicit && req.word.text.length < 1) return null
        const pyBuiltins: CodeCompletion[] = ['len', 'range', 'enumerate', 'zip', 'print', 'min', 'max', 'sum', 'abs', 'float', 'int', 'list', 'dict', 'np', 'torch'].map(
          (label) => ({ label, kind: 'function', detail: 'builtin' }),
        )
        const pyKws: CodeCompletion[] = PY_KWS.map((label) => ({ label, kind: 'keyword' }))
        return { from: req.word.from, options: [...symbols.values(), ...pyBuiltins, ...pyKws] }
      }
    },
    signature(req, ctx): CodeSignatureResult | null {
      return detectCallSignature(ctx.doc.toString(), req.pos)
    },
    hover(req, ctx): CodeHoverResult | null {
      const src = ctx.doc.toString()
      let from = req.pos
      let to = req.pos
      while (from > 0 && /[A-Za-z0-9_]/.test(src[from - 1]!)) from--
      while (to < src.length && /[A-Za-z0-9_]/.test(src[to]!)) to++
      const word = src.slice(from, to)
      const sig = SIGNATURES[word]
      if (!sig) return null
      return {
        from,
        to,
        content: `${word}(${sig.params.join(', ')})\n${sig.tip}`,
      }
    },
  })
}
