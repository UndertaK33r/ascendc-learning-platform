import type { CodeDiagnostic } from '@dou-ui/code'

const TYPE_BYTES: Record<string, number> = {
  int8_t: 1,
  uint8_t: 1,
  char: 1,
  half: 2,
  bfloat16_t: 2,
  int16_t: 2,
  uint16_t: 2,
  float: 4,
  int32_t: 4,
  uint32_t: 4,
  int: 4,
  double: 8,
  int64_t: 8,
  uint64_t: 8,
}

/**
 * 昇腾 910B Ascend C 实时静态检查器（驱动 @dou-ui/code 边写边检与 ⌘. Quick Fix 一键修复）
 */
export function lintAscendC(src: string): CodeDiagnostic[] {
  const diags: CodeDiagnostic[] = []
  if (!src.trim()) return diags

  // 1. 统计各队列 AllocTensor / DeQue 与 FreeTensor 配对情况
  const queueAcquire = new Map<string, Array<{ pos: number; end: number; varName: string }>>()
  const queueFree = new Map<string, number>()

  const acqRe = /(?:auto|LocalTensor\s*<[^>]+>)\s+([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\.(AllocTensor|DeQue)\s*(?:<[^>]+>)?\s*\(\s*\)/g
  let m: RegExpExecArray | null
  while ((m = acqRe.exec(src)) !== null) {
    const varName = m[1]!
    const qName = m[2]!
    const arr = queueAcquire.get(qName) || []
    arr.push({ pos: m.index, end: m.index + m[0].length, varName })
    queueAcquire.set(qName, arr)
  }

  const freeRe = /([A-Za-z_]\w*)\.FreeTensor\s*\(\s*([A-Za-z_]\w*)\s*\)/g
  while ((m = freeRe.exec(src)) !== null) {
    const qName = m[1]!
    queueFree.set(qName, (queueFree.get(qName) || 0) + 1)
  }

  for (const [qName, acqs] of queueAcquire.entries()) {
    const freed = queueFree.get(qName) || 0
    // TQue 的典型流程是 AllocTensor (生产端) + EnQue -> DeQue (消费端) + FreeTensor，
    // 所以每个 DeQue 必须至少对应一次 FreeTensor（若只有 AllocTensor 而无 EnQue/FreeTensor 也漏释放）
    const hasEnQue = new RegExp(`\\b${qName}\\.EnQue\\s*\\(`).test(src)
    const dequeItems = acqs.filter((a) => src.slice(a.pos, a.end).includes('.DeQue'))
    const expectedMinFree = hasEnQue ? dequeItems.length : acqs.length
    if (expectedMinFree > freed) {
      const target = (dequeItems[dequeItems.length - 1] || acqs[acqs.length - 1])!
      diags.push({
        from: target.pos,
        to: target.end,
        severity: 'warning',
        source: '910B-lint',
        message: `队列 ${qName} 取出的 LocalTensor (${target.varName}) 疑似缺少成对的 FreeTensor，Double Buffer 槽位耗尽将引发硬件死锁`,
        actions: [
          {
            label: `在当前行后插入 ${qName}.FreeTensor(${target.varName});`,
            run(ctx, d) {
              const line = ctx.doc.lineAt(d.to)
              const indent = line.text.match(/^\s*/)?.[0] || '        '
              ctx.transact((tr) => tr.replace(line.to, line.to, `\n${indent}${qName}.FreeTensor(${target.varName});`))
            },
          },
        ],
      })
    }
  }

  // 2. DataCopy 参数顺序疑似写反（CopyIn 应为 DataCopy(local, gm, n)；CopyOut 应为 DataCopy(gm, local, n)）
  const dcRe = /\bDataCopy\s*\(\s*([^,()]+?)\s*,\s*([^,()]+?)\s*,\s*([^,()]+?)\s*\)/g
  while ((m = dcRe.exec(src)) !== null) {
    const arg0 = m[1]!.trim()
    const arg1 = m[2]!.trim()
    const arg2 = m[3]!.trim()
    const beforeCtx = src.slice(Math.max(0, m.index - 260), m.index)
    const inCopyIn = /\bCopyIn\s*\(/.test(beforeCtx) && !/\bCopyOut\s*\(/.test(beforeCtx.slice(beforeCtx.lastIndexOf('CopyIn')))
    const inCopyOut = /\bCopyOut\s*\(/.test(beforeCtx) && !/\bCopyIn\s*\(/.test(beforeCtx.slice(beforeCtx.lastIndexOf('CopyOut')))
    const arg0LooksGm = /gm/i.test(arg0)
    const arg1LooksGm = /gm/i.test(arg1)

    if ((inCopyIn && arg0LooksGm && !arg1LooksGm) || (inCopyOut && !arg0LooksGm && arg1LooksGm)) {
      const fullFrom = m.index
      const fullTo = m.index + m[0].length
      diags.push({
        from: fullFrom,
        to: fullTo,
        severity: 'warning',
        source: '910B-lint',
        message: `DataCopy 第 1 参永远是目标 dst、第 2 参是源 src；当前在 ${inCopyIn ? 'CopyIn' : 'CopyOut'} 中疑似将 GM 与 LocalTensor 写反`,
        actions: [
          {
            label: `交换 dst 与 src：DataCopy(${arg1}, ${arg0}, ${arg2})`,
            run(ctx, d) {
              ctx.transact((tr) => tr.replace(d.from, d.to, `DataCopy(${arg1}, ${arg0}, ${arg2})`))
            },
          },
        ],
      })
    }

    // 3. 常量 count 非 32B 对齐疑点（默认按 4B float 或显式类型推断）
    if (/^\d+$/.test(arg2)) {
      const cnt = Number(arg2)
      const elemBytes = /int8/i.test(src) && !/\bfloat\b/.test(src) ? 1 : /\bhalf\b|\bbfloat16_t\b/.test(src) && !/\bfloat\b/.test(src) ? 2 : 4
      if (cnt > 0 && (cnt * elemBytes) % 32 !== 0) {
        diags.push({
          from: m.index,
          to: m.index + m[0].length,
          severity: 'warning',
          source: '910B-lint',
          message: `DataCopy 常量长度 ${cnt}（按 ${elemBytes}B 计共 ${cnt * elemBytes}B）不是 32B 整数倍；非对齐尾块请改用 DataCopyPad`,
        })
      }
    }
  }

  // 4. 静态估算 InitBuffer 总 UB 水位（红线 192 KB = 196608 B）
  let totalUbBytes = 0
  let lastInitPos = -1
  let lastInitEnd = -1
  const initRe = /\.InitBuffer\s*\(\s*[^,]+,\s*(\d+)\s*,\s*(\d+(?:\s*\*\s*\d+)*)\s*(?:\*\s*sizeof\s*\(\s*([A-Za-z_]\w*)\s*\))?\s*\)/g
  while ((m = initRe.exec(src)) !== null) {
    const bufNum = Number(m[1])
    const rawSize = m[2]!.split('*').reduce((acc, part) => acc * Number(part.trim()), 1)
    const typeName = m[3]
    const mult = typeName ? (TYPE_BYTES[typeName] || 4) : 1
    totalUbBytes += bufNum * rawSize * mult
    lastInitPos = m.index
    lastInitEnd = m.index + m[0].length
  }
  if (totalUbBytes > 192 * 1024 && lastInitPos >= 0) {
    diags.push({
      from: lastInitPos,
      to: lastInitEnd,
      severity: 'error',
      source: '910B-lint',
      message: `静态估算 UB 申请总量 ${(totalUbBytes / 1024).toFixed(1)} KB 已超过 910B 单核 UB 物理上限 192 KB，请缩小 tileLength 或调减 buffer 槽数`,
    })
  }

  // 5. 硬同步 / 跨核同步配对失衡检测
  const setFlags = [...src.matchAll(/\bSetFlag\s*</g)]
  const waitFlags = [...src.matchAll(/\bWaitFlag\s*</g)]
  if (setFlags.length !== waitFlags.length) {
    const anchor = setFlags.length > waitFlags.length ? setFlags[setFlags.length - 1]! : waitFlags[waitFlags.length - 1]!
    diags.push({
      from: anchor.index,
      to: anchor.index + anchor[0].length,
      severity: 'warning',
      source: '910B-lint',
      message: `SetFlag (${setFlags.length}) 与 WaitFlag (${waitFlags.length}) 次数不相等，核内硬同步未成对配平极易导致 AICore 卡死`,
    })
  }

  const ccSet = [...src.matchAll(/\bCrossCoreSetFlag\b/g)]
  const ccWait = [...src.matchAll(/\bCrossCoreWaitFlag\b/g)]
  if (ccSet.length !== ccWait.length) {
    const anchor = ccSet.length > ccWait.length ? ccSet[ccSet.length - 1]! : ccWait[ccWait.length - 1]!
    diags.push({
      from: anchor.index,
      to: anchor.index + anchor[0].length,
      severity: 'warning',
      source: '910B-lint',
      message: `CrossCoreSetFlag (${ccSet.length}) 与 CrossCoreWaitFlag (${ccWait.length}) 数量不一致，请核对 AIC/AIV 1:2 跨核同步配平`,
    })
  }

  // 6. 温和提示未完成的 TODO 占位
  const todoRe = /\/\/\s*TODO[:：\s]?[^\n]*/gi
  while ((m = todoRe.exec(src)) !== null) {
    diags.push({
      from: m.index,
      to: m.index + m[0].length,
      severity: 'info',
      source: '任务提示',
      message: m[0].replace(/^\/\/\s*/, '').trim(),
    })
  }

  return diags.slice(0, 30)
}
