import type { CodeDiagnostic } from '@dou-ui/code'

/**
 * 将 g++ 编译输出或 Python Traceback 解析为 @dou-ui/code 原生 CodeDiagnostic[]
 * 自动精确定位到对应行首/行尾偏移，驱动编辑器行内波浪线与行号槽错误图标。
 */
export function parseDiagnostics(code: string, output: string, isCpp: boolean): CodeDiagnostic[] {
  if (!output.trim()) return []
  const lines = code.split('\n')
  const lineOffsets: number[] = []
  let acc = 0
  for (const ln of lines) {
    lineOffsets.push(acc)
    acc += ln.length + 1
  }

  const diags: CodeDiagnostic[] = []
  const seen = new Set<string>()

  const pushLine = (lineNum: number, colNum: number | null, severity: 'error' | 'warning', message: string, source: string) => {
    const idx = lineNum - 1
    if (idx < 0 || idx >= lines.length) return
    const key = `${lineNum}:${severity}:${message.slice(0, 60)}`
    if (seen.has(key)) return
    seen.add(key)

    const lineText = lines[idx] ?? ''
    const base = lineOffsets[idx] ?? 0
    let from = base
    let to = base + lineText.length
    if (colNum && colNum > 0 && colNum <= lineText.length) {
      from = base + colNum - 1
      const rest = lineText.slice(colNum - 1)
      const tok = rest.match(/^[A-Za-z_]\w*|\S/)
      to = Math.min(base + lineText.length, from + Math.max(1, tok ? tok[0].length : 1))
    } else {
      const lead = lineText.search(/\S/)
      if (lead >= 0) from = base + lead
    }
    if (to <= from) to = Math.min(code.length, from + 1)
    diags.push({ from, to, severity, message: message.trim(), source })
  }

  if (isCpp) {
    const re = /^(?:[^\n:]*\.(?:cpp|cc|h|hpp|asc)):(\d+):(?:(\d+):)?\s*(fatal error|error|warning):\s*(.+)$/gm
    let m: RegExpExecArray | null
    while ((m = re.exec(output)) !== null) {
      const ln = Number(m[1])
      const col = m[2] ? Number(m[2]) : null
      const sev = m[3] === 'warning' ? 'warning' : 'error'
      pushLine(ln, col, sev, m[4] || '编译错误', 'g++')
    }
  } else {
    const pyLines = output.split('\n')
    let lastErr = ''
    for (let i = pyLines.length - 1; i >= 0; i--) {
      const t = pyLines[i]!.trim()
      if (/^[A-Za-z_]\w*(?:Error|Exception):/.test(t)) {
        lastErr = t
        break
      }
    }
    const re = /File\s+"([^"]+)",\s+line\s+(\d+)/g
    let m: RegExpExecArray | null
    while ((m = re.exec(output)) !== null) {
      const fname = m[1] || ''
      if (fname.includes('test_') || fname.includes('pytest') || fname.includes('/usr/')) continue
      pushLine(Number(m[2]), null, 'error', lastErr || '运行时异常', 'python')
    }
  }

  return diags.slice(0, 40)
}
