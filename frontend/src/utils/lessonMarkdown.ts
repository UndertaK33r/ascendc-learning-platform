import katex from 'katex'

/**
 * 清洗审视题或引用字符串里的 `[[src:file:start-end|label]]` 壳，返回可读标签与目标地址
 */
export function parseSourceRef(raw: string): { target: string; display: string } {
  const trimmed = (raw || '').trim()
  const m = trimmed.match(/^\[\[src:([A-Za-z0-9_.-]+:\d+(?:-\d+)?)(?:\|([^\]]+))?\]\]$/)
  if (m) {
    const target = m[1]!
    const label = m[2]?.trim()
    return { target, display: label ? `${target} · ${label}` : target }
  }
  const bare = trimmed.match(/([A-Za-z0-9_.-]+:\d+(?:-\d+)?)/)
  return { target: bare ? bare[1]! : trimmed, display: trimmed }
}

/**
 * 安全离线渲染 KaTeX 公式（无需外网 CDN）
 */
export function renderKatex(expr: string, displayMode = false): string {
  try {
    return katex.renderToString(expr.trim(), {
      displayMode,
      throwOnError: false,
      strict: 'ignore',
    })
  } catch {
    return expr
  }
}

function escapeBracketLabel(s: string): string {
  return s.replace(/\[/g, '\\[').replace(/\]/g, '\\]')
}

/**
 * 预处理讲义 Markdown：
 * 1. 剥离顶部重复的 `# H1` 标题（页面头部已渲染完整 H1）；
 * 2. 将 `[[src:file:start-end|label]]` 转为 `#src:...` 锚点链接，由 DouMarkdown `#link` 槽渲染为可点击源码跳转胶囊；
 * 3. 将代码块外的 `$$...$$` 转为 ` ```math ` 块、`$...$` 转为 `#math:...` 链接，由 KaTeX 原生渲染。
 */
export function preprocessLessonMarkdown(raw: string): string {
  if (!raw) return ''
  // 1. 去除首行重复的 H1 标题
  let src = raw.replace(/^\s*#\s+[^\n]+\n+/, '')

  // 2. 按围栏代码块切分，确保绝不误伤代码示例内部文本
  const fenceRe = /(```[\s\S]*?```)/g
  const chunks = src.split(fenceRe)

  return chunks
    .map((chunk, idx) => {
      // 奇数下标是围栏代码块，原样保留
      if (idx % 2 === 1) return chunk

      // 2a. 块级数学公式 $$...$$ -> ```math ... ```
      let out = chunk.replace(/\$\$\s*\n?([\s\S]+?)\n?\s*\$\$/g, (_, expr: string) => {
        const cleaned = expr.trim()
        if (!cleaned) return ''
        return `\n\`\`\`math\n${cleaned}\n\`\`\`\n`
      })

      // 2b. 再按行内反引号切分，保护 `code` 不被替换
      const inlineParts = out.split(/(`[^`\n]+`)/g)
      return inlineParts
        .map((part, i) => {
          if (i % 2 === 1) return part

          // 源码引用 [[src:file:start-end|label]] -> 可点击 #src: 链接
          let text = part.replace(
            /\[\[src:([A-Za-z0-9_.-]+):(\d+(?:-\d+)?)(?:\|([^\]]+))?\]\]/g,
            (_, file: string, range: string, label?: string) => {
              const target = `${file}:${range}`
              const display = label ? `${target} · ${label.trim()}` : target
              return `[${escapeBracketLabel(display)}](#src:${encodeURIComponent(target)})`
            },
          )

          // 行内数学公式 $...$ -> #math: 链接（排除纯金额如 $100）
          text = text.replace(
            /(^|[^\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$(?!\$)/g,
            (full, prefix: string, expr: string) => {
              const trimmed = expr.trim()
              if (!trimmed || /^\d+(?:[.,]\d+)?$/.test(trimmed)) return full
              return `${prefix}[${escapeBracketLabel(trimmed)}](#math:${encodeURIComponent(trimmed)})`
            },
          )

          return text
        })
        .join('')
    })
    .join('')
}
