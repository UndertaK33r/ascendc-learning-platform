import { defineCodeLanguage, type CodeLanguage, type CodeTokenType } from '@dou-ui/code'

export interface AscendCState {
  inBlockComment: boolean
  inString: string | null
}

const KEYWORDS = new Set([
  'alignas', 'alignof', 'auto', 'break', 'case', 'catch', 'class', 'const', 'constexpr',
  'consteval', 'constinit', 'continue', 'default', 'delete', 'do', 'else', 'enum', 'explicit',
  'export', 'extern', 'false', 'for', 'friend', 'goto', 'if', 'inline', 'mutable', 'namespace',
  'new', 'noexcept', 'nullptr', 'operator', 'override', 'final', 'private', 'protected', 'public',
  'return', 'sizeof', 'static', 'static_assert', 'static_cast', 'reinterpret_cast', 'const_cast',
  'dynamic_cast', 'struct', 'switch', 'template', 'this', 'throw', 'true', 'try', 'typedef',
  'typename', 'union', 'using', 'virtual', 'volatile', 'while',
  // Ascend C qualifiers
  '__global__', '__aicore__', '__vector__', '__cube__', '__mix__', '__gm__', '__ubuf__', '__cbuf__', '__ca__', '__cb__', '__cc__',
])

const TYPES = new Set([
  'void', 'bool', 'char', 'short', 'int', 'long', 'float', 'double', 'signed', 'unsigned',
  'size_t', 'ptrdiff_t', 'int8_t', 'uint8_t', 'int16_t', 'uint16_t', 'int32_t', 'uint32_t',
  'int64_t', 'uint64_t', 'half', 'bfloat16_t', 'GM_ADDR',
  'LocalTensor', 'GlobalTensor', 'TBuf', 'TQue', 'TPipe', 'TPosition', 'QuePosition',
  'HardEvent', 'RoundMode', 'SyncEvent', 'DataCopyParams', 'DataCopyPadParams',
  'DataCopyExtParams', 'DataCopyPadExtParams', 'MmadParams', 'FixpipeParamsV220',
  'LocalMemAllocator', 'Hardware', 'ShapeInfo', 'CacheMode', 'TCubeTiling', 'MatmulImpl',
  'AscendC', 'matmul', 'std', 'vector', 'array', 'string',
])

/**
 * Ascend C / C++17 语言词法器（供 @dou-ui/code DouCodeEditor 原生使用）
 */
export const ascendc: CodeLanguage<AscendCState> = defineCodeLanguage<AscendCState>({
  name: 'ascendc',
  aliases: ['cpp', 'c++', 'c', 'asc', 'hpp', 'h'],
  startState: () => ({ inBlockComment: false, inString: null }),
  copyState: (s) => ({ ...s }),
  sameState: (a, b) => a.inBlockComment === b.inBlockComment && a.inString === b.inString,
  token(stream, state): CodeTokenType | null {
    if (state.inBlockComment) {
      while (!stream.eol()) {
        if (stream.match('*/')) {
          state.inBlockComment = false
          break
        }
        stream.next()
      }
      return 'comment'
    }

    if (state.inString) {
      const q = state.inString
      while (!stream.eol()) {
        const ch = stream.next()
        if (ch === '\\') {
          stream.next()
          continue
        }
        if (ch === q) {
          state.inString = null
          break
        }
      }
      return 'string'
    }

    if (stream.eatSpace()) return null

    // Preprocessor directives: #include, #define, #pragma ...
    if (stream.sol() && stream.match(/^#\s*[A-Za-z_]\w*/)) {
      return 'meta'
    }

    // Line comment
    if (stream.match('//')) {
      stream.skipToEnd()
      return 'comment'
    }

    // Block comment
    if (stream.match('/*')) {
      state.inBlockComment = true
      while (!stream.eol()) {
        if (stream.match('*/')) {
          state.inBlockComment = false
          break
        }
        stream.next()
      }
      return 'comment'
    }

    // Strings & char literals
    const quote = stream.match(/^["']/)
    if (quote) {
      const q = quote[0]
      let closed = false
      while (!stream.eol()) {
        const ch = stream.next()
        if (ch === '\\') {
          stream.next()
          continue
        }
        if (ch === q) {
          closed = true
          break
        }
      }
      if (!closed && q === '"') state.inString = q
      return 'string'
    }

    // Numbers (hex / bin / float / suffixes like 1.0f, 32u)
    if (stream.match(/^(?:0[xX][\da-fA-F']+|[0-9][\d']*(?:\.[\d']*)?(?:[eE][+-]?[\d']+)?|\.\d[\d']*(?:[eE][+-]?[\d']+)?)[uUlLfF]*/)) {
      return 'number'
    }

    // Identifiers, keywords, types, functions, properties
    const word = stream.match(/^[A-Za-z_]\w*/)
    if (word) {
      const name = word[0]
      if (KEYWORDS.has(name)) return 'keyword'
      if (TYPES.has(name)) return 'type'
      if (stream.match(/^\s*(?:<[^;{}()]*>\s*)?\(/, false)) return 'function'
      const before = stream.string.slice(0, stream.start).trimEnd()
      if (before.endsWith('.') || before.endsWith('->')) return 'property'
      if (/^[A-Z][A-Z0-9_]{2,}$/.test(name)) return 'meta'
      if (/^[A-Z][a-zA-Z0-9_]*$/.test(name)) return 'type'
      return 'variable'
    }

    if (stream.match(/^(?:->|::|<<=?|>>=?|&&|\|\||<=|>=|==|!=|\+\+|--|[-+*/%&|^~<>!=]=?)/)) {
      return 'operator'
    }

    if (stream.eat(/[()[\]{},:;.#]/)) return 'punctuation'

    stream.next()
    return null
  },
  comment: { line: '//', block: ['/*', '*/'] },
  indentAfter: /\{\s*(?:\/\/.*)?$/,
})
