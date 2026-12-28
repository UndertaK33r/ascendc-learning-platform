<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { toast } from 'dou-ui'
import { DouCodeEditor, defineCodeExtension, python, shell, type CodeGutterMarker } from '@dou-ui/code'
import type { SourceFileInfo, SourceLandmark } from '@/types'
import { api } from '@/api'
import { ascendc } from '@/editor/ascendc'
import { SearchIcon, SparklesIcon } from '@dou-ui/icons'

const emit = defineEmits<{
  askAboutSource: [payload: { refText: string; snippet: string }]
  landmarksLoaded: [landmarks: SourceLandmark[]]
}>()

const files = ref<SourceFileInfo[]>([])
const landmarks = ref<SourceLandmark[]>([])
const activeFile = ref('kernel.asc')
const startLine = ref(5134)
const endLine = ref(5192)
const totalLines = ref(0)
const sliceCode = ref('')
const searchQ = ref('')
const hits = ref<number[]>([])
const loading = ref(false)

const fileOptions = computed(() =>
  files.value.map((f) => ({ value: f.name, label: `${f.name} (${f.total_lines} 行)` })),
)

const landmarkOptions = computed(() =>
  landmarks.value.map((l) => ({ value: `${l.start}-${l.end}`, label: `${l.title} (L${l.start}-${l.end})` })),
)

const editorLang = computed(() => {
  if (activeFile.value.endsWith('.py')) return python
  if (activeFile.value.endsWith('.sh')) return shell
  return ascendc
})

/**
 * 使用 @dou-ui/code 原生 CodeGutter 渲染真实绝对行号，
 * 让传入编辑器的正文保持 100% 纯净源码（不污染 C++ 词法高亮，复制也不带行号前缀）。
 */
const sourceExtensions = computed(() => {
  const baseLine = startLine.value
  return [
    defineCodeExtension({
      name: `abs-line-num-${baseLine}`,
      gutters: [
        {
          name: 'abs-ln',
          width: 48,
          markers(ctx): CodeGutterMarker[] {
            const out: CodeGutterMarker[] = []
            for (let ln = 1; ln <= ctx.doc.lines; ln++) {
              out.push({ line: ln, text: String(baseLine + ln - 1) })
            }
            return out
          },
        },
      ],
    }),
  ]
})

async function loadMeta() {
  if (files.value.length) return
  try {
    const res = await api.sources()
    files.value = res.files || []
    landmarks.value = res.landmarks || []
    emit('landmarksLoaded', landmarks.value)
    if (files.value.length && !files.value.some((f) => f.name === activeFile.value)) {
      activeFile.value = files.value[0]!.name
    }
  } catch (e) {
    toast.danger(`加载参考源码清单失败：${(e as Error).message}`)
  }
}

async function fetchSlice(file = activeFile.value, start = startLine.value, end = endLine.value, q = searchQ.value) {
  loading.value = true
  try {
    const res = await api.sourceSlice(file, start, end, q)
    activeFile.value = res.name
    startLine.value = res.start
    endLine.value = res.end
    totalLines.value = res.total_lines
    hits.value = res.hits || []
    sliceCode.value = (res.lines || []).map((l) => l.text).join('\n')
  } catch (e) {
    toast.danger((e as Error).message)
  } finally {
    loading.value = false
  }
}

function onPickLandmark(val: unknown) {
  if (!val || Array.isArray(val)) return
  const [s, e] = String(val).split('-').map(Number)
  if (s && e) fetchSlice('kernel.asc', s, e)
}

async function jumpLandmark(lm: SourceLandmark) {
  await loadMeta()
  await fetchSlice('kernel.asc', lm.start, lm.end)
}

async function jumpRef(refText: string) {
  await loadMeta()
  const m = refText.match(/([\w.-]+):(\d+)(?:-(\d+))?/)
  if (m) {
    const file = m[1]!
    const s = Math.max(1, Number(m[2]) - 10)
    const e = m[3] ? Number(m[3]) + 15 : s + 120
    await fetchSlice(file, s, e)
  } else {
    await fetchSlice()
  }
}

function expandContext() {
  const nextStart = Math.max(1, startLine.value - 150)
  const nextEnd = Math.min(totalLines.value || endLine.value + 150, endLine.value + 150)
  fetchSlice(activeFile.value, nextStart, nextEnd, searchQ.value)
}

defineExpose({ jumpRef, jumpLandmark })

onMounted(async () => {
  await loadMeta()
  await fetchSlice()
})
</script>

<template>
  <div class="ed-pane">
    <div class="src-head">
      <div class="src-head-row">
        <DouSelect
          :model-value="activeFile"
          :options="fileOptions"
          size="sm"
          style="width: 170px; flex-shrink: 0;"
          @update:model-value="(v) => v && fetchSlice(String(v), 1, 160)"
        />
        <DouSelect
          v-if="activeFile === 'kernel.asc' && landmarkOptions.length"
          :options="landmarkOptions"
          size="sm"
          placeholder="跳转源码地标函数…"
          style="flex: 1 1 160px; min-width: 140px;"
          @update:model-value="onPickLandmark"
        />
        <DouToolbar size="sm" style="flex-shrink: 0;">
          <DouButton size="xs" variant="outline" :disabled="startLine <= 1" @click="fetchSlice(activeFile, Math.max(1, startLine - 300), Math.max(300, startLine - 1))">
            上页
          </DouButton>
          <DouButton size="xs" variant="outline" :disabled="endLine >= totalLines" @click="fetchSlice(activeFile, endLine + 1, Math.min(totalLines, endLine + 300))">
            下页
          </DouButton>
          <DouButton size="xs" variant="outline" :disabled="endLine - startLine >= 1199 || (startLine <= 1 && endLine >= totalLines)" @click="expandContext">
            扩大上下文 (±150 行)
          </DouButton>
          <DouCopyButton :text="sliceCode" size="sm" variant="ghost" />
          <DouButton
            size="xs"
            variant="soft"
            tone="primary"
            @click="emit('askAboutSource', { refText: `${activeFile}:${startLine}-${endLine}`, snippet: sliceCode })"
          >
            <template #leading><DouIcon><SparklesIcon /></DouIcon></template>
            问 AI
          </DouButton>
        </DouToolbar>
      </div>

      <div class="src-head-row">
        <DouInput
          v-model="searchQ"
          size="sm"
          clearable
          placeholder="输入关键词按回车在当前文件检索行号…"
          style="flex: 1; min-width: 0;"
          @keyup.enter="fetchSlice(activeFile, startLine, endLine, searchQ)"
        >
          <template #leading><DouIcon><SearchIcon /></DouIcon></template>
        </DouInput>
      </div>
    </div>

    <div v-if="hits.length" style="display: flex; align-items: center; gap: 6px; padding: 6px 10px; border-bottom: 1px solid var(--dou-color-border-subtle); flex-wrap: wrap;">
      <span class="faint" style="font-size: 11.5px; white-space: nowrap;">命中 {{ hits.length }} 处：</span>
      <DouButton
        v-for="ln in hits.slice(0, 14)"
        :key="ln"
        size="xs"
        variant="outline"
        @click="fetchSlice(activeFile, Math.max(1, ln - 15), ln + 80, searchQ)"
      >
        L{{ ln }}
      </DouButton>
    </div>

    <div class="ed-canvas">
      <DouCodeEditor
        :model-value="sliceCode"
        :language="editorLang"
        :extensions="sourceExtensions"
        readonly
        :line-numbers="false"
        :bordered="false"
        aria-label="课程参考源码只读视图"
      />
    </div>

    <div class="ed-foot">
      <div class="ed-foot-left">
        <span class="mono ed-foot-status">{{ activeFile }} · 第 {{ startLine }} – {{ endLine }} 行 / 共 {{ totalLines }} 行</span>
      </div>
      <div class="ed-foot-right">
        <span v-if="loading">加载中…</span>
        <span v-else class="faint">单窗最多 1200 行 · 复制不含行号</span>
      </div>
    </div>
  </div>
</template>

<style scoped>
.src-head {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 8px 10px;
  border-bottom: 1px solid var(--dou-color-border);
  flex: 0 0 auto;
}
.src-head-row {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
</style>
