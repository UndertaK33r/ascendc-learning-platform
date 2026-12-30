<script setup lang="ts">
import { onBeforeUnmount, ref } from 'vue'
import ChatWorkspace from './ChatWorkspace.vue'

const open = defineModel<boolean>('open', { default: false })
const docked = defineModel<boolean>('docked', { default: true })
const width = defineModel<number>('width', { default: 440 })

const emit = defineEmits<{ openFullPage: [] }>()

const resizing = ref(false)
let startX = 0
let startW = 440

function expandToPage() {
  open.value = false
  emit('openFullPage')
}

function startResize(e: PointerEvent) {
  e.preventDefault()
  resizing.value = true
  startX = e.clientX
  startW = width.value
  window.addEventListener('pointermove', onResizeMove)
  window.addEventListener('pointerup', stopResize)
}

function onResizeMove(e: PointerEvent) {
  if (!resizing.value) return
  const next = startW + (startX - e.clientX)
  width.value = Math.min(760, Math.max(360, Math.round(next)))
}

function stopResize() {
  resizing.value = false
  window.removeEventListener('pointermove', onResizeMove)
  window.removeEventListener('pointerup', stopResize)
}

onBeforeUnmount(stopResize)
</script>

<template>
  <!-- Docked side-by-side right workbench pane (does not cover editor/lesson) -->
  <aside
    v-if="open && docked"
    class="ai-dock-pane"
    :class="{ 'is-resizing': resizing }"
    :style="{ width: `${width}px`, flexBasis: `${width}px` }"
  >
    <div
      class="ai-resize-handle"
      title="拖拽调整 AI 面板宽度"
      @pointerdown="startResize"
    />
    <div class="ai-dock-card">
      <ChatWorkspace
        mode="drawer"
        :docked="true"
        @open-full-page="expandToPage"
        @toggle-dock="docked = false"
        @close="open = false"
      />
    </div>
  </aside>

  <!-- Floating overlay fallback on narrow viewports or when user undocks -->
  <DouDrawer
    v-else-if="open && !docked"
    v-model:open="open"
    placement="right"
    :show-header="false"
    :size="Math.min(Math.max(width, 380), 640)"
  >
    <ChatWorkspace
      mode="drawer"
      :docked="false"
      @open-full-page="expandToPage"
      @toggle-dock="docked = true"
      @close="open = false"
    />
  </DouDrawer>
</template>

<style scoped>
.ai-dock-pane {
  position: relative;
  flex-shrink: 0;
  height: 100%;
  padding: 10px 12px 12px 0;
  background-color: var(--dou-color-bg-canvas);
  display: flex;
  flex-direction: column;
  min-width: 0;
}
.ai-dock-pane.is-resizing {
  user-select: none;
}
.ai-resize-handle {
  position: absolute;
  left: -4px;
  top: 12px;
  bottom: 12px;
  width: 8px;
  cursor: col-resize;
  z-index: 10;
  border-radius: 4px;
  transition: background-color 120ms ease;
}
.ai-resize-handle:hover,
.ai-dock-pane.is-resizing .ai-resize-handle {
  background-color: color-mix(in oklab, var(--dou-color-primary) 35%, transparent);
}
.ai-dock-card {
  flex: 1 1 auto;
  min-height: 0;
  display: flex;
  flex-direction: column;
  border: 1px solid var(--dou-color-border);
  border-radius: var(--dou-radius-container);
  background-color: var(--dou-color-bg-surface);
  overflow: hidden;
}
</style>
