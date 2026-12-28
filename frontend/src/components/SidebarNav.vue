<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type { MenuKey, MenuOption } from 'dou-ui'
import type { HealthStatus, LessonProgress, LessonStub } from '@/types'
import { CATEGORY_ORDER } from '@/data/templates'
import {
  BookOpenIcon,
  CheckCircleIcon,
  CompassIcon,
  CpuIcon,
  PanelLeftCloseIcon,
  SearchIcon,
  SettingsIcon,
} from '@dou-ui/icons'

const collapsed = defineModel<boolean>('collapsed', { default: false })

const props = defineProps<{
  lessons: LessonStub[]
  progress: Record<string, LessonProgress>
  activeLessonId: string
  health: HealthStatus | null
}>()

const emit = defineEmits<{
  selectLesson: [id: string]
  openDashboard: []
  openSettings: []
  refreshHealth: []
}>()

const searchQuery = ref('')
const expandedCats = ref<MenuKey[]>([])
const searchInputRef = ref<{ focus?: () => void } | null>(null)

defineExpose({
  focusSearch() {
    searchInputRef.value?.focus?.()
  },
})

const overallStats = computed(() => {
  const total = props.lessons.length
  const done = props.lessons.filter((l) => props.progress[l.id]?.status === 'done').length
  const pct = total ? Math.round((done / total) * 100) : 0
  return { total, done, pct }
})

const menuItems = computed<MenuOption[]>(() => {
  const q = searchQuery.value.trim().toLowerCase()
  const filtered = q
    ? props.lessons.filter(
        (l) =>
          l.title.toLowerCase().includes(q) ||
          l.id.toLowerCase().includes(q) ||
          (l.category || '').toLowerCase().includes(q) ||
          (l.tags || []).some((t) => t.toLowerCase().includes(q)),
      )
    : props.lessons

  const map = new Map<string, LessonStub[]>()
  for (const l of filtered) {
    const cat = l.category || '未分类'
    if (!map.has(cat)) map.set(cat, [])
    map.get(cat)!.push(l)
  }

  const orderedCats = [...map.keys()].sort((a, b) => {
    const ia = CATEGORY_ORDER.indexOf(a)
    const ib = CATEGORY_ORDER.indexOf(b)
    if (ia !== -1 && ib !== -1) return ia - ib
    if (ia !== -1) return -1
    if (ib !== -1) return 1
    return a.localeCompare(b, 'zh-CN')
  })

  return orderedCats.map((cat) => {
    const items = map.get(cat)!.slice().sort((a, b) => a.order - b.order)
    const done = items.filter((l) => props.progress[l.id]?.status === 'done').length
    return {
      key: `cat:${cat}`,
      label: `${cat} (${done}/${items.length})`,
      children: items.map((l) => ({
        key: l.id,
        label: l.title,
        icon:
          props.progress[l.id]?.status === 'done'
            ? CheckCircleIcon
            : l.exercise || l.has_exercise
              ? CpuIcon
              : BookOpenIcon,
      })),
    }
  })
})

watch(
  [() => props.activeLessonId, () => searchQuery.value, () => props.lessons.length],
  () => {
    if (searchQuery.value.trim()) {
      expandedCats.value = menuItems.value
        .filter((o): o is Extract<MenuOption, { key: MenuKey }> => 'key' in o)
        .map((o) => o.key)
      return
    }
    const active = props.lessons.find((l) => l.id === props.activeLessonId)
    if (active) {
      const catKey = `cat:${active.category || '未分类'}`
      if (!expandedCats.value.includes(catKey)) {
        expandedCats.value = [...expandedCats.value, catKey]
      }
    }
  },
  { immediate: true },
)

function onMenuSelect(key: MenuKey) {
  const s = String(key)
  if (!s.startsWith('cat:')) emit('selectLesson', s)
}

const sandboxTone = computed<'success' | 'neutral' | 'danger'>(() => {
  if (!props.health) return 'neutral'
  if (props.health.sandbox === 'ok') return 'success'
  if (props.health.sandbox === 'disabled') return 'neutral'
  return 'danger'
})

const sandboxText = computed(() => {
  if (!props.health) return '检测中…'
  if (props.health.sandbox === 'ok') return '判题沙箱就绪'
  if (props.health.sandbox === 'disabled') return '只读模式'
  return '沙箱离线'
})
</script>

<template>
  <DouLayoutAside v-model:collapsed="collapsed" :width="284" :collapsed-width="0" bordered class="lp-aside">
    <div class="lp-aside-inner">
      <div class="lp-aside-top">
        <button type="button" class="lp-brand-btn" title="打开学习成长概览" @click="emit('openDashboard')">
          <span class="lp-brand-badge">LP</span>
          <div style="display: flex; flex-direction: column; text-align: left; line-height: 1.2;">
            <span style="font-size: 13px; font-weight: 600;">系统实训平台</span>
            <span class="faint" style="font-size: 11px;">交互式学习与代码实战</span>
          </div>
        </button>

        <DouTooltip content="收起侧栏">
          <DouButton variant="ghost" size="xs" aria-label="收起侧栏" @click="collapsed = true">
            <DouIcon><PanelLeftCloseIcon /></DouIcon>
          </DouButton>
        </DouTooltip>
      </div>

      <div class="lp-aside-meta">
        <div style="display: flex; align-items: center; justify-content: space-between; font-size: 12px;">
          <span class="muted">学习进度 <strong class="mono" style="color: var(--dou-color-text);">{{ overallStats.done }}/{{ overallStats.total }}</strong></span>
          <DouButton variant="ghost" size="xs" @click="emit('openDashboard')">
            <template #leading><DouIcon><CompassIcon /></DouIcon></template>
            概览
          </DouButton>
        </div>
        <DouProgress :value="overallStats.pct" :tone="overallStats.pct === 100 ? 'success' : 'primary'" size="sm" />
        <DouInput ref="searchInputRef" v-model="searchQuery" size="sm" clearable placeholder="过滤课程或标签（/）">
          <template #leading><DouIcon><SearchIcon /></DouIcon></template>
        </DouInput>
      </div>

      <div class="lp-aside-menu">
        <DouMenu
          v-if="menuItems.length"
          :items="menuItems"
          :model-value="activeLessonId"
          v-model:expanded="expandedCats"
          @select="onMenuSelect"
        >
          <template #label="{ item }">
            <span class="lp-menu-label-text" :title="item.label">
              <DouHighlight v-if="searchQuery.trim()" :text="item.label" :keywords="searchQuery.trim()" />
              <template v-else>{{ item.label }}</template>
            </span>
          </template>
        </DouMenu>
        <DouEmpty v-else size="sm" title="没有匹配的课程" description="清空过滤词或按 ⌘K 全局搜索" />
      </div>

      <div class="lp-aside-footer">
        <DouButton variant="ghost" size="xs" title="点击重新检测判题沙箱状态" @click="emit('refreshHealth')">
          <template #leading>
            <DouStatusDot :tone="sandboxTone" :ripple="sandboxTone === 'success'" size="sm" />
          </template>
          <span>{{ sandboxText }}</span>
        </DouButton>

        <div style="display: flex; align-items: center; gap: 4px;">
          <DouTag size="sm" :tone="health?.ai ? 'success' : 'neutral'" style="cursor: pointer;" @click="emit('openSettings')">
            {{ health?.ai ? 'AI 就绪' : 'AI 未配' }}
          </DouTag>
          <DouTooltip content="配置 AI 接口">
            <DouButton variant="ghost" size="xs" aria-label="设置" @click="emit('openSettings')">
              <DouIcon><SettingsIcon /></DouIcon>
            </DouButton>
          </DouTooltip>
        </div>
      </div>
    </div>
  </DouLayoutAside>
</template>
