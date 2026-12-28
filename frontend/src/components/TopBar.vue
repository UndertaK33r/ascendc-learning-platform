<script setup lang="ts">
import type { LearnLayout, ThemeMode, WorkMode } from '@/types'
import { themeLabel } from '@/themes'
import {
  BookOpenIcon,
  CodeIcon,
  LayoutColumnsIcon,
  MoonIcon,
  PanelLeftOpenIcon,
  SearchIcon,
  SparklesIcon,
  SunIcon,
} from '@dou-ui/icons'

defineProps<{
  sidebarCollapsed: boolean
  workMode: WorkMode
  learnLayout: LearnLayout
  lessonTitle: string
  theme: ThemeMode
  readingProgress: number
  aiDrawerOpen: boolean
  hasExercise: boolean
}>()

const emit = defineEmits<{
  expandSidebar: []
  'update:workMode': [mode: WorkMode]
  'update:learnLayout': [layout: LearnLayout]
  openCommand: []
  cycleTheme: []
  toggleAiDrawer: []
}>()

const workModeOptions = [
  { value: 'learn', label: '课程学习' },
  { value: 'lab', label: '910B 实验室' },
  { value: 'chat', label: 'AI 伴学' },
  { value: 'zen', label: '纯净编码' },
]

function onLayoutMenu(val: string | number | undefined) {
  const s = String(val || '')
  if (s === 'split' || s === 'read' || s === 'code') {
    emit('update:learnLayout', s)
  }
}
</script>

<template>
  <DouLayoutHeader :height="52" bordered class="lp-header">
    <div class="lp-header-left">
      <DouTooltip v-if="sidebarCollapsed" content="展开课程目录">
        <DouButton variant="ghost" size="sm" aria-label="展开课程目录" style="flex-shrink: 0;" @click="emit('expandSidebar')">
          <DouIcon><PanelLeftOpenIcon /></DouIcon>
        </DouButton>
      </DouTooltip>

      <DouSegmentedControl
        :model-value="workMode"
        :options="workModeOptions"
        size="sm"
        style="flex-shrink: 0;"
        @update:model-value="(v) => emit('update:workMode', v as WorkMode)"
      />

      <DouDivider direction="vertical" style="height: 18px; flex-shrink: 0;" />

      <h1 class="lp-header-title" :title="lessonTitle">
        {{
          workMode === 'lab'
            ? 'Ascend 910B 算子仿真实验室'
            : workMode === 'chat'
              ? 'AI 伴学工作台 · 多轮流式助教'
              : lessonTitle
        }}
      </h1>
    </div>

    <div class="lp-header-right">
      <DouButton variant="outline" size="sm" @click="emit('openCommand')">
        <template #leading><DouIcon><SearchIcon /></DouIcon></template>
        <span class="muted">快速跳转</span>
        <template #trailing><DouKbd size="sm">⌘K</DouKbd></template>
      </DouButton>

      <DouDropdown v-if="workMode === 'learn' && hasExercise" placement="bottom-end" @select="onLayoutMenu">
        <DouButton variant="outline" size="sm">
          <template #leading><DouIcon><LayoutColumnsIcon /></DouIcon></template>
          <span>{{ learnLayout === 'read' ? '专注讲义' : learnLayout === 'code' ? '专注编码' : '经典分屏' }}</span>
        </DouButton>
        <template #menu>
          <DouDropdownItem value="split">
            <template #prefix><DouIcon><LayoutColumnsIcon /></DouIcon></template>
            经典分屏（讲义 + 代码 + 诊断）
          </DouDropdownItem>
          <DouDropdownItem value="read">
            <template #prefix><DouIcon><BookOpenIcon /></DouIcon></template>
            专注讲义阅读
          </DouDropdownItem>
          <DouDropdownItem value="code">
            <template #prefix><DouIcon><CodeIcon /></DouIcon></template>
            专注编码与运行
          </DouDropdownItem>
        </template>
      </DouDropdown>

      <DouTooltip :content="`主题：${themeLabel(theme)}（点击循环切换）`">
        <DouButton variant="ghost" size="sm" aria-label="切换主题" @click="emit('cycleTheme')">
          <DouIcon>
            <SunIcon v-if="theme === 'light'" />
            <BookOpenIcon v-else-if="theme === 'sepia'" />
            <MoonIcon v-else />
          </DouIcon>
        </DouButton>
      </DouTooltip>

      <DouButton
        v-if="workMode !== 'chat'"
        :variant="aiDrawerOpen ? 'solid' : 'outline'"
        :tone="aiDrawerOpen ? 'primary' : 'neutral'"
        size="sm"
        @click="emit('toggleAiDrawer')"
      >
        <template #leading><DouIcon><SparklesIcon /></DouIcon></template>
        <span>AI 助教</span>
      </DouButton>
    </div>

    <div v-if="workMode === 'learn'" class="lp-progress-track">
      <div class="lp-progress-bar" :style="{ transform: `scaleX(${readingProgress / 100})` }" />
    </div>
  </DouLayoutHeader>
</template>
