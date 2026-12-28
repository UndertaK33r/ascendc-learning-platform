<script setup lang="ts">
import { computed } from 'vue'
import type { CommandItem } from 'dou-ui'
import type { LabTemplate, LearnLayout, LessonProgress, LessonStub, SourceLandmark, ThemeMode, WorkMode } from '@/types'
import { themeLabel } from '@/themes'
import {
  BookOpenIcon,
  CheckCircleIcon,
  CompassIcon,
  CpuIcon,
  FileCodeIcon,
  FlaskIcon,
  LayoutColumnsIcon,
  MaximizeIcon,
  MoonIcon,
  SettingsIcon,
  SparklesIcon,
  SunIcon,
} from '@dou-ui/icons'

const open = defineModel<boolean>('open', { default: false })

const props = defineProps<{
  lessons: LessonStub[]
  progress: Record<string, LessonProgress>
  labTemplates: LabTemplate[]
  landmarks: SourceLandmark[]
  theme: ThemeMode
}>()

const emit = defineEmits<{
  selectLesson: [id: string]
  selectLabTemplate: [id: string]
  jumpLandmark: [landmark: SourceLandmark]
  setWorkMode: [mode: WorkMode]
  setLearnLayout: [layout: LearnLayout]
  cycleTheme: []
  openDashboard: []
  openSettings: []
  toggleAiDrawer: []
}>()

const items = computed<CommandItem[]>(() => {
  const list: CommandItem[] = [
    {
      value: 'action:learn',
      label: '切换到课程学习工作台',
      group: '工作台与视图',
      description: '讲义、代码编辑与运行诊断分屏工作台',
      icon: BookOpenIcon,
      keywords: ['learn', 'course', 'split'],
    },
    {
      value: 'action:lab',
      label: '切换到 Ascend 910B 算子仿真实验室',
      group: '工作台与视图',
      description: 'C++17 / Ascend C 仿真与硬件通路遥测',
      icon: FlaskIcon,
      keywords: ['lab', '910b', 'sim', 'npu'],
    },
    {
      value: 'action:chat',
      label: '打开独立全屏 AI 伴学工作台',
      group: '工作台与视图',
      description: '双栏会话历史 + 上下文用量表 + 流式回答',
      icon: SparklesIcon,
      keywords: ['ai', 'chat', 'tutor', 'deepseek'],
    },
    {
      value: 'action:zen',
      label: '进入纯净编码全屏模式',
      group: '工作台与视图',
      description: '零干扰专注代码画布',
      icon: MaximizeIcon,
      shortcut: 'mod+shift+z',
      keywords: ['zen', 'focus', 'pure'],
    },
    {
      value: 'action:dashboard',
      label: '打开学习成长概览与打卡热力图',
      group: '工作台与视图',
      icon: CompassIcon,
      keywords: ['dashboard', 'progress', 'heatmap'],
    },
    {
      value: 'preset:split',
      label: '布局：经典分屏（讲义 + 代码 + 结果）',
      group: '工作台布局',
      icon: LayoutColumnsIcon,
      shortcut: 'mod+shift+1',
    },
    {
      value: 'preset:read',
      label: '布局：专注讲义阅读',
      group: '工作台布局',
      icon: BookOpenIcon,
      shortcut: 'mod+shift+2',
    },
    {
      value: 'preset:code',
      label: '布局：专注编码与运行诊断',
      group: '工作台布局',
      icon: CpuIcon,
      shortcut: 'mod+shift+3',
    },
    {
      value: 'action:theme',
      label: `切换外观主题（当前：${themeLabel(props.theme)}）`,
      group: '系统设置',
      icon: props.theme === 'dark' ? MoonIcon : SunIcon,
      keywords: ['theme', 'light', 'dark', 'sepia'],
    },
    {
      value: 'action:settings',
      label: '配置 AI 接口与 API Key',
      group: '系统设置',
      icon: SettingsIcon,
      keywords: ['settings', 'config', 'api', 'key'],
    },
  ]

  for (const l of props.lessons) {
    const done = props.progress[l.id]?.status === 'done'
    list.push({
      value: `lesson:${l.id}`,
      label: l.title,
      group: '课程直达',
      description: `${l.category || '课程'}${done ? ' · 已学完' : ''}`,
      icon: done ? CheckCircleIcon : BookOpenIcon,
      keywords: [l.id, ...(l.tags || [])],
    })
  }

  for (const t of props.labTemplates) {
    list.push({
      value: `lab:${t.id}`,
      label: t.title,
      group: '910B 实验室模板',
      description: `${t.category} · ${t.level}`,
      icon: FlaskIcon,
      keywords: [t.id, ...(t.tags || [])],
    })
  }

  for (const lm of props.landmarks) {
    list.push({
      value: `landmark:${lm.start}:${lm.end}`,
      label: lm.title,
      group: '课程参考源码地标',
      description: `第 ${lm.start} – ${lm.end} 行`,
      icon: FileCodeIcon,
      keywords: ['kernel.asc', 'source', 'reference'],
    })
  }

  return list
})

function labelParts(label: string, indices: number[]) {
  if (!indices.length) return [{ text: label, match: false }]
  const set = new Set(indices)
  const out: Array<{ text: string; match: boolean }> = []
  for (let i = 0; i < label.length; i++) {
    const match = set.has(i)
    const last = out[out.length - 1]
    if (last && last.match === match) last.text += label[i]!
    else out.push({ text: label[i]!, match })
  }
  return out
}

function onSelect(item: CommandItem) {
  const s = String(item.value)
  if (s === 'action:learn') emit('setWorkMode', 'learn')
  else if (s === 'action:lab') emit('setWorkMode', 'lab')
  else if (s === 'action:chat') emit('setWorkMode', 'chat')
  else if (s === 'action:zen') emit('setWorkMode', 'zen')
  else if (s === 'action:dashboard') emit('openDashboard')
  else if (s === 'action:theme') emit('cycleTheme')
  else if (s === 'action:settings') emit('openSettings')
  else if (s.startsWith('preset:')) emit('setLearnLayout', s.slice(7) as LearnLayout)
  else if (s.startsWith('lesson:')) emit('selectLesson', s.slice(7))
  else if (s.startsWith('lab:')) emit('selectLabTemplate', s.slice(4))
  else if (s.startsWith('landmark:')) {
    const [, st, ed] = s.split(':')
    const hit = props.landmarks.find((l) => l.start === Number(st) && l.end === Number(ed))
    if (hit) emit('jumpLandmark', hit)
  }
}
</script>

<template>
  <DouCommandDialog
    v-model:open="open"
    :items="items"
    hotkey="mod+k"
    :width="580"
    placeholder="搜索课程、实验室模板、参考源码地标或切换视图…"
    empty-text="没有找到匹配的课程或命令"
    @select="onSelect"
  >
    <template #item="{ item, indices }">
      <DouIcon v-if="item.icon" class="muted" style="flex: 0 0 auto; margin-right: 6px;">
        <component :is="item.icon" />
      </DouIcon>
      <span class="dou-command__label">
        <template v-for="(part, at) in labelParts(item.label, indices)" :key="at">
          <mark v-if="part.match" class="dou-command__match">{{ part.text }}</mark>
          <template v-else>{{ part.text }}</template>
        </template>
      </span>
      <span v-if="item.description" class="dou-command__description">
        {{ item.description }}
      </span>
      <DouKbd
        v-if="item.shortcut"
        class="dou-command__shortcut"
        size="sm"
        :keys="item.shortcut"
      />
    </template>
  </DouCommandDialog>
</template>
