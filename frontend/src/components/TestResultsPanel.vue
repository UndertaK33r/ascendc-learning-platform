<script setup lang="ts">
import { computed } from 'vue'
import type { ExerciseCase, RunResult } from '@/types'
import { CheckCircleIcon, SparklesIcon, XCircleIcon } from '@dou-ui/icons'

const props = defineProps<{
  runResult: RunResult | null
  prevPassCount: number | null
  cases?: ExerciseCase[]
}>()

const emit = defineEmits<{
  askAiOnError: []
}>()

const passCount = computed(() => (props.runResult?.tests || []).filter((t) => t.pass).length)
const totalTests = computed(() => (props.runResult?.tests || []).length)
const passDelta = computed(() => {
  if (props.prevPassCount === null || !props.runResult || !totalTests.value) return null
  return passCount.value - props.prevPassCount
})

function findCaseInput(name: string, index: number): string {
  const list = props.cases || []
  const byName = list.find((c) => c.name === name)
  if (byName?.input) return byName.input
  return list[index]?.input || ''
}
</script>

<template>
  <div style="height: 100%; overflow-y: auto; padding: 14px;">
    <div v-if="!runResult">
      <div v-if="cases?.length" style="display: flex; flex-direction: column; gap: 10px;">
        <div style="display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;">
          <div style="display: flex; align-items: center; gap: 8px;">
            <span style="font-size: 13px; font-weight: 600;">本课测试输入用例</span>
            <DouTag size="sm" variant="outline">共 {{ cases.length }} 项</DouTag>
          </div>
          <span class="faint" style="font-size: 12px;">仅展示输入概要 · 按 ⌘↵ 运行验证</span>
        </div>

        <div class="case-list">
          <div v-for="(c, idx) in cases" :key="`${idx}-${c.name}`" class="case-row">
            <span class="mono faint case-idx">#{{ idx + 1 }}</span>
            <div class="case-body">
              <div class="case-name">{{ c.name }}</div>
              <div v-if="c.input" class="mono case-input">{{ c.input }}</div>
            </div>
            <DouTag size="sm" tone="neutral">待运行</DouTag>
          </div>
        </div>
      </div>

      <div v-else style="padding: 20px 0;">
        <DouEmpty size="sm" title="尚未运行测试" description="按 ⌘↵ 或点击「运行测试」，在隔离容器沙箱中验证你的实现。" />
      </div>
    </div>

    <div v-else style="display: flex; flex-direction: column; gap: 12px;">
      <DouResult
        v-if="runResult.ok && totalTests > 0 && passCount === totalTests"
        status="success"
        :title="`全部通过 (${passCount}/${totalTests})`"
        :description="`耗时 ${(runResult.duration_ms / 1000).toFixed(2)}s · 恭喜攻克本课编码挑战`"
      />

      <DouAlert
        v-else-if="runResult.error"
        tone="danger"
        :title="runResult.timed_out ? '沙箱运行超时' : '执行异常'"
        show-icon
      >
        <div style="display: flex; justify-content: space-between; align-items: center; gap: 10px;">
          <span>{{ runResult.error }}</span>
          <DouButton size="xs" variant="outline" @click="emit('askAiOnError')">
            <template #leading><DouIcon><SparklesIcon /></DouIcon></template>
            AI 诊断报错
          </DouButton>
        </div>
      </DouAlert>

      <div v-else-if="totalTests > 0" style="display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;">
        <div style="display: flex; align-items: center; gap: 8px;">
          <DouTag :tone="passCount === totalTests ? 'success' : 'warning'">
            通过 {{ passCount }} / {{ totalTests }}
          </DouTag>
          <DouTag v-if="passDelta !== null && passDelta !== 0" :tone="passDelta > 0 ? 'success' : 'danger'">
            {{ passDelta > 0 ? `+${passDelta}` : passDelta }} 项
          </DouTag>
          <span class="mono faint" style="font-size: 12px;">{{ (runResult.duration_ms / 1000).toFixed(2) }}s</span>
        </div>
        <DouButton size="xs" variant="outline" @click="emit('askAiOnError')">
          <template #leading><DouIcon><SparklesIcon /></DouIcon></template>
          带报错问 AI
        </DouButton>
      </div>

      <div v-if="runResult.tests?.length" class="case-list">
        <div v-for="(t, idx) in runResult.tests" :key="`${idx}-${t.name}`" class="case-row" :class="t.pass ? 'is-pass' : 'is-fail'">
          <DouIcon class="case-status-ico">
            <CheckCircleIcon v-if="t.pass" style="color: var(--dou-color-success-text)" />
            <XCircleIcon v-else style="color: var(--dou-color-danger-text)" />
          </DouIcon>
          <div class="case-body">
            <div class="case-name">{{ t.name }}</div>
            <div v-if="findCaseInput(t.name, idx)" class="mono case-input">
              输入：{{ findCaseInput(t.name, idx) }}
            </div>
            <pre v-if="t.detail" class="console-pre" style="margin-top: 6px; font-size: 11.5px;">{{ t.detail }}</pre>
          </div>
          <DouTag size="sm" :tone="t.pass ? 'success' : 'danger'">{{ t.pass ? 'PASS' : 'FAIL' }}</DouTag>
        </div>
      </div>

      <DouEmpty
        v-else-if="!runResult.error"
        size="sm"
        :title="runResult.ok ? '执行完成（无单测项）' : '编译或执行失败'"
        description="切换到「标准输出」面板查看完整 stdout / stderr 诊断日志。"
      />
    </div>
  </div>
</template>

<style scoped>
.case-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.case-row {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  padding: 9px 12px;
  border: 1px solid var(--dou-color-border);
  border-radius: var(--dou-radius-control);
  background-color: var(--dou-color-bg-canvas);
}
.case-row.is-fail {
  border-color: color-mix(in oklab, var(--dou-color-danger) 35%, var(--dou-color-border));
  background-color: color-mix(in oklab, var(--dou-color-danger-soft) 55%, var(--dou-color-bg-surface));
}
.case-idx {
  font-size: 11.5px;
  min-width: 24px;
  padding-top: 2px;
  flex-shrink: 0;
}
.case-status-ico {
  margin-top: 2px;
  flex-shrink: 0;
}
.case-body {
  flex: 1 1 auto;
  min-width: 0;
}
.case-name {
  font-size: 13px;
  font-weight: 500;
  color: var(--dou-color-text);
  line-height: 1.45;
  overflow-wrap: break-word;
}
.case-input {
  margin-top: 4px;
  font-size: 11.5px;
  line-height: 1.45;
  color: var(--dou-color-text-secondary);
  background-color: var(--dou-color-bg-surface);
  border: 1px solid var(--dou-color-border-subtle);
  border-radius: 5px;
  padding: 3px 7px;
  overflow-wrap: break-word;
  word-break: break-all;
}
</style>
