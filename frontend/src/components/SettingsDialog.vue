<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { toast } from 'dou-ui'
import { CheckIcon, RefreshIcon } from '@dou-ui/icons'
import type { ReasoningEffort } from '@/types'
import { api } from '@/api'
import { useChatStore } from '@/stores/chatStore'

const open = defineModel<boolean>('open', { default: false })
const emit = defineEmits<{ updated: [] }>()

const chatStore = useChatStore()

const baseUrl = ref('')
const model = ref('')
const apiKey = ref('')
const hasKey = ref(false)
const keyHint = ref('')
const reasoningEffort = ref<ReasoningEffort>('')
const contextWindow = ref(131072)

const modelFilter = ref('')
const showModelList = ref(false)
const statusMsg = ref('')
const statusTone = ref<'neutral' | 'success' | 'danger'>('neutral')
const testing = ref(false)
const saving = ref(false)

const effortOptions = [
  { value: '', label: '模型默认' },
  { value: 'low', label: '低' },
  { value: 'medium', label: '中' },
  { value: 'high', label: '高' },
]

const ctxOptions = [
  { value: 32768, label: '32K' },
  { value: 65536, label: '64K' },
  { value: 131072, label: '128K' },
  { value: 200000, label: '200K' },
]

const filteredModels = computed(() => {
  const q = modelFilter.value.trim().toLowerCase()
  const list = chatStore.availableModels.value
  if (!q) return list
  return list.filter((id) => id.toLowerCase().includes(q))
})

async function load() {
  statusMsg.value = ''
  apiKey.value = ''
  modelFilter.value = ''
  showModelList.value = false
  try {
    const cfg = await api.getConfig()
    baseUrl.value = cfg.base_url || ''
    model.value = cfg.model || ''
    hasKey.value = cfg.has_key
    keyHint.value = cfg.key_hint || ''
    reasoningEffort.value = cfg.reasoning_effort || ''
    contextWindow.value = cfg.context_window && cfg.context_window > 0 ? cfg.context_window : 131072
    if (cfg.has_key && chatStore.availableModels.value.length === 0) {
      await chatStore.fetchModels({ baseUrl: baseUrl.value, silent: true })
    }
  } catch (e) {
    statusTone.value = 'danger'
    statusMsg.value = `读取配置失败：${(e as Error).message}`
  }
}

watch(open, (v) => { if (v) load() })

async function pullModels() {
  statusMsg.value = ''
  const list = await chatStore.fetchModels({ baseUrl: baseUrl.value, apiKey: apiKey.value, silent: true })
  if (list.length > 0) {
    showModelList.value = true
    statusTone.value = 'success'
    statusMsg.value = `已从上游拉取 ${list.length} 个可用模型`
  } else {
    statusTone.value = 'danger'
    statusMsg.value = chatStore.modelsError.value || '未拉取到模型，请确认地址与 API Key'
  }
}

function selectModel(id: string) {
  model.value = id
  showModelList.value = false
  modelFilter.value = ''
}

async function testConn() {
  testing.value = true
  statusMsg.value = ''
  try {
    const res = await api.testConfig({
      base_url: baseUrl.value,
      model: model.value,
      api_key: apiKey.value,
      reasoning_effort: reasoningEffort.value,
    })
    if (res.ok) {
      statusTone.value = 'success'
      statusMsg.value = `连通成功（${res.latency_ms ?? 0}ms）· 模型：${res.model || model.value}`
    } else {
      statusTone.value = 'danger'
      statusMsg.value = `连接失败：${res.error || '未知错误'}`
    }
  } catch (e) {
    statusTone.value = 'danger'
    statusMsg.value = (e as Error).message
  } finally {
    testing.value = false
  }
}

async function save() {
  saving.value = true
  try {
    const cfg = await api.setConfig({
      base_url: baseUrl.value,
      model: model.value,
      api_key: apiKey.value,
      reasoning_effort: reasoningEffort.value,
      context_window: contextWindow.value,
    })
    hasKey.value = cfg.has_key
    keyHint.value = cfg.key_hint || ''
    apiKey.value = ''
    await chatStore.loadConfig(true)
    toast.success('AI 配置已保存')
    emit('updated')
    open.value = false
  } catch (e) {
    statusTone.value = 'danger'
    statusMsg.value = (e as Error).message
  } finally {
    saving.value = false
  }
}

async function clearKey() {
  saving.value = true
  try {
    await api.setConfig({ clear_key: true })
    hasKey.value = false
    keyHint.value = ''
    chatStore.availableModels.value = []
    await chatStore.loadConfig(true)
    toast('已清除保存的 API Key')
    emit('updated')
  } catch (e) {
    statusTone.value = 'danger'
    statusMsg.value = (e as Error).message
  } finally {
    saving.value = false
  }
}
</script>

<template>
  <DouDialog v-model:open="open" title="AI 伴学接口配置" :width="520" centered>
    <div style="display: flex; flex-direction: column; gap: 14px;">
      <div class="cfg-field">
        <label class="cfg-label">OpenAI 兼容接口地址（Base URL）</label>
        <DouInput v-model="baseUrl" placeholder="https://api.deepseek.com" />
      </div>

      <div class="cfg-field">
        <label class="cfg-label">API Key</label>
        <DouInput
          v-model="apiKey"
          type="password"
          show-password
          :placeholder="hasKey ? `已保存 ${keyHint}，留空则沿用原 Key` : 'sk-...'"
        />
        <div class="faint" style="font-size: 11.5px; margin-top: 2px;">
          {{ hasKey ? `当前已配置：${keyHint}（仅存本地 data/config.json，0600 权限）` : '尚未配置 API Key，保存后即时生效，无需重启。' }}
        </div>
      </div>

      <div class="cfg-field">
        <div style="display: flex; align-items: center; justify-content: space-between; gap: 8px;">
          <label class="cfg-label">默认模型（支持从上游拉取或手动输入）</label>
          <DouButton
            size="xs"
            variant="outline"
            :loading="chatStore.loadingModels.value"
            @click="pullModels"
          >
            <template #leading><DouIcon><RefreshIcon /></DouIcon></template>
            拉取可用模型
          </DouButton>
        </div>

        <DouInput
          v-model="model"
          placeholder="点击「拉取可用模型」或手动输入，如 deepseek-chat"
          @focus="chatStore.availableModels.value.length && (showModelList = true)"
        />

        <div v-if="showModelList && chatStore.availableModels.value.length" class="model-dropdown">
          <div style="padding: 6px; border-bottom: 1px solid var(--dou-color-border-subtle); display: flex; gap: 6px;">
            <DouInput v-model="modelFilter" size="sm" clearable placeholder="搜索筛选模型…" style="flex: 1;" />
            <DouButton size="xs" variant="ghost" @click="showModelList = false">收起</DouButton>
          </div>
          <div class="model-dropdown-list">
            <button
              v-for="id in filteredModels"
              :key="id"
              type="button"
              class="model-opt"
              :class="{ 'is-active': id === model }"
              @click="selectModel(id)"
            >
              <span class="mono" style="font-size: 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">{{ id }}</span>
              <DouIcon v-if="id === model" style="flex-shrink: 0; color: var(--dou-color-primary);"><CheckIcon /></DouIcon>
            </button>
            <div v-if="!filteredModels.length" class="faint" style="padding: 10px; font-size: 12px; text-align: center;">
              无匹配模型，可直接保留手动输入值
            </div>
          </div>
        </div>
      </div>

      <div class="cfg-field">
        <label class="cfg-label">默认思考强度（reasoning_effort，推理模型生效）</label>
        <DouSegmentedControl v-model="reasoningEffort" :options="effortOptions" size="sm" block />
      </div>

      <div class="cfg-field">
        <label class="cfg-label">上下文窗口预算</label>
        <DouSegmentedControl v-model="contextWindow" :options="ctxOptions" size="sm" block />
      </div>

      <DouAlert v-if="statusMsg" :tone="statusTone === 'success' ? 'success' : statusTone === 'danger' ? 'danger' : 'primary'" :title="statusMsg" show-icon />
    </div>

    <template #footer>
      <div style="display: flex; justify-content: space-between; width: 100%; align-items: center;">
        <DouButton v-if="hasKey" variant="ghost" tone="danger" size="sm" :disabled="saving" @click="clearKey">清除 Key</DouButton>
        <span v-else />
        <div style="display: flex; gap: 8px;">
          <DouButton variant="outline" :loading="testing" @click="testConn">测试连通</DouButton>
          <DouButton variant="solid" :loading="saving" @click="save">保存生效</DouButton>
        </div>
      </div>
    </template>
  </DouDialog>
</template>

<style scoped>
.cfg-field {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.cfg-label {
  font-size: 12.5px;
  font-weight: var(--dou-font-weight-medium);
  color: var(--dou-color-text-secondary);
}
.model-dropdown {
  border: 1px solid var(--dou-color-border);
  border-radius: var(--dou-radius-control);
  background-color: var(--dou-color-bg-surface);
  overflow: hidden;
}
.model-dropdown-list {
  max-height: 190px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  padding: 4px;
  gap: 1px;
}
.model-opt {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  width: 100%;
  border: 0;
  background: transparent;
  color: var(--dou-color-text);
  padding: 6px 8px;
  border-radius: 6px;
  cursor: pointer;
  text-align: left;
}
.model-opt:hover {
  background-color: color-mix(in oklab, var(--dou-color-text) 6%, transparent);
}
.model-opt.is-active {
  background-color: color-mix(in oklab, var(--dou-color-primary) 12%, transparent);
  color: var(--dou-color-primary);
}
</style>
