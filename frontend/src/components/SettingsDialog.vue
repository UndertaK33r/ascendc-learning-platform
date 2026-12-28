<script setup lang="ts">
import { ref, watch } from 'vue'
import { toast } from 'dou-ui'
import { api } from '@/api'

const open = defineModel<boolean>('open', { default: false })
const emit = defineEmits<{ updated: [] }>()

const baseUrl = ref('')
const model = ref('')
const apiKey = ref('')
const hasKey = ref(false)
const keyHint = ref('')
const statusMsg = ref('')
const statusTone = ref<'neutral' | 'success' | 'danger'>('neutral')
const testing = ref(false)
const saving = ref(false)

async function load() {
  statusMsg.value = ''
  apiKey.value = ''
  try {
    const cfg = await api.getConfig()
    baseUrl.value = cfg.base_url || ''
    model.value = cfg.model || ''
    hasKey.value = cfg.has_key
    keyHint.value = cfg.key_hint || ''
  } catch (e) {
    statusTone.value = 'danger'
    statusMsg.value = `读取配置失败：${(e as Error).message}`
  }
}

watch(open, (v) => { if (v) load() })

async function testConn() {
  testing.value = true
  statusMsg.value = ''
  try {
    const res = await api.testConfig({ base_url: baseUrl.value, model: model.value, api_key: apiKey.value })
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
    const cfg = await api.setConfig({ base_url: baseUrl.value, model: model.value, api_key: apiKey.value })
    hasKey.value = cfg.has_key
    keyHint.value = cfg.key_hint || ''
    apiKey.value = ''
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
  <DouDialog v-model:open="open" title="AI 伴学接口配置" :width="480" centered>
    <div style="display: flex; flex-direction: column; gap: 14px;">
      <div class="cfg-field">
        <label class="cfg-label">OpenAI 兼容接口地址（Base URL）</label>
        <DouInput v-model="baseUrl" placeholder="https://api.deepseek.com" />
      </div>
      <div class="cfg-field">
        <label class="cfg-label">模型名称（Model）</label>
        <DouInput v-model="model" placeholder="deepseek-chat / deepseek-reasoner" />
      </div>
      <div class="cfg-field">
        <label class="cfg-label">API Key</label>
        <DouInput
          v-model="apiKey"
          type="password"
          show-password
          :placeholder="hasKey ? `已保存 ${keyHint}，留空则沿用原 Key` : 'sk-...'"
        />
        <div class="faint" style="font-size: 12px; margin-top: 4px;">
          {{ hasKey ? `当前已配置：${keyHint}（服务端仅存本地 data/config.json，0600 权限）` : '尚未配置 API Key，保存后即时生效，无需重启。' }}
        </div>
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
</style>
