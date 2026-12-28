<script setup lang="ts">
import ChatWorkspace from './ChatWorkspace.vue'

const open = defineModel<boolean>('open', { default: false })
const emit = defineEmits<{ openFullPage: [] }>()

function expandToPage() {
  open.value = false
  emit('openFullPage')
}
</script>

<template>
  <DouDrawer v-model:open="open" placement="right" title="AI 伴学快捷抽屉" :size="540">
    <ChatWorkspace mode="drawer" @open-full-page="expandToPage" />
  </DouDrawer>
</template>
