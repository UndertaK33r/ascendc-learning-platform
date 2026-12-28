import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { fileURLToPath, URL } from 'node:url'

export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  build: {
    outDir: '../web/dist',
    emptyOutDir: true,
    target: 'es2022',
  },
  server: {
    port: 5179,
    proxy: {
      '/api': 'http://127.0.0.1:8789',
      '/media': 'http://127.0.0.1:8789',
    },
  },
})
