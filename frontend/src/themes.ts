import { defineTheme, light, themeToCss } from '@dou-ui/theme'
import type { ThemeMode } from './types'

/**
 * 护眼暖纸主题（基于官方 @dou-ui/theme 的 defineTheme 生成，完整保留 WCAG AA 对比度与同心层次）
 */
export const sepia = defineTheme(light, {
  color: {
    neutral: { DEFAULT: '#26211c', on: '#faf6ee', text: '#26211c', soft: '#e8e0d2' },
    primary: { DEFAULT: '#325a78', on: '#faf6ee', text: '#2c506b', soft: '#e8eef2' },
    success: { DEFAULT: '#2e6f51', on: '#faf6ee', text: '#2a664a', soft: '#e8f0eb' },
    warning: { DEFAULT: '#8c5e18', on: '#faf6ee', text: '#805514', soft: '#f2eadb' },
    danger: { DEFAULT: '#a63e3a', on: '#faf6ee', text: '#9e3a36', soft: '#f4e6e4' },
    bg: {
      canvas: '#f4efe6',
      surface: '#faf6ee',
      muted: '#ebe4d6',
    },
    text: {
      DEFAULT: '#241f1a',
      secondary: '#5c5347',
      tertiary: '#786e60',
      disabled: '#b3a99b',
    },
    border: {
      subtle: '#e6dfd2',
      DEFAULT: '#dbd2c3',
      strong: '#c4b8a5',
    },
    focus: '#4f7696',
  },
})

const THEME_STORAGE_KEY = 'lp.dou.theme'
let sepiaInjected = false

function ensureSepiaStyle() {
  if (sepiaInjected || typeof document === 'undefined') return
  sepiaInjected = true
  const style = document.createElement('style')
  style.id = 'dou-theme-sepia'
  style.textContent = themeToCss(sepia, '[data-dou-theme="sepia"]')
  document.head.appendChild(style)
}

export function loadSavedTheme(): ThemeMode {
  try {
    const raw = localStorage.getItem(THEME_STORAGE_KEY)
    if (raw === 'light' || raw === 'sepia' || raw === 'dark') return raw
  } catch {
    /* ignore */
  }
  return 'light'
}

export function applyTheme(mode: ThemeMode) {
  ensureSepiaStyle()
  document.documentElement.setAttribute('data-dou-theme', mode)
  document.documentElement.style.colorScheme = mode === 'dark' ? 'dark' : 'light'
  const meta = document.querySelector('meta[name="theme-color"]')
  if (meta) {
    meta.setAttribute('content', mode === 'dark' ? '#0a0a0a' : mode === 'sepia' ? '#f4efe6' : '#fafafa')
  }
  try {
    localStorage.setItem(THEME_STORAGE_KEY, mode)
  } catch {
    /* ignore */
  }
}

export function nextTheme(mode: ThemeMode): ThemeMode {
  return mode === 'light' ? 'sepia' : mode === 'sepia' ? 'dark' : 'light'
}

export function themeLabel(mode: ThemeMode): string {
  return mode === 'light' ? '浅色纸面' : mode === 'sepia' ? '护眼暖纸' : '暗夜工业'
}
