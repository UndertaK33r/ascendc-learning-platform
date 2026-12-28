import { createApp } from 'vue'
import DouUI from 'dou-ui'
import 'dou-ui/style.css'
import '@dou-ui/code/style.css'
import '@dou-ui/chart/style.css'
import 'katex/dist/katex.min.css'
import './styles/app.css'
import App from './App.vue'
import { applyTheme, loadSavedTheme } from './themes'

applyTheme(loadSavedTheme())

const app = createApp(App)
app.use(DouUI)
app.mount('#app')
