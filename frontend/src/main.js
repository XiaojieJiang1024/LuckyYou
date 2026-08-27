import { createApp } from 'vue'
import { createPinia } from 'pinia'
import App from './App.vue'
import router from './router'
import './assets/style.css'

const app = createApp(App)
// 注意：pinia 必须在 router 之前安装，router 的 beforeEach 会用到 auth store。
app.use(createPinia())
app.use(router)
app.mount('#app')
