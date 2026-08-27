import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// 前端默认通过 VITE_API_BASE 直连后端（http://localhost:8000）。
// 后端 app.py 已开启 CORS allow_origins=["*"]，跨域请求与 SSE 流式均可用。
export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    host: true
  }
})
