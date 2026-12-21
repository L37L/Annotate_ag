import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 开发时把 /api 与 /ws 代理到后端，避免前端写死地址、也避免 CORS。
// 端口与后端地址可用环境变量覆盖，便于 worktree 隔离运行（不影响原工作区）。
const apiPort = process.env.ANNOTATE_AG_API_PORT || process.env.API_PORT || '8010'
const apiTarget = process.env.ANNOTATE_AG_API_TARGET || `http://127.0.0.1:${apiPort}`
const wsTarget = process.env.ANNOTATE_AG_WS_TARGET || apiTarget.replace(/^http/, 'ws')
const vitePort = Number(process.env.ANNOTATE_AG_VITE_PORT || process.env.WEB_PORT || '5173')
const previewPort = Number(process.env.ANNOTATE_AG_PREVIEW_PORT || '5174')
const proxy = {
  '/api': { target: apiTarget, changeOrigin: true },
  '/ws': { target: wsTarget, ws: true },
}

export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    port: vitePort,
    strictPort: true,
    proxy,
  },
  // 生产构建预览：经 SSH 远程访问时按需静态提供 dist 并代理 API，
  // 避免 dev 模式逐模块加载上百个请求把链路 RTT 放大成首屏卡顿。
  preview: {
    host: '127.0.0.1',
    port: previewPort,
    strictPort: true,
    proxy,
  },
  build: {
    outDir: 'dist',
    sourcemap: true,
  },
})
