import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  base: process.env.GITHUB_ACTIONS ? '/CodeAlpha_handwritten-model/' : '/',
  server: {
    allowedHosts: ['5173-iu4qwvpagcxcpns49y6x7-8cf0f8c5.sg1.manus.computer'],
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8001',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
})
