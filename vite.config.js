import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  base: '/pcb-defect-inspector/',
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
})