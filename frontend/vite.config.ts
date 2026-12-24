import path from 'node:path';

import react from '@vitejs/plugin-react';
// vitest/config's defineConfig is vite's, widened to accept the `test` block.
import { defineConfig } from 'vitest/config';

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: { '@': path.resolve(import.meta.dirname, './src') },
  },
  server: {
    host: '0.0.0.0',
    port: 5173,
    // The browser talks to ONE origin (localhost:5173) and Vite forwards /api to
    // the backend container. Session cookies are therefore same-origin: no CORS
    // preflight, no SameSite=None, nothing to special-case in development.
    proxy: {
      '/api': {
        target: process.env.VITE_API_PROXY_TARGET ?? 'http://api:8000',
        changeOrigin: false,
      },
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/test/setup.ts'],
    css: false,
  },
});
