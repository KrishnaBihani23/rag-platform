import { defineConfig } from 'vite';
import preact from '@preact/preset-vite';

// The widget app: one JS file and one CSS file, served from /w/static/ by the
// API. Fixed filenames rather than hashed ones because the frame page references
// them directly and the frame is never cached.
export default defineConfig({
  plugins: [preact()],
  build: {
    outDir: '../backend/static/widget',
    emptyOutDir: false,
    cssCodeSplit: false,
    rollupOptions: {
      input: 'src/main.tsx',
      output: {
        entryFileNames: 'widget.js',
        assetFileNames: (info) => (info.name?.endsWith('.css') ? 'widget.css' : '[name][extname]'),
      },
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/__tests__/setup.ts'],
    include: ['src/**/*.test.ts', 'src/**/*.test.tsx'],
  },
});
