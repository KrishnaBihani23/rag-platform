import { defineConfig } from 'vite';

// The loader is built separately and deliberately differently: no framework, no
// module preamble, and an IIFE, because it is loaded with a plain <script> tag on
// somebody else's page. Its size is budgeted at 8 KB gzipped and checked in CI -
// it is the only thing this project puts on a page that has not opted in.
export default defineConfig({
  build: {
    outDir: '../backend/static/widget',
    emptyOutDir: false,
    target: 'es2019',
    lib: {
      entry: 'src/loader.ts',
      formats: ['iife'],
      name: 'RagWidgetLoader',
      fileName: () => 'loader.js',
    },
    rollupOptions: {
      output: { extend: true },
    },
  },
});
