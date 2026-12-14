import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  clearScreen: false,
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      "/__velox_translate": {
        target: "https://translate.googleapis.com",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/__velox_translate/, "/translate_a/single"),
      },
      "/__velox_mymemory": {
        target: "https://api.mymemory.translated.net",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/__velox_mymemory/, "/get"),
      },
    },
  },
  build: {
    target: "es2022",
    sourcemap: false,
    outDir: "dist",
    emptyOutDir: true,
  },
});
