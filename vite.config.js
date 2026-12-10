import { defineConfig } from 'vite';

// 使用相对路径作为 base，确保构建产物可在任意路径（如 GitHub Pages /<repo>/）下正常运行。
export default defineConfig({ base: './' });
