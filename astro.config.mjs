// @ts-check
import { defineConfig } from 'astro/config';
import react from '@astrojs/react';
import tailwindcss from '@tailwindcss/vite';
import { wgslVitePlugin } from '@vgpu/wgsl/loader-vite';
import path from 'node:path';

// https://astro.build/config
export default defineConfig({
  integrations: [react()],
  output: 'static',
  base: '/jotunheim/',
  vite: {
    plugins: [tailwindcss(), wgslVitePlugin()],
    resolve: {
      alias: {
        '@': path.resolve('./src'),
      },
    },
  },
});
