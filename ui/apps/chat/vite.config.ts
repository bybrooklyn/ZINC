import { llamaUiPlugin } from './scripts/vite-plugin-llama-ui.ts';
import { relativizeBasePlugin } from './scripts/vite-plugin-relativize-base.ts';
import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';
import { vitePreprocess } from '@sveltejs/vite-plugin-svelte';
import tailwindcss from '@tailwindcss/vite';
import { resolve } from 'path';
import { defineConfig, searchForWorkspaceRoot } from 'vite';

// `bun run dev` proxies the API to ZN (default: the mock, `bun mock/server.ts`)
const zn = process.env.ZN ?? 'http://127.0.0.1:9932';
const outDir = './dist';

export default defineConfig({
	build: { assetsInlineLimit: 32000, chunkSizeWarningLimit: 3072, minify: true },
	plugins: [
		llamaUiPlugin(),
		tailwindcss(),
		sveltekit({
			adapter: adapter({ assets: outDir, fallback: 'index.html', pages: outDir, strict: true }),
			output: { bundleStrategy: 'split' },
			paths: { relative: true },
			preprocess: [vitePreprocess()],
			router: { type: 'hash' },
			serviceWorker: { register: false }
		}),
		relativizeBasePlugin()
	],
	resolve: {
		alias: [{ find: 'katex-fonts', replacement: resolve('node_modules/katex/dist/fonts') }]
	},
	server: {
		fs: { allow: [searchForWorkspaceRoot(process.cwd())] },
		proxy: Object.fromEntries(
			['/zinc', '/v1', '/props', '/health'].map((p) => [p, { changeOrigin: true, target: zn }])
		)
	}
});
