import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

// with forward slashes on every platform, as Vite writes the paths of the modules it handles
const root = fileURLToPath(new URL('../../../lib/ui/', import.meta.url)).replace(/\\/g, '/');
const packageJson = JSON.parse(readFileSync(`${root}package.json`, 'utf8'));
const source = `${root}src/lib`;
/** [import specifier, source path]; `*` stands for one path segment or more. */
const LLAMA_UI_EXPORTS = [
	['@ggml-org/llama-ui/ui/*', `${source}/components/ui/*/index.ts`],
	['@ggml-org/llama-ui/app/*', `${source}/components/app/*/index.ts`],
	['@ggml-org/llama-ui/constants', `${source}/constants/index.ts`],
	['@ggml-org/llama-ui/enums', `${source}/enums/index.ts`],
	['@ggml-org/llama-ui/code', `${source}/utils/index.ts`],
	['@ggml-org/llama-ui/utils', `${source}/components/ui/utils.ts`],
	['@ggml-org/llama-ui/styles/*', `${source}/styles/*`],
	['@ggml-org/llama-ui/theme.css', `${source}/styles/theme.css`],
	['@ggml-org/llama-ui/tokens.css', `${source}/styles/tokens.css`],
	['@ggml-org/llama-ui/fonts.css', `${source}/styles/fonts.css`],
	['@ggml-org/llama-ui/surfaces.css', `${source}/styles/surfaces.css`],
	['@ggml-org/llama-ui', `${source}/index.ts`]
];

/** The folder of the library, ending in a slash. */
export const LLAMA_UI_ROOT = root;

/** The packages the library's sources import: its dependencies and peer dependencies. */
export const LLAMA_UI_DEPENDENCIES = Object.keys({
	...packageJson.dependencies,
	...packageJson.peerDependencies
}).sort();

/** The entry points as Vite aliases. */
export const LLAMA_UI_ALIASES = LLAMA_UI_EXPORTS.map(([specifier, path]) => ({
	find: new RegExp(`^${specifier.replace(/[.]/g, '\\.').replace('*', '(.+)')}$`),
	replacement: path.replace('*', '$1')
}));
