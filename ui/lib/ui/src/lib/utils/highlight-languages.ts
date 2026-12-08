// ZInC: highlight.js's languages by glob, each its own chunk (was a generated 474-line table)
import type { LanguageFn } from 'highlight.js';

const files = import.meta.glob<{ default: LanguageFn }>([
	'/node_modules/highlight.js/lib/languages/*.js',
	'!/node_modules/highlight.js/lib/languages/*.js.js'
]);

/** Loads one highlight.js language, by its name. */
export const HIGHLIGHT_LANGUAGE_LOADERS: Record<string, () => Promise<{ default: LanguageFn }>> =
	Object.fromEntries(Object.entries(files).map(([f, load]) => [f.split('/').pop()!.slice(0, -3), load]));

/** The language each common alias names (`js` -> `javascript`). */
export const HIGHLIGHT_LANGUAGE_ALIASES: Record<string, string> = {
	'c#': 'csharp', 'c++': 'cpp', 'f#': 'fsharp', bat: 'dos', cc: 'cpp', cjs: 'javascript',
	clj: 'clojure', cmd: 'dos', console: 'shell', cs: 'csharp', cts: 'typescript', cxx: 'cpp',
	docker: 'dockerfile', erl: 'erlang', ex: 'elixir', exs: 'elixir', fs: 'fsharp', gemspec: 'ruby',
	gql: 'graphql', golang: 'go', h: 'c', hh: 'cpp', hpp: 'cpp', hs: 'haskell', html: 'xml',
	jl: 'julia', js: 'javascript', json5: 'json', jsonc: 'json', jsx: 'javascript', kt: 'kotlin',
	kts: 'kotlin', mk: 'makefile', mjs: 'javascript', md: 'markdown', mkdown: 'markdown',
	ml: 'ocaml', mts: 'typescript', objc: 'objectivec', patch: 'diff', pl: 'perl', plist: 'xml',
	proto: 'protobuf', ps: 'powershell', ps1: 'powershell', pwsh: 'powershell', py: 'python',
	pycon: 'python-repl', rb: 'ruby', rs: 'rust', sh: 'bash', svg: 'xml', tex: 'latex', text: 'plaintext',
	toml: 'ini', ts: 'typescript', tsx: 'typescript', txt: 'plaintext', vb: 'vbnet',
	xhtml: 'xml', yml: 'yaml', zsh: 'bash'
};

/** The languages each one embeds, loaded with it. */
export const HIGHLIGHT_SUB_LANGUAGES: Record<string, readonly string[]> = {
	asciidoc: ['xml'], 'clojure-repl': ['clojure'], coffeescript: ['javascript'], dart: ['markdown'],
	django: ['xml'], dockerfile: ['bash'], erb: ['ruby', 'xml'], haml: ['ruby'], handlebars: ['xml'],
	javascript: ['css', 'graphql', 'xml'], 'julia-repl': ['julia'], markdown: ['xml'],
	mojolicious: ['perl', 'xml'], nix: ['markdown'], 'node-repl': ['javascript'], perl: ['mojolicious'],
	'php-template': ['php', 'xml'], 'python-repl': ['python'], qml: ['xml'], shell: ['bash'],
	twig: ['xml'], typescript: ['css', 'graphql', 'xml'], xml: ['css', 'handlebars', 'javascript'],
	yaml: ['ruby']
};

/** lowlight's common languages: the ones auto-detection picks from. */
export const HIGHLIGHT_AUTO_DETECT_LANGUAGES: readonly string[] = [
	'arduino', 'bash', 'c', 'cpp', 'csharp', 'css', 'diff', 'go', 'graphql', 'ini', 'java',
	'javascript', 'json', 'kotlin', 'less', 'lua', 'makefile', 'markdown', 'objectivec', 'perl',
	'php', 'php-template', 'plaintext', 'python', 'python-repl', 'r', 'ruby', 'rust', 'scss',
	'shell', 'sql', 'swift', 'typescript', 'vbnet', 'wasm', 'xml', 'yaml'
];
