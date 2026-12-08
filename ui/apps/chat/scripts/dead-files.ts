// Lists source files under ui/ that no entry point reaches (bun scripts/dead-files.ts).
// Follows imports by name through barrel index files, so an unused re-export is not a use.
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';

const app = resolve(import.meta.dir, '..');
const ui = resolve(app, '../..');
const lib = join(ui, 'lib/ui/src/lib');
const EXT = /\.(ts|js|svelte|css)$/;

const walk = (d: string): string[] =>
	readdirSync(d).flatMap((n) => {
		const p = join(d, n);
		if (n === 'node_modules' || n === 'dist' || n.startsWith('.')) return [];
		return statSync(p).isDirectory() ? walk(p) : EXT.test(n) ? [p] : [];
	});

const ALIASES: [RegExp, string][] = [
	[/^@ggml-org\/llama-ui\/ui\/(.+)$/, `${lib}/components/ui/$1/index.ts`],
	[/^@ggml-org\/llama-ui\/app\/(.+)$/, `${lib}/components/app/$1/index.ts`],
	[/^@ggml-org\/llama-ui\/models$/, `${lib}/components/models/index.ts`],
	[/^@ggml-org\/llama-ui\/constants$/, `${lib}/constants/index.ts`],
	[/^@ggml-org\/llama-ui\/enums$/, `${lib}/enums/index.ts`],
	[/^@ggml-org\/llama-ui\/code$/, `${lib}/utils/index.ts`],
	[/^@ggml-org\/llama-ui\/utils$/, `${lib}/components/ui/utils.ts`],
	[/^@ggml-org\/llama-ui\/voice$/, `${lib}/components/voice/index.ts`],
	[/^@ggml-org\/llama-ui\/(theme|tokens|fonts|surfaces)\.css$/, `${lib}/styles/$1.css`],
	[/^@ggml-org\/llama-ui\/styles\/(.+)$/, `${lib}/styles/$1`],
	[/^@ggml-org\/llama-ui$/, `${lib}/index.ts`],
	[/^@ggml-org\/llama-voice\/svelte$/, `${ui}/lib/voice/src/svelte/index.ts`],
	[/^@ggml-org\/llama-voice$/, `${ui}/lib/voice/src/index.ts`],
	[/^@ggml-org\/llama-huggingface\/svelte$/, `${ui}/lib/huggingface/src/svelte/index.ts`],
	[/^@ggml-org\/llama-huggingface$/, `${ui}/lib/huggingface/src/index.ts`],
	[/^@ggml-org\/llama-harness\/trace$/, `${ui}/lib/harness/src/trace/index.ts`],
	[/^@ggml-org\/llama-harness$/, `${ui}/lib/harness/src/index.ts`]
];

function resolveSpec(spec: string, from: string): string | null {
	let base: string | null = null;
	if (spec.startsWith('.')) base = resolve(dirname(from), spec);
	else if (spec.startsWith('#lib')) base = (from.startsWith(lib) ? lib : join(app, 'src/lib')) + spec.slice(4);
	else if (spec.startsWith('$lib')) base = join(app, 'src/lib') + spec.slice(4);
	else for (const [re, to] of ALIASES) if (re.test(spec)) base = spec.replace(re, to);
	if (!base) return null;
	base = base.split('?')[0];
	for (const c of [base, `${base}.d.ts`, base.replace(/\.js$/, '.ts'), `${base}.ts`, `${base}.js`, `${base}.svelte`, `${base}/index.ts`, `${base}/index.js`])
		if (existsSync(c) && statSync(c).isFile()) return c;
	return null;
}

interface Imp {
	spec: string;
	names: string[] | '*';
}
const cache = new Map<string, { imps: Imp[]; barrel: Map<string, Imp & { orig: string }> | null; stars: string[] }>();

function parse(file: string) {
	if (cache.has(file)) return cache.get(file)!;
	let src = readFileSync(file, 'utf8');
	src = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/^\s*\/\/.*$/gm, '');
	const imps: Imp[] = [];
	const names = (s: string) =>
		s.split(',').map((x) => x.trim().replace(/^type\s+/, '').split(/\s+as\s+/)[0]).filter(Boolean);
	for (const m of src.matchAll(/import\s+(type\s+)?([^'";]*?)\s+from\s+['"]([^'"]+)['"]/g)) {
		const what = m[2];
		const brace = what.match(/\{([\s\S]*)\}/);
		const parts: string[] = brace ? names(brace[1]) : [];
		if (/\*\s+as/.test(what)) imps.push({ spec: m[3], names: '*' });
		else {
			if (!what.startsWith('{') && !what.startsWith('*')) parts.push('default');
			imps.push({ spec: m[3], names: parts });
		}
	}
	for (const m of src.matchAll(/(?:import|@import|@source)\s*\(?\s*['"]([^'"]+)['"]/g)) imps.push({ spec: m[1], names: '*' });
	// barrel: only re-exports
	const body = src.replace(/export\s+(type\s+)?(\*|\{[\s\S]*?\})(\s+as\s+\w+)?\s+from\s+['"][^'"]+['"];?/g, '').trim();
	const isBarrel = /index\.ts$/.test(file) && body === '';
	let barrel: Map<string, Imp & { orig: string }> | null = null;
	const stars: string[] = [];
	for (const m of src.matchAll(/export\s+(type\s+)?(\*|\{([\s\S]*?)\})(\s+as\s+(\w+))?\s+from\s+['"]([^'"]+)['"]/g)) {
		if (isBarrel) {
			barrel ??= new Map();
			if (m[2] === '*' && !m[5]) stars.push(m[6]);
			else if (m[5]) barrel.set(m[5], { spec: m[6], names: '*', orig: '*' });
			else
				for (const part of m[3].split(',')) {
					const [orig, alias] = part.trim().replace(/^type\s+/, '').split(/\s+as\s+/);
					if (orig) barrel.set(alias ?? orig, { spec: m[6], names: [orig], orig });
				}
		} else imps.push({ spec: m[6], names: m[2] === '*' ? '*' : m[3].split(',').map((x) => x.trim().replace(/^type\s+/, '').split(/\s+as\s+/)[0]).filter(Boolean) });
	}
	if (isBarrel && !barrel) barrel = new Map();
	const r = { imps, barrel, stars };
	cache.set(file, r);
	return r;
}

const live = new Set<string>();
const usedNames = new Map<string, Set<string>>();
const seen = new Set<string>();
function use(file: string, names: string[] | '*') {
	const { imps, barrel, stars } = parse(file);
	if (!barrel) {
		const u = (usedNames.get(file) ?? new Set<string>()) as Set<string>;
		if (names === '*') u.add('*');
		else for (const n of names) u.add(n);
		usedNames.set(file, u);
		if (live.has(file)) return;
		live.add(file);
		for (const i of imps) {
			const t = resolveSpec(i.spec, file);
			if (t && process.env.DBG && t.includes(process.env.DBG) && i.names === "*") console.log("STAR", file, i.spec);
			if (t) use(t, i.names);
		}
		return;
	}
	live.add(file);
	const want = names === '*' ? [...barrel.keys(), '*'] : names;
	for (const n of want) {
		const key = `${file}#${n}`;
		if (seen.has(key)) continue;
		seen.add(key);
		const e = barrel.get(n);
		if (e) {
			const t = resolveSpec(e.spec, file);
			if (t) use(t, e.orig === '*' ? '*' : [e.orig]);
		} else
			for (const s of stars) {
				const t = resolveSpec(s, file);
				if (t) use(t, n === '*' ? '*' : [n]);
			}
	}
}

const all = walk(ui);
const entries = all.filter(
	(f) =>
		(f.startsWith(join(app, 'src/routes')) && /\/\+[^/]+$/.test(f)) ||
		/apps\/chat\/src\/(hooks\.client\.ts|app\.css|app\.d\.ts)$/.test(f) ||
		/apps\/chat\/(vite\.config\.ts|scripts\/dead-files\.ts|mock\/server\.ts|static\/.*)$/.test(f)
);
for (const e of entries) use(e, '*');
const dead = all.filter((f) => !live.has(f));
const lines = (f: string) => readFileSync(f, 'utf8').split('\n').length;
for (const f of dead) console.log(relative(ui, f));
console.error(`${dead.length} unreached files, ${dead.reduce((a, f) => a + lines(f), 0)} lines; ${live.size} reached`);

if (process.argv.includes("--debug")) for (const [f, u] of usedNames) if (f.includes(process.argv.at(-1)!)) console.log(f, [...u].slice(0, 20));
// with --exports: exported names of reached modules that nothing imports
if (process.argv.includes('--exports')) {
	for (const f of live) {
		if (!/\.(ts|js)$/.test(f)) continue;
		const used = usedNames.get(f) ?? new Set();
		if (used.has('*')) continue;
		const src = readFileSync(f, 'utf8');
		const re = /^export\s+(?:async\s+)?(?:const|let|function|class|enum|type|interface)\s+(\w+)/gm;
		const unused = [...src.matchAll(re)].map((m) => m[1]).filter((n) => !used.has(n));
		if (unused.length) console.log(`${relative(ui, f)}: ${unused.join(' ')}`);
	}
}
