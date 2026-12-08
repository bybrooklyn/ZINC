// Builds into builds/<time>, then points the dist symlink at it with one rename, so a running
// mock or zn never serves a half-written build. The two before it stay, for pages still open
// on them that load a chunk later.
import { readdirSync, renameSync, rmSync, symlinkSync, lstatSync } from 'node:fs';
import { join } from 'node:path';

const app = join(import.meta.dir, '..');
const name = `${Date.now()}`;
const out = join(app, 'builds', name);
const vite = Bun.spawnSync(['bun', '--bun', 'x', 'vite', 'build'], {
	cwd: app,
	env: { ...process.env, ZINC_OUT: out },
	stdout: 'inherit',
	stderr: 'inherit'
});
if (vite.exitCode !== 0) {
	rmSync(out, { force: true, recursive: true });
	process.exit(vite.exitCode ?? 1);
}
const dist = join(app, 'dist');
// an old real directory (before builds/) goes once; from then on dist is a link
try {
	if (!lstatSync(dist).isSymbolicLink()) rmSync(dist, { recursive: true });
} catch {}
const tmp = join(app, `.dist-${name}`);
symlinkSync(join('builds', name), tmp);
renameSync(tmp, dist);
for (const old of readdirSync(join(app, 'builds')).sort().slice(0, -3))
	rmSync(join(app, 'builds', old), { force: true, recursive: true });
