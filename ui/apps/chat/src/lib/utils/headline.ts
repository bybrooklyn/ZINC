// ZInC: live headlines, one clean line on what the model is working on, read off its thinking
// as it streams (no model pass). The same rules as zn chat's src/tok/headline.zig.

export const HEADLINE_MAX = 64;

/** One plain line: whitespace as one space, no controls, box/block art, braille, fences or marks. */
export function cleanLine(s: string, max = 2 * HEADLINE_MAX): string {
	let out = '';
	for (const ch of s) {
		const cp = ch.codePointAt(0)!;
		const space = ch === " " || ch === "\t" || ch === "\n" || ch === "\r" || cp === 0xa0 || cp === 0x2028;
		const junk =
			cp < 0x20 ||
			cp === 0x7f ||
			(cp >= 0x80 && cp < 0xa0) ||
			cp === 0xfffd ||
			'`*#|~'.includes(ch) ||
			(cp >= 0x2500 && cp <= 0x259f) ||
			(cp >= 0x2800 && cp <= 0x28ff) ||
			(cp >= 0x200b && cp <= 0x200f) ||
			cp === 0xfeff;
		if (junk && !space) continue;
		if (space) {
			if (out === '' || out.endsWith(' ')) continue;
			out += ' ';
		} else out += ch;
		if (out.length >= max) break;
	}
	return out.trimEnd();
}

function texty(s: string): number {
	let good = 0;
	let all = 0;
	for (const ch of s) {
		all++;
		const cp = ch.codePointAt(0)!;
		const art = (cp >= 0x2500 && cp <= 0x259f) || (cp >= 0x2800 && cp <= 0x28ff);
		if (!art && (cp >= 0x80 || /[A-Za-z0-9 ',.]/.test(ch))) good++;
	}
	return all === 0 ? 0 : Math.floor((good * 100) / all);
}

function gerund(v: string): string {
	const irregular: Record<string, string> = { be: 'being', see: 'seeing', die: 'dying', lie: 'lying', tie: 'tying' };
	const l = v.toLowerCase();
	if (irregular[l]) return irregular[l];
	const vowels = 'aeiou';
	const drop = v.length > 2 && v.endsWith('e') && !v.endsWith('ee') && !v.endsWith('ye');
	const n = v.length;
	const dbl =
		n >= 3 &&
		n <= 4 &&
		!vowels.includes(v[n - 1]) &&
		!'wxy'.includes(v[n - 1]) &&
		vowels.includes(v[n - 2]) &&
		!vowels.includes(v[n - 3]);
	return (drop ? v.slice(0, -1) : v) + (dbl ? v[n - 1] : '') + 'ing';
}

const FILLERS = ['okay', 'ok', 'alright', 'so', 'hmm', 'wait', 'now', 'first', 'then', 'next', 'actually', 'well', 'right', 'but', 'and', 'also', 'yes', 'oh'];
const STARTERS = ["let me ", "let's ", 'let us ', 'i need to ', 'i should ', "i'll ", 'i will ', 'i want to ', 'i must ', 'i have to ', 'we need to ', 'we should ', 'need to ', "i'm going to ", 'i am going to '];
const STOP = ['the', 'a', 'an', 'it', 'this', 'that', 'not', 'my', 'to'];

export class Headliner {
	line = '';
	fence = false;
	head = '';
	version = 0;

	/** Takes the next piece of thinking; true when the headline changed. */
	feed(chunk: string): boolean {
		const v0 = this.version;
		for (const ch of chunk) {
			if (ch === '\n') {
				this.endLine();
				continue;
			}
			if (this.line.length < 320) this.line += ch;
			if (ch === ' ' && this.line.length >= 28 && '.?!'.includes(this.line[this.line.length - 2])) this.endLine();
		}
		if (this.line.length >= 320) this.endLine();
		return this.version !== v0;
	}

	/** The rest of the last line (the stream is over). */
	finish(): void {
		this.endLine();
	}

	private endLine(): void {
		const t = this.line.replace(/^[ \t\r]+|[ \t\r]+$/g, '');
		this.line = '';
		if (t === '') return;
		if (t.startsWith('```') || t.startsWith('~~~')) {
			this.fence = !this.fence;
			return;
		}
		if (this.fence || t.length < 12) return;
		this.judge(t);
	}

	private set(s: string, more: boolean): void {
		let t = cleanLine(s);
		if (t.length < 3) return;
		let cut = more;
		if (t.length > HEADLINE_MAX - 3) {
			t = t.slice(0, HEADLINE_MAX - 3);
			const sp = t.lastIndexOf(' ');
			if (sp > 16) t = t.slice(0, sp);
			cut = true;
		}
		const text = t[0].toUpperCase() + t.slice(1) + (cut ? '…' : '');
		if (text === this.head) return;
		this.head = text;
		this.version++;
	}

	private judge(t: string): void {
		const a = t.slice(0, 80).indexOf('**');
		if (a >= 0) {
			const b = t.indexOf('**', a + 2);
			if (b >= 0) {
				const inner = t.slice(a + 2, b).replace(/^[ :.]+|[ :.]+$/g, '');
				if (inner.length >= 4 && inner.length <= 60 && texty(inner) >= 80) return this.set(inner, false);
			}
		}
		let body = t.replace(/^[#\-*> ]+/, '');
		const m = /^(\d{1,2})[.)]/.exec(body);
		if (m) body = body.slice(m[0].length).replace(/^ +/, '');
		if (/^step /i.test(body)) {
			const c = body.slice(0, 12).indexOf(':');
			if (c >= 0) body = body.slice(c + 1).replace(/^ +/, '');
		}
		if (body.length >= 4 && body.length <= 60 && body.endsWith(':') && texty(body) >= 80) {
			return this.set(body.replace(/[: ]+$/, ''), false);
		}
		if (texty(t) < 60) return;
		if (t.startsWith('* ') || t.startsWith('- ') || t.startsWith('• ')) return;
		this.sentence(body);
	}

	private sentence(s0: string): void {
		let s = s0.trim();
		for (let again = true; again; ) {
			again = false;
			const lb = s.toLowerCase();
			for (const f of FILLERS) {
				if (lb.startsWith(f) && s.length > f.length && ', .:-'.includes(s[f.length])) {
					s = s.slice(f.length + 1).replace(/^[, .:-]+/, '');
					again = true;
					break;
				}
			}
		}
		if (s.length < 10) return;
		let end = s.length;
		for (const sep of ['. ', '? ', '! ', '; ', ': ', ', ', ' - ', ' — ', ' (']) {
			const p = s.indexOf(sep);
			if (p >= 10 && p < end) end = p;
		}
		let clause = s.slice(0, end).replace(/[.,;:!? ]+$/, '');
		const lc = clause.toLowerCase();
		for (const st of STARTERS) {
			if (lc.startsWith(st) && clause.length > st.length + 2) {
				const rest = clause.slice(st.length);
				const sp = rest.indexOf(' ') < 0 ? rest.length : rest.indexOf(' ');
				const verb = rest.slice(0, sp);
				if (verb.length < 2 || verb.length > 14 || !/^[A-Za-z]/.test(verb) || STOP.includes(verb.toLowerCase())) break;
				clause = gerund(verb) + rest.slice(sp);
				break;
			}
		}
		this.set(clause, false);
	}
}
