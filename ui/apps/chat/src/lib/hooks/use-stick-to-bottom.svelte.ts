
import { untrack } from 'svelte';

/** Distance from the bottom that still counts as being at the bottom. */
const AT_BOTTOM_PX = 24;
/** Distance from the bottom past which a way back down is offered. */
const FAR_FROM_BOTTOM_PX = 240;
const INTERACTION_GRACE_MS = 400;
const GLIDE_TIME_CONSTANT_MS = 90;
/** A glide animates at least this long, to still be running when the new rows land. */
const GLIDE_MIN_MS = 450;
/** A glide that has not settled after animating this long ends with a jump. */
const GLIDE_MAX_MS = 2000;
const GLIDE_SETTLE_MS = 2500;
/** A late frame advances the glide by no more than this, about two frames. */
const GLIDE_MAX_FRAME_MS = 34;
/** A glide ends once it has rested at the bottom this long. */
const GLIDE_SETTLED_MS = 150;
/** Close enough to the bottom for a glide to stop. */
const GLIDE_DONE_PX = 0.5;
/** A landing hold that `releaseLanding` never ends lets go after this long anyway. */
const LANDING_RELEASE_MAX_MS = 5000;
/** After `releaseLanding`, the page counts as settled once it has not grown for this long. */
const LANDING_RELEASE_FRAME_MS = 16;
const GLIDE_CANCEL_EVENTS = ['wheel', 'touchstart', 'keydown'] as const;
const GLIDE_SCROLL_KEYS: readonly string[] = [
	' ',
	'ArrowDown',
	'ArrowUp',
	'End',
	'Home',
	'PageDown',
	'PageUp'
];
/** Set on the scroller while the pin is its only scroll anchor. */
const STICK_ATTRIBUTE = 'data-stick-to-bottom';
const NATIVE_ANCHORING = typeof CSS !== 'undefined' && CSS.supports('overflow-anchor', 'none');

export class StickToBottom {
	/** Measured position: at the bottom, or within AT_BOTTOM_PX of it. */
	atBottom = $state(true);
	/** Far enough up that the "scroll to bottom" affordance is worth showing. */
	farFromBottom = $state(false);
	/** The reader is at the bottom, so new content should follow. */
	stick = $state(true);

	private cancelGlide = (event?: Event): void => {
		if (this.glideFrame === null) return;
		// typing the next message is not scrolling; only scroll keys outside a field are
		if (event instanceof KeyboardEvent) {
			const target = event.target as HTMLElement | null;
			const typing = target?.isContentEditable || target?.matches?.('input, textarea, select');
			if (typing || !GLIDE_SCROLL_KEYS.includes(event.key)) return;
		}
		this.stopGlide();
		this.glideSettleUntil = 0;
		this.measure();
	};
	private container: HTMLElement | undefined;
	private enabled = true;
	private glideFrame: number | null = null;
	private glideSettleUntil = 0;
	private graceTimer: ReturnType<typeof setTimeout> | undefined;
	/** The page height the landing is waiting for to stop changing. */
	private landingHeight = 0;
	/** Set while a new conversation's first message lands at the top of the page. */
	private landingHold = false;
	private landingReleaseTimer: ReturnType<typeof setTimeout> | undefined;
	/** The first message is on the page: the hold lets go once the page stops growing. */
	private landingSettling = false;
	private lastScrollHeight = 0;
	private lastScrollTop = 0;
	private markPressed = (): void => {
		this.pressedAt = performance.now();
		this.syncAnchor();
		clearTimeout(this.graceTimer);
		this.graceTimer = setTimeout(() => this.syncAnchor(), INTERACTION_GRACE_MS);
	};
	private native = false;
	private observer: ResizeObserver | null = null;
	// -Infinity, not 0: performance.now() starts at page load, so 0 would read
	// as a press during the first moments after a refresh, when a chat lands
	private pressedAt = -Infinity;

	private settleTimer: ReturnType<typeof setTimeout> | undefined;

	attach(
		container: HTMLElement | undefined,
		content?: HTMLElement | undefined,
		pin?: HTMLElement | undefined
	): void {
		this.detach();
		this.container = container;
		this.native = NATIVE_ANCHORING && Boolean(pin);
		const observed = content ?? container?.firstElementChild;
		if (!container || !observed) return;
		this.observer = new ResizeObserver(() => this.follow());
		this.observer.observe(observed);
		container.addEventListener('pointerdown', this.markPressed, {
			capture: true,
			passive: true
		});
		this.lastScrollHeight = container.scrollHeight;
		this.lastScrollTop = container.scrollTop;
		// untracked: callers attach from an effect, and reading the state here
		// would re-attach on every flip and re-measure away a release
		untrack(() => this.measure());
	}

	detach(): void {
		this.stopGlide();
		this.clearLanding();
		this.glideSettleUntil = 0;
		clearTimeout(this.settleTimer);
		this.observer?.disconnect();
		this.observer = null;
		clearTimeout(this.graceTimer);
		this.container?.removeEventListener('pointerdown', this.markPressed, { capture: true });
		this.container?.removeAttribute(STICK_ATTRIBUTE);
		this.container = undefined;
	}

	followLanding(): void {
		const el = this.container;
		if (!el) return;
		this.clearLanding();
		this.measure();
		// a tall message: the reply growing below must not drag the reader
		if (this.distanceFromBottom(el) > FAR_FROM_BOTTOM_PX) {
			this.stick = false;
			this.syncAnchor();
			return;
		}
		if (
			!this.enabled ||
			typeof requestAnimationFrame === 'undefined' ||
			window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
		) {
			return;
		}
		this.stick = true;
		this.glideSettleUntil = performance.now() + GLIDE_SETTLE_MS;
		// once the window is over the pin anchors again, without waiting for a scroll
		clearTimeout(this.settleTimer);
		this.settleTimer = setTimeout(() => this.syncAnchor(), GLIDE_SETTLE_MS + 1);
		// content that grew during the hold gets no further resize, so glide to it now
		if (this.distanceFromBottom(el) > GLIDE_DONE_PX) this.startGlide();
	}

	followSizeOf(element: HTMLElement): () => void {
		const observer = new ResizeObserver(() => this.follow(true));
		observer.observe(element);
		return () => observer.disconnect();
	}

	glideToBottom(): void {
		const el = this.container;
		if (!el) return;
		this.stick = true;
		this.clearLanding();
		this.pressedAt = -Infinity;
		if (
			!this.enabled ||
			typeof requestAnimationFrame === 'undefined' ||
			window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
		) {
			this.scrollToBottom();
			return;
		}
		this.atBottom = true;
		this.farFromBottom = false;
		this.glideSettleUntil = performance.now() + GLIDE_SETTLE_MS;
		// once the window is over the pin anchors again, without waiting for a scroll
		clearTimeout(this.settleTimer);
		this.settleTimer = setTimeout(() => this.syncAnchor(), GLIDE_SETTLE_MS + 1);
		this.startGlide();
	}

	/** Reader scrolls are the only thing that re-arms or stops following. */
	handleScroll(): void {
		this.measure();
	}

	holdForLanding(): void {
		const el = this.container;
		if (!el) return;
		this.landingHold = true;
		this.landingSettling = false;
		this.stopGlide();
		this.glideSettleUntil = 0;
		clearTimeout(this.settleTimer);
		// the send that led here outranks the press that led here
		this.stick = true;
		this.pressedAt = -Infinity;
		this.atBottom = true;
		this.farFromBottom = false;
		this.syncAnchor();
		// a fallback only: the hold waits for `releaseLanding`
		this.armLandingRelease(LANDING_RELEASE_MAX_MS);
	}

	/** The first message is on the page: lets go of the hold once the page stops growing. */
	releaseLanding(): void {
		const el = this.container;
		if (!el || !this.landingHold) return;
		this.landingSettling = true;
		this.landingHeight = el.scrollHeight;
		this.armLandingRelease(LANDING_RELEASE_FRAME_MS);
	}

	scrollToBottom(behavior: ScrollBehavior = 'auto'): void {
		const el = this.container;
		if (!el) return;
		el.scrollTo({ behavior, top: el.scrollHeight });
		this.clearLanding();
		this.stick = true;
		this.atBottom = true;
		this.farFromBottom = false;
		// asking for the bottom outranks the press that led here (a sidebar row,
		// the send button), so the growth that follows is followed
		this.pressedAt = -Infinity;
		this.syncAnchor();
	}

	/** ZInC: stop following (a glide too) until the reader is back at the bottom or sends */
	release(): void {
		this.stopGlide();
		this.glideSettleUntil = 0;
		this.stick = false;
		untrack(() => this.syncAnchor());
	}

	setEnabled(enabled: boolean): void {
		this.enabled = enabled;
		untrack(() => this.syncAnchor());
	}

	private armLandingRelease(ms: number): void {
		clearTimeout(this.landingReleaseTimer);
		this.landingReleaseTimer = setTimeout(() => this.followLanding(), ms);
	}

	private clearLanding(): void {
		clearTimeout(this.landingReleaseTimer);
		this.landingHold = false;
		this.landingSettling = false;
	}

	private distanceFromBottom(el: HTMLElement): number {
		return Math.max(0, el.scrollHeight - this.shownHeight(el) - el.scrollTop);
	}

	private follow(ignoreGrace = false): void {
		const el = this.container;
		if (!el) return;
		// a first message landing is not followed; once released, wait for the page to settle
		if (this.landingHold) {
			if (this.landingSettling && el.scrollHeight !== this.landingHeight) {
				this.landingHeight = el.scrollHeight;
				this.armLandingRelease(LANDING_RELEASE_FRAME_MS);
			}
			return;
		}
		// a running glide reads the new bottom on its next frame
		if (this.glideFrame !== null) return;
		// shortly after a send, late layout is glided to as well
		if (
			this.enabled &&
			this.stick &&
			performance.now() < this.glideSettleUntil &&
			this.distanceFromBottom(el) > GLIDE_DONE_PX
		) {
			this.startGlide();
			return;
		}
		const pressedRecently =
			!ignoreGrace && performance.now() - this.pressedAt < INTERACTION_GRACE_MS;
		const atBottom = this.distanceFromBottom(el) <= AT_BOTTOM_PX;
		// with native anchoring the pin already held the bottom; write only when
		// it could not, e.g. once it went offscreen during an interaction grace
		if (this.enabled && this.stick && !pressedRecently && !(this.native && atBottom)) {
			el.scrollTop = el.scrollHeight;
			this.atBottom = true;
			this.farFromBottom = false;
			return;
		}
		this.atBottom = atBottom;
		this.farFromBottom = this.distanceFromBottom(el) > FAR_FROM_BOTTOM_PX;
	}

	private measure(): void {
		const el = this.container;
		if (!el) return;
		const top = el.scrollTop;
		const height = el.scrollHeight;
		const distance = this.distanceFromBottom(el);
		// a glide is on its way to the bottom: its own steps are not the reader's
		if (this.glideFrame !== null) {
			this.lastScrollHeight = height;
			this.lastScrollTop = top;
			return;
		}
		this.atBottom = distance <= AT_BOTTOM_PX;
		this.farFromBottom = distance > FAR_FROM_BOTTOM_PX;
		if (top < this.lastScrollTop && height >= this.lastScrollHeight) {
			this.stick = false;
		} else if (this.atBottom) {
			this.stick = true;
		}
		this.lastScrollHeight = height;
		this.lastScrollTop = top;
		this.syncAnchor();
	}

	private shownHeight(el: HTMLElement): number {
		return el === document.documentElement
			? Math.max(el.clientHeight, window.innerHeight)
			: el.clientHeight;
	}

	private startGlide(): void {
		const el = this.container;
		if (!el || this.glideFrame !== null) return;
		let previous = performance.now();
		// time spent animating: a frame that arrives late ( the page was busy
		// rendering the new rows ) counts as one frame, not as the wait before it
		let elapsed = 0;
		let settledFor = 0;
		// kept apart from scrollTop, which rounds: steps under a pixel still add up
		let position = el.scrollTop;
		const step = (now: number): void => {
			const dt = Math.min(now - previous, GLIDE_MAX_FRAME_MS);
			const target = el.scrollHeight - this.shownHeight(el);
			previous = now;
			elapsed += dt;
			// the browser moved the page itself ( its own anchoring, a clamp ): go on from there
			if (Math.abs(el.scrollTop - position) > 1) position = el.scrollTop;
			const remaining = target - position;
			settledFor = Math.abs(remaining) <= GLIDE_DONE_PX ? settledFor + dt : 0;
			if (elapsed >= GLIDE_MAX_MS || (elapsed >= GLIDE_MIN_MS && settledFor >= GLIDE_SETTLED_MS)) {
				this.stopGlide();
				el.scrollTop = el.scrollHeight;
				this.measure();
				return;
			}
			position += remaining * (1 - Math.exp(-dt / GLIDE_TIME_CONSTANT_MS));
			el.scrollTop = position;
			this.glideFrame = requestAnimationFrame(step);
		};
		for (const type of GLIDE_CANCEL_EVENTS) {
			window.addEventListener(type, this.cancelGlide, { capture: true, passive: true });
		}
		this.glideFrame = requestAnimationFrame(step);
		// no pin anchoring while gliding: the browser would jump to it
		this.syncAnchor();
	}

	private stopGlide(): void {
		if (this.glideFrame === null) return;
		cancelAnimationFrame(this.glideFrame);
		this.glideFrame = null;
		for (const type of GLIDE_CANCEL_EVENTS) {
			window.removeEventListener(type, this.cancelGlide, { capture: true });
		}
		this.syncAnchor();
	}

	private syncAnchor(): void {
		const pressedRecently = performance.now() - this.pressedAt < INTERACTION_GRACE_MS;
		// the hold keeps the pin from dragging the viewport down to the landing message
		const gliding =
			this.landingHold || this.glideFrame !== null || performance.now() < this.glideSettleUntil;
		this.container?.toggleAttribute(
			STICK_ATTRIBUTE,
			this.native && this.enabled && this.stick && !pressedRecently && !gliding
		);
	}
}

export function createStickToBottom(): StickToBottom {
	return new StickToBottom();
}
