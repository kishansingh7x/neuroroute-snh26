// Shared helpers for the ASCII field canvases (hero and footer mast).
// Everything is drawn on one 8 x 16 cell grid; colours come from CSS tokens.

export const CELL_W = 8;
export const CELL_H = 16;

export interface FieldPalette {
  glyph: [string, string, string, string];
  deep: string;
  accent: string;
  ink: string;
  ink2: string;
  muted: string;
  rule: string;
  error: string;
  success: string;
  paper: string;
  mono: string;
  display: string;
}

export function readPalette(el: Element): FieldPalette {
  const cs = getComputedStyle(el);
  const v = (name: string) => cs.getPropertyValue(name).trim();
  return {
    glyph: [v("--color-glyph-1"), v("--color-glyph-2"), v("--color-glyph-3"), v("--color-glyph-4")],
    deep: v("--color-accent-deep"),
    accent: v("--color-accent"),
    ink: v("--color-ink"),
    ink2: v("--color-ink-2"),
    muted: v("--color-muted"),
    rule: v("--color-rule-2"),
    error: v("--color-error"),
    success: v("--color-success"),
    paper: v("--color-paper"),
    mono: v("--font-outlier"),
    display: v("--font-display"),
  };
}

function hash(x: number, y: number): number {
  let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

/** Smooth value noise in [0, 1]. */
export function noise(x: number, y: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const xf = x - xi;
  const yf = y - yi;
  const u = xf * xf * (3 - 2 * xf);
  const w = yf * yf * (3 - 2 * yf);
  const a = hash(xi, yi);
  const b = hash(xi + 1, yi);
  const c = hash(xi, yi + 1);
  const d = hash(xi + 1, yi + 1);
  return a + (b - a) * u + (c - a) * w + (a - b - c + d) * u * w;
}

/**
 * Runs `draw(t)` at about 30 fps while the canvas is on screen.
 * Under reduced motion it draws one composed still. Returns a cleanup function.
 */
export function runField(
  canvas: HTMLCanvasElement,
  draw: (ctx: CanvasRenderingContext2D, width: number, height: number, t: number) => void,
  stillTime: number,
): () => void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return () => {};

  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  let width = 0;
  let height = 0;
  let raf = 0;
  let visible = true;
  let last = 0;
  const start = performance.now();

  const resize = () => {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = rect.width;
    height = rect.height;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (reduced.matches || !visible) draw(ctx, width, height, stillTime);
  };

  const frame = (now: number) => {
    raf = 0;
    if (!visible || reduced.matches) return;
    if (now - last >= 33) {
      last = now;
      draw(ctx, width, height, stillTime + (now - start) / 1000);
    }
    raf = requestAnimationFrame(frame);
  };

  const kick = () => {
    if (!raf && visible && !reduced.matches) raf = requestAnimationFrame(frame);
  };

  const ro = new ResizeObserver(resize);
  ro.observe(canvas);
  const io = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (visible) kick();
  });
  io.observe(canvas);
  const onMotion = () => {
    if (reduced.matches) draw(ctx, width, height, stillTime);
    else kick();
  };
  reduced.addEventListener("change", onMotion);

  resize();
  kick();

  return () => {
    if (raf) cancelAnimationFrame(raf);
    ro.disconnect();
    io.disconnect();
    reduced.removeEventListener("change", onMotion);
  };
}
