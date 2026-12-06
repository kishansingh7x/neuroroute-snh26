"use client";

import { useEffect, useRef } from "react";

import { CELL_H, CELL_W, noise, readPalette, runField, type FieldPalette } from "@/lib/asciiField";
import type { ConsoleView } from "@/components/ConsoleApp";

interface SiteFooterProps {
  onOpenView: (view: ConsoleView) => void;
}

const REPO_URL = "https://github.com/kishansingh7x/neuroroute-snh26";
const WORD_A = "Neuro";
const WORD_B = "Route";

interface MastCells {
  cols: number;
  rows: number;
  cover: Float32Array;
  splitRow: number;
  baseRow: number;
  wordEnd: number;
}

/** Rasterises the wordmark into per-cell coverage, one 4 x 8 sample block per 8 x 16 cell. */
function rasterise(width: number, height: number, display: string): MastCells {
  const cols = Math.max(1, Math.floor(width / CELL_W));
  const rows = Math.max(1, Math.floor(height / CELL_H));
  const sx = 4;
  const sy = 8;
  const off = document.createElement("canvas");
  off.width = cols * sx;
  off.height = rows * sy;
  const g = off.getContext("2d", { willReadFrequently: true });
  const cover = new Float32Array(cols * rows);
  if (!g) return { cols, rows, cover, splitRow: 0, baseRow: rows - 2, wordEnd: 0 };

  g.font = `600 100px ${display}`;
  const span = off.width * (width >= 900 ? 0.62 : 0.96);
  const widest = Math.max(g.measureText(WORD_A).width, g.measureText(WORD_B).width);
  const byWidth = (100 * span) / widest;
  const byHeight = (off.height - sy * 4) / 1.62;
  const size = Math.floor(Math.min(byWidth, byHeight));
  g.font = `600 ${size}px ${display}`;
  g.textBaseline = "alphabetic";
  g.fillStyle = "black";
  const baseline = Math.round(off.height - sy * 2.5);
  const lineH = Math.round(size * 0.84);
  g.fillText(WORD_A, 0, baseline - lineH);
  g.fillText(WORD_B, 0, baseline);
  const splitRow = Math.floor((baseline - lineH + size * 0.06) / sy);
  const wordEnd = Math.round(Math.max(g.measureText(WORD_A).width, g.measureText(WORD_B).width) / sx);

  const data = g.getImageData(0, 0, off.width, off.height).data;
  for (let cy = 0; cy < rows; cy++) {
    for (let cx = 0; cx < cols; cx++) {
      let sum = 0;
      for (let py = 0; py < sy; py++) {
        const row = (cy * sy + py) * off.width;
        for (let px = 0; px < sx; px++) sum += data[(row + cx * sx + px) * 4 + 3];
      }
      cover[cy * cols + cx] = sum / (sx * sy * 255);
    }
  }
  return { cols, rows, cover, splitRow, baseRow: Math.floor(baseline / sy), wordEnd };
}

function drawMast(ctx: CanvasRenderingContext2D, width: number, height: number, t: number, p: FieldPalette, cells: MastCells) {
  ctx.clearRect(0, 0, width, height);
  const { cols, rows, cover, splitRow, baseRow, wordEnd } = cells;
  ctx.font = `12px ${p.mono}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      const c = cover[y * cols + x];
      const cx = x * CELL_W + CELL_W / 2;
      const cy = y * CELL_H + CELL_H / 2;
      if (c > 0.08) {
        const shimmer = noise(x * 0.3 + t * 0.9, y * 0.4);
        const route = y > splitRow;
        let ch = ":";
        if (c > 0.8) ch = route ? "@" : "%";
        else if (c > 0.5) ch = shimmer > 0.55 ? "#" : "*";
        else if (c > 0.25) ch = "*";
        ctx.fillStyle = c > 0.5 ? (route ? p.deep : p.ink) : route ? p.glyph[2] : p.glyph[1];
        ctx.fillText(ch, cx, cy);
        continue;
      }
      // Answers leaving the router on the right of the wordmark, settling onto the baseline.
      if (x > wordEnd + 4 && y <= baseRow) {
        const along = (x - wordEnd) / Math.max(1, cols - wordEnd);
        const curve = baseRow - Math.round((1 - along) * (baseRow - 2) * 0.9);
        const d = Math.abs(y - curve);
        const flow = noise(x * 0.2 - t * 1.6, y * 0.5);
        const v = Math.exp(-(d * d) / 3) * (0.3 + 0.7 * flow);
        if (v < 0.18) continue;
        ctx.fillStyle = v > 0.55 ? p.glyph[3] : v > 0.35 ? p.glyph[2] : p.glyph[1];
        ctx.fillText(v > 0.6 ? "+" : v > 0.4 ? "=" : v > 0.28 ? "-" : ":", cx, cy);
      }
    }
  }

  // The baseline: a dotted hairline under the wordmark, one verified answer riding it.
  const by = (baseRow + 1) * CELL_H + CELL_H / 2;
  for (let x = 0; x < cols; x += 2) {
    ctx.fillStyle = p.glyph[1];
    ctx.fillText(".", x * CELL_W + CELL_W / 2, by);
  }
  if (width >= 900) {
    const label = "answer verified ✓";
    const lx = (cols - label.length - 6) * CELL_W;
    ctx.textAlign = "left";
    ctx.fillStyle = p.paper;
    ctx.fillRect(lx - 8, by - 8, label.length * 7.5 + 16, 16);
    ctx.fillStyle = p.accent;
    ctx.font = `13px ${p.mono}`;
    ctx.fillText(label, lx, by);
  }
}

export function SiteFooter({ onOpenView }: SiteFooterProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let stop = () => {};
    let cancelled = false;
    void document.fonts.ready.then(() => {
      if (cancelled) return;
      const palette = readPalette(canvas);
      let cells: MastCells | null = null;
      let key = "";
      stop = runField(
        canvas,
        (ctx, w, h, t) => {
          const k = `${Math.round(w)}x${Math.round(h)}`;
          if (k !== key || !cells) {
            cells = rasterise(w, h, palette.display);
            key = k;
          }
          drawMast(ctx, w, h, t, palette, cells);
        },
        6,
      );
    });
    return () => {
      cancelled = true;
      stop();
    };
  }, []);

  const go = (view: ConsoleView) => (e: React.MouseEvent<HTMLAnchorElement>) => {
    e.preventDefault();
    onOpenView(view);
  };

  return (
    <footer className="border-t border-(--color-rule) bg-(--color-paper)">
      <div className="shell grid grid-cols-1 gap-x-12 gap-y-6 pt-[clamp(40px,2rem+3vw,64px)] lg:grid-cols-[minmax(0,1fr)_minmax(0,2fr)]">
        <p className="font-(family-name:--font-display) text-[clamp(1.75rem,1.4rem+1vw,2rem)] leading-none font-semibold tracking-[-0.028em] text-(--color-ink)">
          NeuroRoute
        </p>
        <div className="flex flex-col gap-6">
          <p className="hero-lead leading-snug text-(--color-ink-2)">
            NeuroRoute is an inference router for SNH&apos;26, problem SNH-AI-02.
          </p>
          <nav aria-label="Footer" className="flex flex-wrap gap-x-8 gap-y-3 text-[16px] font-medium">
            <a href="?view=console" onClick={go("console")} className="footer-link">
              The console
            </a>
            <a href="?view=telemetry" onClick={go("telemetry")} className="footer-link">
              Telemetry
            </a>
            <a href="?view=benchmark" onClick={go("benchmark")} className="footer-link">
              Benchmark
            </a>
            <a href={REPO_URL} className="footer-link" target="_blank" rel="noreferrer">
              Source on GitHub
            </a>
          </nav>
        </div>
      </div>
      <div className="shell pt-[clamp(32px,1.5rem+2vw,48px)] pb-[max(32px,env(safe-area-inset-bottom))]">
        <canvas ref={canvasRef} aria-hidden className="block aspect-[3/2] w-full lg:aspect-[12/5]" />
      </div>
    </footer>
  );
}
