// The hero field: queries as ASCII ribbons running the full width of the hero.
// Left of the pre-router gate a ribbon is raw (an ASCII ramp) and wanders; at the gate it
// tightens onto its route's row and continues to the right edge as braille. Query packets ride
// the ribbons and turn into their route's name as they cross the gate. A low-confidence answer
// is sent back right to left to the gate and re-routed to the frontier tier.
// One canvas, an 8 x 16 cell, glyphs blitted from a pre-rendered atlas. The pointer bends and
// brightens the ribbons near it. About 30 fps, paused off screen, one still under reduced motion.

import { CELL_H as CH, CELL_W as CW, noise, readPalette, type FieldPalette } from "@/lib/asciiField";

const RAMP = [" ", ".", ":", "-", "=", "+", "*", "#", "%", "@"];
const BRAILLE = [" ", "⠁", "⠃", "⠇", "⡇", "⣇", "⣧", "⣷", "⣿", "⣿"];
const GATE_LINE = "┊";
const GATE_CROSS = "┼";
const GATE_TOP = "┬";
const GATE_BOTTOM = "┴";
/** Density level (1..9) to tint index: pale at a ribbon's edge, deep cobalt in its core. */
const TINT_OF = [0, 0, 0, 1, 1, 2, 3, 3, 4, 4];
const FLASH_TINT = 5;

interface LaneSpec {
  raw: string;
  label: string;
  escalate?: boolean;
}

// One lane per route out of the pre-router (node ids from the backend DAG).
const LANES: LaneSpec[] = [
  { raw: '{"domain":"factual_qa"}', label: "tier_1_small" },
  { raw: '{"domain":"rag_multihop"}', label: "crag_rag" },
  { raw: '{"domain":"factual_qa","hops":2}', label: "tier_2_mid", escalate: true },
  { raw: '{"domain":"math_symbolic"}', label: "math_tool" },
  { raw: '{"domain":"multimodal_high_risk"}', label: "multimodal_vision" },
];
const REROUTE_LABEL = "tier_3_frontier";
const RETURN_LABEL = "escalate";

type PacketKind = "query" | "return" | "reroute";
type PacketState = "run" | "hold" | "deliver";

interface Packet {
  lane: number;
  kind: PacketKind;
  x: number;
  speed: number;
  raw: string;
  label: string;
  state: PacketState;
  since: number;
  alpha: number;
  escalate: boolean;
}

export function startHeroField(
  hero: HTMLElement,
  canvas: HTMLCanvasElement,
  calmEls: () => (HTMLElement | null)[],
): () => void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return () => {};
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  const nb = LANES.length;
  let p: FieldPalette = readPalette(canvas);

  let W = 0;
  let H = 0;
  let cols = 0;
  let rows = 0;
  let dpr = 1;
  let wide = true;
  let gate = 0;
  let gTop = 0;
  let gBot = 0;
  let laneRow: number[] = [];
  let yLeft: number[] = [];
  let yGate: number[] = [];
  let YC = new Float32Array(0);
  let SG = new Float32Array(0);
  let AM = new Float32Array(0);
  let CALM = new Float32Array(0);
  let sheet: HTMLCanvasElement | null = null;
  let glyphIndex = new Map<string, number>();

  const pointer = { x: -1e4, y: -1e4, tx: -1e4, ty: -1e4, k: 0, tk: 0 };
  let packets: Packet[] = [];
  const laneNext: number[] = new Array(nb).fill(0);
  const flash: number[] = new Array(nb).fill(-9);
  let spawned = 0;
  let clock = 0;
  let last = 0;
  let raf = 0;
  let running = false;
  let visible = true;

  /* One sheet of every glyph in every tint, so a frame is only drawImage calls. */
  function buildAtlas() {
    const glyphs = [...new Set([...RAMP.slice(1), ...BRAILLE.slice(1), GATE_LINE, GATE_CROSS, GATE_TOP, GATE_BOTTOM])];
    const tints = [p.glyph[0], p.glyph[1], p.glyph[2], p.glyph[3], p.deep, p.accent];
    const s = document.createElement("canvas");
    s.width = glyphs.length * CW * dpr;
    s.height = tints.length * CH * dpr;
    const g = s.getContext("2d");
    glyphIndex = new Map(glyphs.map((ch, i) => [ch, i]));
    if (!g) return null;
    g.font = `${12 * dpr}px ${p.mono}`;
    g.textAlign = "center";
    g.textBaseline = "middle";
    tints.forEach((tint, ti) => {
      g.fillStyle = tint;
      glyphs.forEach((ch, gi) => g.fillText(ch, (gi * CW + CW / 2) * dpr, (ti * CH + CH / 2) * dpr));
    });
    return s;
  }

  function blit(ch: string, tint: number, x: number, y: number) {
    const gi = glyphIndex.get(ch);
    if (gi === undefined || !sheet || !ctx) return;
    ctx.drawImage(sheet, gi * CW * dpr, tint * CH * dpr, CW * dpr, CH * dpr, x * CW, y * CH, CW, CH);
  }

  function layout() {
    const r = hero.getBoundingClientRect();
    W = Math.round(r.width);
    H = Math.round(r.height);
    if (!W || !H || !ctx) return;
    wide = W >= 900;
    dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    cols = Math.ceil(W / CW);
    rows = Math.ceil(H / CH);
    p = readPalette(canvas);
    sheet = buildAtlas();

    gate = wide ? Math.round(cols * 0.6) : cols - 4;
    gTop = Math.round(rows * (wide ? 0.22 : 0.56));
    gBot = Math.round(rows * (wide ? 0.84 : 0.94));
    laneRow = LANES.map((_, i) => gTop + 2 + Math.round(((gBot - gTop - 4) * i) / (nb - 1)));
    yGate = laneRow.map((row) => row * CH + CH / 2);
    yLeft = [0.1, 0.92, 0.42, 0.64, 0.98].map((f) => f * H);
    YC = new Float32Array(nb * cols);
    SG = new Float32Array(nb * cols);
    AM = new Float32Array(nb * cols);

    /* Calm patch: the field fades under the headline, the copy and the legend. */
    CALM = new Float32Array(cols * rows);
    const boxes = calmEls()
      .filter((el): el is HTMLElement => !!el)
      .map((el) => {
        const b = el.getBoundingClientRect();
        return { l: b.left - r.left, t: b.top - r.top, r: b.right - r.left, b: b.bottom - r.top };
      });
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const px = x * CW + CW / 2;
        const py = y * CH + CH / 2;
        let calm = 0;
        for (const b of boxes) {
          const dx = Math.max(b.l - px, 0, px - b.r);
          const dy = Math.max(b.t - py, 0, py - b.b);
          const d = Math.hypot(dx, dy);
          calm = Math.max(calm, d <= 8 ? 1 : Math.max(0, 1 - (d - 8) / 48));
        }
        CALM[y * cols + x] = calm;
      }
    }
  }

  function bands(t: number) {
    const k = pointer.k;
    const R = 190;
    for (let i = 0; i < nb; i++) {
      for (let c = 0; c < cols; c++) {
        const px = c * CW + CW / 2;
        const j = i * cols + c;
        let yc: number;
        let sg: number;
        let am: number;
        if (c < gate) {
          let s = Math.max(0, Math.min(1, (px - gate * CW * 0.25) / (gate * CW * 0.65)));
          s = s * s * (3 - 2 * s);
          const wave = (noise((px - t * 24) / 240, i * 3.7 + 0.5) - 0.5) * 2 * 90 * (1 - s);
          yc = yLeft[i] + (yGate[i] - yLeft[i]) * s + wave;
          sg = (1 - s) * (22 + 18 * noise((px - t * 38) / 170, i * 5.1 + 9)) + s * 8;
          am = Math.min(1, 0.45 + 0.7 * noise((px - t * 46) / 140, i * 7.3 + 3));
          am = am * (1 - s * 0.2) + s * 0.3;
        } else {
          yc = yGate[i];
          sg = 6.5;
          am = 0.38 + 0.12 * Math.sin((px - t * 64) / 44 + i);
        }
        if (k > 0.01) {
          const dx = px - pointer.x;
          const dy = yc - pointer.y;
          const d = Math.hypot(dx, dy);
          if (d < R) {
            const f = (1 - d / R) ** 2 * k;
            yc += (dy >= 0 ? 1 : -1) * f * 44;
            am = Math.min(1, am * (1 + f * 0.7));
          }
        }
        YC[j] = yc;
        SG[j] = sg;
        AM[j] = am;
      }
    }
  }

  const rowAt = (lane: number, col: number) =>
    Math.round(YC[lane * cols + Math.max(0, Math.min(cols - 1, col))] / CH - 0.5);

  function make(lane: number, kind: PacketKind, x: number, now: number): Packet {
    const spec = LANES[lane];
    const label = kind === "return" ? RETURN_LABEL : kind === "reroute" ? REROUTE_LABEL : spec.label;
    return {
      lane,
      kind,
      x,
      speed: kind === "return" ? -24 : kind === "reroute" ? 17 : 12 + (lane % 3) * 2.5,
      raw: kind === "query" ? spec.raw : label,
      label,
      state: "run",
      since: now,
      alpha: 1,
      escalate: kind === "query" && !!spec.escalate,
    };
  }

  /* The opening frame, and the still under reduced motion: every stage of a route on screen. */
  function seed() {
    packets = [];
    spawned = 0;
    if (!cols) return;
    const span = cols - gate;
    const at = (lane: number, kind: PacketKind, x: number) => packets.push(make(lane, kind, x, 0));
    at(0, "query", gate - 14);
    at(1, "query", gate + Math.round(span * 0.3));
    at(2, "return", gate + Math.round(span * 0.25));
    at(3, "query", Math.round(gate * 0.35));
    at(4, "query", gate + Math.round(span * 0.55));
    for (let i = 0; i < nb; i++) laneNext[i] = clock + 2.5 + i * 1.3;
  }

  function spawn(now: number) {
    for (let i = 0; i < nb; i++) {
      if (now < laneNext[i]) continue;
      if (packets.some((q) => q.lane === i && q.kind === "query" && q.x < 6)) {
        laneNext[i] = now + 0.6;
        continue;
      }
      packets.push(make(i, "query", -LANES[i].raw.length - 6, now));
      spawned += 1;
      laneNext[i] = now + 4.2 + ((spawned * 1.7 + i * 1.3) % 4.5);
    }
  }

  function step(dt: number, now: number) {
    const next: Packet[] = [];
    for (const q of packets) {
      const len = q.kind === "query" ? q.raw.length : q.label.length;
      if (q.state === "run") {
        q.x += q.speed * dt;
        if (q.kind === "query" && !wide && q.x + len >= gate) {
          flash[q.lane] = now;
          continue;
        }
        if (q.escalate && q.x >= gate + (cols - gate) * 0.36) {
          q.state = "hold";
          q.since = now;
        } else if (q.kind === "return" && q.x <= gate + 1) {
          flash[q.lane] = now;
          next.push(make(q.lane, "reroute", gate + 1, now));
          continue;
        } else if (q.speed > 0 && q.x + Math.max(len, q.label.length) + 3 >= cols - 2) {
          q.state = "deliver";
          q.since = now;
        }
        if (q.kind === "query" && Math.floor(q.x + len) === gate) flash[q.lane] = now;
      } else if (q.state === "hold") {
        if (now - q.since > 1.1) {
          next.push(make(q.lane, "return", q.x, now));
          q.state = "deliver";
          q.since = now - 0.9;
        }
      } else if (q.state === "deliver") {
        q.alpha = Math.max(0, 1 - (now - q.since - 0.9) / 0.6);
        if (q.alpha <= 0) continue;
      }
      next.push(q);
    }
    packets = next;
    spawn(now);
  }

  function text(ch: string, col: number, row: number, color: string, alpha: number) {
    if (!ctx || col < 0 || col >= cols || row < 0 || row >= rows || alpha <= 0.02) return;
    ctx.globalAlpha = Math.min(1, alpha);
    ctx.fillStyle = color;
    ctx.fillText(ch, col * CW + 0.5, row * CH + CH / 2 + 1);
  }

  function drawPacket(q: Packet, now: number) {
    if (!ctx) return;
    const x0 = Math.floor(q.x);
    const typed = q.kind !== "query";
    const len = typed ? q.label.length : q.raw.length;
    const head = Math.min(cols - 1, x0 + len - 1);
    const row = head >= gate || typed ? laneRow[q.lane] : rowAt(q.lane, head);
    let calm = 0;
    for (let c = Math.max(0, x0); c < Math.min(cols, x0 + len); c++) calm = Math.max(calm, CALM[row * cols + c] ?? 0);
    const enter = Math.max(0, Math.min(1, (x0 + len) / (len + 4))) ** 2;
    const a = (1 - calm * 0.92) * enter * q.alpha;
    if (a <= 0.02) return;
    ctx.textAlign = "left";

    const tone = q.kind === "return" || (q.state === "hold" && Math.floor(now * 6) % 2 === 0) ? p.error : p.ink;

    // Trail: behind a forward packet, ahead-of-gate dashes behind a return.
    if (q.speed >= 0) {
      ctx.font = `400 13.333px ${p.mono}`;
      for (let j = 1; j <= 9; j++) {
        const c = x0 - j;
        if (c < 0) break;
        const right = c >= gate;
        const ch = right ? (j < 6 ? "─" : "╌") : j < 3 ? "=" : j < 6 ? "-" : "·";
        text(ch, c, row, right ? p.accent : p.glyph[3], (1 - j / 10) * a);
      }
    } else {
      ctx.font = `400 13.333px ${p.mono}`;
      for (let j = 0; j < 8; j++) {
        const c = x0 + len + j;
        text(j < 4 ? "╌" : "┄", c, row, p.error, (1 - j / 9) * a);
      }
    }

    // Body: raw characters left of the gate, the route's name once they cross it.
    for (let i = 0; i < len; i++) {
      const c = x0 + i;
      if (c < 0 || c >= cols) continue;
      if (!typed && c < gate) {
        ctx.font = `400 13.333px ${p.mono}`;
        text(q.raw[i], c, row, p.accent, a);
      } else if (i < q.label.length) {
        ctx.font = `500 13.333px ${p.mono}`;
        text(q.label[i], c, row, tone, a);
      }
    }

    // Outcome after the name: the confidence verdict.
    const after = x0 + q.label.length + 1;
    if (q.state === "hold") {
      ctx.font = `500 13.333px ${p.mono}`;
      const msg = "low margin";
      for (let i = 0; i < msg.length; i++) text(msg[i], after + i, row, p.error, a);
    } else if (q.state === "deliver" && q.kind !== "return" && !q.escalate) {
      ctx.font = `500 13.333px ${p.mono}`;
      text("✓", after, row, p.success, a);
    }
    ctx.globalAlpha = 1;
  }

  function caption(s: string, col: number, row: number, align: "center" | "right") {
    if (!ctx) return;
    const start = align === "center" ? col - Math.floor(s.length / 2) : col - s.length + 1;
    ctx.globalAlpha = 1;
    ctx.fillStyle = p.paper;
    ctx.fillRect((start - 1) * CW, row * CH, (s.length + 2) * CW, CH);
    ctx.fillStyle = p.ink2;
    ctx.textAlign = "left";
    ctx.font = `500 13.333px ${p.mono}`;
    for (let i = 0; i < s.length; i++) ctx.fillText(s[i], (start + i) * CW + 0.5, row * CH + CH / 2 + 1);
  }

  function draw(now: number) {
    if (!ctx || !cols) return;
    ctx.clearRect(0, 0, W, H);
    bands(now);
    const k = pointer.k;
    for (let y = 1; y < rows - 1; y++) {
      const cy = y * CH + CH / 2;
      for (let x = 1; x < cols - 1; x++) {
        const calm = CALM[y * cols + x];
        if (x === gate) {
          if (y >= gTop && y <= gBot) {
            const lane = laneRow.indexOf(y);
            const ch = y === gTop ? GATE_TOP : y === gBot ? GATE_BOTTOM : lane >= 0 ? GATE_CROSS : GATE_LINE;
            ctx.globalAlpha = 1;
            blit(ch, lane >= 0 && now - flash[lane] < 0.5 ? FLASH_TINT : 4, x, y);
          }
          continue;
        }
        let v = 0;
        for (let i = 0; i < nb; i++) {
          const j = i * cols + x;
          const d = cy - YC[j];
          const sg = SG[j];
          if (d > 3 * sg || d < -3 * sg) continue;
          const b = AM[j] * Math.exp(-(d * d) / (2 * sg * sg));
          if (b > v) v = b;
        }
        v *= 1 - calm * 0.93;
        if (v < 0.09) {
          // Background drift, moving right to left, on the raw side only.
          if (x < gate - 2 && calm < 0.5) {
            const w = noise((x * CW + now * 22) / 150, y * 0.42 + 11);
            if (w > 0.7) {
              ctx.globalAlpha = 0.75 * (1 - calm);
              blit(RAMP[1 + Math.min(2, Math.floor(((w - 0.7) / 0.3) * 3))], 0, x, y);
            }
          }
          continue;
        }
        const lv = Math.min(9, 1 + Math.floor(((v - 0.09) / 0.91) * 9));
        let tint = TINT_OF[lv];
        if (k > 0.01) {
          const dx = x * CW - pointer.x;
          const dy = y * CH - pointer.y;
          if (dx * dx + dy * dy < 16000 * k) tint = Math.min(FLASH_TINT, tint + 1);
        }
        const ch = x > gate ? BRAILLE[lv] : RAMP[lv];
        if (ch === " ") continue;
        ctx.globalAlpha = (1 - calm * 0.7) * (x < 8 ? (x + 1) / 9 : 1);
        blit(ch, tint, x, y);
      }
    }
    ctx.globalAlpha = 1;
    if (wide) {
      caption("pre-router", gate, gTop - 1, "center");
      caption("verified answers", cols - 3, gTop - 1, "right");
    } else {
      caption("router", gate - 3, gTop - 1, "center");
    }
    for (const q of packets) drawPacket(q, now);
  }

  function frame(ms: number) {
    raf = 0;
    if (!running) return;
    const now = ms / 1000;
    const dt = Math.min(0.1, now - (last || now));
    if (dt >= 1 / 32 || !last) {
      last = now;
      clock += dt;
      pointer.k += (pointer.tk - pointer.k) * 0.12;
      pointer.x += (pointer.tx - pointer.x) * 0.18;
      pointer.y += (pointer.ty - pointer.y) * 0.18;
      step(dt, clock);
      draw(clock);
    }
    raf = requestAnimationFrame(frame);
  }

  function start() {
    if (running || reduce.matches || !visible) return;
    running = true;
    last = 0;
    raf = requestAnimationFrame(frame);
  }
  function stop() {
    running = false;
    if (raf) cancelAnimationFrame(raf);
    raf = 0;
  }
  function still() {
    stop();
    seed();
    pointer.k = 0;
    draw(6);
  }

  const onMove = (e: PointerEvent) => {
    const r = canvas.getBoundingClientRect();
    pointer.tx = e.clientX - r.left;
    pointer.ty = e.clientY - r.top;
    pointer.tk = 1;
    if (pointer.x < -1000) {
      pointer.x = pointer.tx;
      pointer.y = pointer.ty;
    }
  };
  const onLeave = () => {
    pointer.tk = 0;
  };
  hero.addEventListener("pointermove", onMove, { passive: true });
  hero.addEventListener("pointerleave", onLeave);

  const io = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (visible) start();
    else stop();
  });
  io.observe(hero);

  let rz = 0;
  const ro = new ResizeObserver(() => {
    cancelAnimationFrame(rz);
    rz = requestAnimationFrame(() => {
      layout();
      if (reduce.matches || !running) still();
    });
  });
  ro.observe(hero);

  const onMotion = () => (reduce.matches ? still() : start());
  reduce.addEventListener("change", onMotion);

  clock = 6;
  layout();
  seed();
  if (reduce.matches) still();
  else {
    draw(clock);
    start();
  }

  return () => {
    stop();
    cancelAnimationFrame(rz);
    io.disconnect();
    ro.disconnect();
    reduce.removeEventListener("change", onMotion);
    hero.removeEventListener("pointermove", onMove);
    hero.removeEventListener("pointerleave", onLeave);
  };
}
