/**
 * Bindruner — seeded bind-rune sigils on Canvas 2D.
 * Every rune is a pure function of its integer seed, so N° 24 always cuts
 * the same mark. Click a rune to cut a new one; the hero's seed lives in the URL.
 */

function xmur3(str: string) {
  let h = 1779033703 ^ str.length;
  for (let i = 0; i < str.length; i++) {
    h = Math.imul(h ^ str.charCodeAt(i), 3432918353);
    h = (h << 13) | (h >>> 19);
  }
  return () => {
    h = Math.imul(h ^ (h >>> 16), 2246822507);
    h = Math.imul(h ^ (h >>> 13), 3266489909);
    h ^= h >>> 16;
    return h >>> 0;
  };
}

function mulberry32(a: number) {
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export type Stroke = {
  points: [number, number][];
  closed: boolean;
  accent: boolean;
};

type BranchKind = "chevron" | "diamond" | "bar" | "halfstave" | "triangle" | "cross";

export function generateRune(seed: number): Stroke[] {
  const rng = mulberry32(xmur3(String(seed))());
  const strokes: Stroke[] = [];
  const lean = (rng() - 0.5) * 0.12;
  const topX = 0.5 - lean / 2;
  const botX = 0.5 + lean / 2;
  strokes.push({
    points: [
      [topX, 0.1],
      [botX, 0.9],
    ],
    closed: false,
    accent: false,
  });

  const kinds: BranchKind[] = ["chevron", "diamond", "bar", "halfstave", "triangle", "cross"];
  // Shuffle.
  for (let i = kinds.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [kinds[i], kinds[j]] = [kinds[j]!, kinds[i]!];
  }
  const branchCount = 2 + Math.floor(rng() * 3); // 2–4 branches
  const heights = [0.22, 0.38, 0.54, 0.7, 0.82]
    .map((h) => ({ h, r: rng() }))
    .sort((a, b) => a.r - b.r)
    .map((x) => x.h)
    .slice(0, branchCount);

  const accentIndex = 1 + Math.floor(rng() * branchCount);
  let branch = 0;
  for (const at of heights) {
    const y = topX + (botX - topX) * ((at - 0.1) / 0.8);
    const kind = kinds[branch % kinds.length]!;
    const accent = branch === accentIndex;
    const s = 0.1 + rng() * 0.1; // branch size
    const dir = rng() > 0.5 ? 1 : -1;
    switch (kind) {
      case "chevron":
        strokes.push({
          points: [
            [0.5 - s, y + dir * s],
            [0.5, y],
            [0.5 + s, y + dir * s],
          ],
          closed: false,
          accent,
        });
        break;
      case "diamond":
        strokes.push({
          points: [
            [0.5, y - s],
            [0.5 + s * 0.7, y],
            [0.5, y + s],
            [0.5 - s * 0.7, y],
          ],
          closed: true,
          accent,
        });
        break;
      case "bar":
        strokes.push({
          points: [
            [0.5 - s * 1.2, y],
            [0.5 + s * 1.2, y],
          ],
          closed: false,
          accent,
        });
        break;
      case "halfstave":
        strokes.push({
          points: [
            [0.5, y],
            [0.5 + dir * s * 1.3, y - s * 1.4],
          ],
          closed: false,
          accent,
        });
        break;
      case "triangle":
        strokes.push({
          points: [
            [0.5, y + dir * s * 1.4],
            [0.5 + s, y - dir * s * 0.5],
            [0.5 - s, y - dir * s * 0.5],
          ],
          closed: true,
          accent,
        });
        break;
      case "cross":
        strokes.push({
          points: [
            [0.5 - s, y - s],
            [0.5 + s, y + s],
          ],
          closed: false,
          accent,
        });
        strokes.push({
          points: [
            [0.5 + s, y - s],
            [0.5 - s, y + s],
          ],
          closed: false,
          accent,
        });
        break;
    }
    branch++;
  }
  return strokes;
}

const INK = "#16130e";
const ACCENT = "#8a2323";
const reduced = () =>
  typeof window.matchMedia === "function" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function pathLength(stroke: Stroke): number {
  let len = 0;
  for (let i = 1; i < stroke.points.length; i++) {
    len += Math.hypot(stroke.points[i]![0]! - stroke.points[i - 1]![0]!, stroke.points[i]![1]! - stroke.points[i - 1]![1]!);
  }
  return len;
}

function strokePath(ctx: CanvasRenderingContext2D, stroke: Stroke): void {
  ctx.beginPath();
  ctx.moveTo(stroke.points[0]![0]!, stroke.points[0]![1]!);
  for (let i = 1; i < stroke.points.length; i++) {
    ctx.lineTo(stroke.points[i]![0]!, stroke.points[i]![1]!);
  }
  if (stroke.closed) ctx.closePath();
}

export function mountRune(
  canvas: HTMLCanvasElement,
  seed: number,
  options: { animate?: boolean; onSeed?: (seed: number) => void } = {},
): () => void {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, rect.width);
  const h = Math.max(1, rect.height);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  if (!ctx) return () => {};
  ctx.scale(dpr, dpr);
  ctx.lineWidth = Math.max(2.4, w * 0.028);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  let strokes = generateRune(seed);
  let raf = 0;

  const drawAll = (progress: number) => {
    ctx.clearRect(0, 0, w, h);
    const total = strokes.reduce((sum, s) => sum + pathLength(s), 0);
    let budget = total * progress;
    for (const stroke of strokes) {
      const len = pathLength(stroke);
      if (budget <= 0) break;
      const t = Math.min(1, budget / len);
      budget -= len;
      ctx.strokeStyle = stroke.accent ? ACCENT : INK;
      ctx.setLineDash([len, len]);
      ctx.lineDashOffset = len * (1 - t);
      strokePath(ctx, stroke);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  };

  const animate = options.animate !== false && !reduced();
  if (!animate) {
    drawAll(1);
  } else {
    const start = performance.now();
    const DURATION = 1100;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / DURATION);
      drawAll(1 - Math.pow(1 - t, 3));
      if (t < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
  }

  const regenerate = () => {
    const next = 1 + Math.floor(Math.random() * 999);
    strokes = generateRune(next);
    options.onSeed?.(next);
    if (animate) {
      cancelAnimationFrame(raf);
      const start = performance.now();
      const tick = (now: number) => {
        const t = Math.min(1, (now - start) / DURATION);
        drawAll(1 - Math.pow(1 - t, 3));
        if (t < 1) raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    } else {
      drawAll(1);
    }
  };
  canvas.addEventListener("click", regenerate);
  canvas.style.cursor = "pointer";
  canvas.setAttribute("role", "img");

  return () => {
    cancelAnimationFrame(raf);
    canvas.removeEventListener("click", regenerate);
  };
}
