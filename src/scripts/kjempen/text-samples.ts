const SAMPLE_W = 960;
const SAMPLE_H = 240;

export type TextSamples = {
  /** Raw canvas-space sample points (px, y down). */
  points: [number, number][];
  /** Measured glyph bounding box in canvas px. */
  width: number;
  fontPx: number;
};

export function sampleWordmark(text: string): TextSamples {
  const canvas = document.createElement("canvas");
  canvas.width = SAMPLE_W;
  canvas.height = SAMPLE_H;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return { points: [], width: 1, fontPx: 100 };

  const family = "'Geist Variable', Geist, system-ui, sans-serif";
  let fontPx = 150;
  ctx.font = `800 ${fontPx}px ${family}`;
  const measured = ctx.measureText(text).width;
  const maxWidth = SAMPLE_W * 0.88;
  if (measured > 0) fontPx = Math.floor(fontPx * (maxWidth / measured));
  ctx.font = `800 ${fontPx}px ${family}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#fff";
  ctx.fillText(text, SAMPLE_W / 2, SAMPLE_H / 2);

  const width = Math.ceil(ctx.measureText(text).width);
  const data = ctx.getImageData(0, 0, SAMPLE_W, SAMPLE_H).data;
  const points: [number, number][] = [];
  for (let y = 0; y < SAMPLE_H; y++) {
    for (let x = 0; x < SAMPLE_W; x++) {
      if (data[(y * SAMPLE_W + x) * 4 + 3] > 140) {
        points.push([x, y]);
      }
    }
  }
  return { points, width, fontPx };
}

/**
 * Picks `count` particles from the sample points and writes them as world-space
 * targets plus scattered origins into a Float32Array with the State layout
 * (stride 12): pos, vel, origin, target, seed, pad×3.
 */
export function buildState(
  samples: TextSamples,
  count: number,
  aspect: number,
  rand: () => number = Math.random,
): Float32Array {
  const state = new Float32Array(count * 12);
  const worldPerPixel = Math.min(
    3.6 / SAMPLE_H,
    (10 * aspect * 0.86) / Math.max(1, samples.width),
  );
  const centerX = SAMPLE_W / 2;
  const centerY = SAMPLE_H / 2;
  const n = samples.points.length;

  for (let i = 0; i < count; i++) {
    const o = i * 12;
    const p = n > 0 ? samples.points[Math.floor(rand() * n)] : [centerX, centerY];
    const tx = ((p[0]! + (rand() - 0.5) * 2.4) - centerX) * worldPerPixel;
    const ty = (centerY - (p[1]! + (rand() - 0.5) * 2.4)) * worldPerPixel;

    // Scatter origins: a wide ring around the viewport.
    const angle = rand() * Math.PI * 2;
    const radius = 7 + rand() * 6;
    const ox = Math.cos(angle) * radius * aspect * 0.8;
    const oy = Math.sin(angle) * radius;

    state[o] = ox;
    state[o + 1] = oy;
    state[o + 2] = 0;
    state[o + 3] = 0;
    state[o + 4] = ox;
    state[o + 5] = oy;
    state[o + 6] = tx; // goal
    state[o + 7] = ty;
    state[o + 8] = rand();
    state[o + 9] = 0;
    state[o + 10] = 0;
    state[o + 11] = 0;
  }
  return state;
}
