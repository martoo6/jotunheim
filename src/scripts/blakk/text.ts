import type { StirInput } from "./pointer-input";

export const DYE_W = 512;
export const DYE_H = 288;

/**
 * Rasterizes the wordmark into a per-dye-cell ink density field (solver space:
 +Y up, so rows are flipped from canvas space).
 */
export function rasterizeTextInk(text: string): Float32Array {
  const ink = new Float32Array(DYE_W * DYE_H);
  const canvas = document.createElement("canvas");
  canvas.width = DYE_W;
  canvas.height = DYE_H;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return ink;

  const family = "'Geist Variable', Geist, system-ui, sans-serif";
  let size = 100;
  ctx.font = `800 ${size}px ${family}`;
  const measured = ctx.measureText(text).width;
  const maxWidth = DYE_W * 0.82;
  if (measured > 0) size = Math.floor(size * (maxWidth / measured));
  size = Math.min(size, 128);
  ctx.font = `800 ${size}px ${family}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#fff";
  ctx.fillText(text, DYE_W / 2, DYE_H / 2);

  const data = ctx.getImageData(0, 0, DYE_W, DYE_H).data;
  for (let y = 0; y < DYE_H; y++) {
    // Flip rows: canvas y grows downward, solver +Y grows upward.
    const srcRow = DYE_H - 1 - y;
    for (let x = 0; x < DYE_W; x++) {
      const alpha = data[(srcRow * DYE_W + x) * 4 + 3] / 255;
      ink[y * DYE_W + x] = alpha;
    }
  }
  return ink;
}

export type { StirInput };
export { installStirInput } from "./pointer-input";
