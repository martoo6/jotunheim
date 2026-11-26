import type { Gpu } from "vgpu";
import { createFluid, prepareFluid, resizeFluid, stepFluid, renderFluid, uploadTextInk, destroyFluid, type Fluid } from "./fluid";
import { installStirInput, rasterizeTextInk } from "./text";

export type Renderer = {
  ready: Promise<void>;
  dispose: () => void;
};

export function start(canvas: HTMLCanvasElement): Renderer {
  let disposed = false;
  let raf = 0;
  let cleanupInput: (() => void) | undefined;
  let gpuRef: Gpu | null = null;
  let fluidRef: Fluid | null = null;

  const ready = (async () => {
    const vgpu = await import("vgpu");
    const gpu = await vgpu.init();
    if (disposed) {
      gpu.dispose();
      return;
    }
    gpuRef = gpu;

    const output = vgpu.surface(gpu, canvas, { dpr: [1, 2] });
    const fluid = createFluid(gpu);
    fluidRef = fluid;
    await prepareFluid(fluid, output);

    await document.fonts.ready;
    uploadTextInk(fluid, rasterizeTextInk("JOTUNHEIM"));

    // Warm the wordmark in before the first paint.
    for (let i = 0; i < 30; i++) stepFluid(fluid);

    const stir = installStirInput(canvas);
    cleanupInput = () => stir.dispose();

    let accumulator = 0;
    let last = performance.now();
    const STEP = 1 / 60;

    const tick = (now: number) => {
      if (disposed) return;
      raf = requestAnimationFrame(tick);
      if (document.hidden) {
        last = now;
        return;
      }
      accumulator += Math.min(0.1, (now - last) / 1000);
      last = now;
      let steps = 0;
      while (accumulator >= STEP && steps < 2) {
        stepFluid(fluid, stir);
        accumulator -= STEP;
        steps++;
      }
      if (steps > 0) renderFluid(fluid, output);
    };
    raf = requestAnimationFrame(tick);

    output.onResize(() => {
      resizeFluid(fluid, output);
      renderFluid(fluid, output);
    });
  })().catch((error) => {
    cleanupInput?.();
    throw error;
  });

  return {
    ready,
    dispose() {
      disposed = true;
      cancelAnimationFrame(raf);
      cleanupInput?.();
      ready
        .then(() => {
          fluidRef && destroyFluid(fluidRef);
          gpuRef?.dispose();
          fluidRef = null;
          gpuRef = null;
        })
        .catch(() => {});
    },
  };
}
