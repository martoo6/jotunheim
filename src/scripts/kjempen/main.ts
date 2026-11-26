import {
  clock,
  compute,
  draw,
  effect,
  frame,
  frameLoop,
  init,
  sampler,
  storage,
  surface,
  target,
  type Frame,
  type Gpu,
  type Surface,
  type Target,
} from "vgpu";
import simulateWgsl from "./simulate.wgsl";
import pointsWgsl from "./points.wgsl";
import brightWgsl from "@/scripts/webgpu/bright.wgsl";
import blurWgsl from "@/scripts/webgpu/blur.wgsl";
import compositeWgsl from "@/scripts/webgpu/composite.wgsl";
import { sampleWordmark, buildState } from "./text-samples";

const MAX_DPR = 1.75;
const WORKGROUP = 64;
const CLEAR = [0, 0, 0, 1] as const;
const SCENE_FORMAT = "rgba16float" as const;
const WORLD_HEIGHT = 10;
const ADDITIVE = {
  color: { src: "src-alpha", dst: "one" },
  alpha: { src: "one", dst: "one-minus-src-alpha" },
} as const;

type BloomTargets = { scene: Target; bloomA: Target; bloomB: Target };

function createTargets(size: readonly [number, number]): BloomTargets {
  const half: [number, number] = [
    Math.max(1, Math.round(size[0] / 2)),
    Math.max(1, Math.round(size[1] / 2)),
  ];
  return {
    scene: target(gpu!, { size: [...size] as [number, number], format: SCENE_FORMAT }),
    bloomA: target(gpu!, { size: half, format: SCENE_FORMAT }),
    bloomB: target(gpu!, { size: half, format: SCENE_FORMAT }),
  };
}

function destroyTargets(targets: BloomTargets): void {
  targets.scene.color.destroy();
  targets.bloomA.color.destroy();
  targets.bloomB.color.destroy();
}

export type Renderer = {
  ready: Promise<void>;
  dispose: () => void;
};

export function start(canvas: HTMLCanvasElement): Renderer {
  let disposed = false;
  let gpu: Gpu | undefined;
  let output: Surface | undefined;
  let targets: BloomTargets | undefined;
  let stopLoop: (() => void) | undefined;
  let observer: ResizeObserver | undefined;
  const cleanups: (() => void)[] = [];

  const initialize = async () => {
    // The point draw reads particle state from a vertex-stage storage buffer.
    const context = await init({
      requiredLimits: { maxStorageBuffersInVertexStage: 1 },
    });
    if (disposed) {
      context.dispose();
      return;
    }
    gpu = context;
    output = surface(gpu, canvas, { dpr: [1, MAX_DPR] });

    const reducedMotion =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const params = {
      time: 0,
      dt: 1 / 60,
      aspect: 1,
      pointer: [0, 99],
      pointerStrength: 0,
      windAmp: 0.4,
    };
    const view = { resolution: [1, 1] };
    const look = {
      bloomStrength: 0.8,
      exposure: 1.0,
      vignette: 1.0,
      bg: [0.024, 0.031, 0.055],
    };

    await document.fonts.ready;
    const samples = sampleWordmark("JOTUNHEIM");
    if (disposed) return;

    const aspect = () => output!.size[0] / Math.max(1, output!.size[1]);
    let count = 0;
    let state = buildState(samples, 1, aspect());

    const stateBuffer = storage(gpu, Math.max(64, state.byteLength), "read-write");
    stateBuffer.write(state);
    cleanups.push(() => stateBuffer.destroy());

    const samp = sampler(gpu, { minFilter: "linear", magFilter: "linear" });
    const sim = compute(gpu, simulateWgsl, { label: "kjempen-sim", set: { params } });
    const points = draw(gpu, {
      label: "kjempen-points",
      shader: pointsWgsl,
      vertices: 6,
      instances: 1,
      blend: ADDITIVE,
      set: { state: stateBuffer, view },
    });
    const bright = effect(gpu, brightWgsl, { label: "kjempen-bright", set: { samp } });
    const blurH = effect(gpu, blurWgsl, {
      label: "kjempen-blur-h",
      set: { samp, blur: { texelSize: [1, 1], direction: [1, 0] } },
    });
    const blurV = effect(gpu, blurWgsl, {
      label: "kjempen-blur-v",
      set: { samp, blur: { texelSize: [1, 1], direction: [0, 1] } },
    });
    const composite = effect(gpu, compositeWgsl, {
      label: "kjempen-composite",
      set: { samp, composite: look },
    });

    const setBindings = () => {
      const size = output!.size;
      view.resolution = [size[0], size[1]];
      params.aspect = size[0] / Math.max(1, size[1]);
      points.set({ view: { resolution: [size[0], size[1]] } });
      bright.set({ src: targets!.scene });
      blurH.set({ src: targets!.bloomA, blur: { texelSize: targets!.bloomA.texelSize, direction: [1, 0] } });
      blurV.set({ src: targets!.bloomB, blur: { texelSize: targets!.bloomB.texelSize, direction: [0, 1] } });
      composite.set({ scene: targets!.scene, bloom: targets!.bloomA });
    };

    const resizeAll = () => {
      const size = output!.size;
      const nextCount = Math.min(
        90_000,
        Math.max(24_000, Math.round((size[0] * size[1]) / 210)),
      );
      if (targets) destroyTargets(targets);
      targets = createTargets(size);
      if (nextCount !== count) {
        count = nextCount;
        state = buildState(samples, count, aspect());
        stateBuffer.write(state);
        points.set({ instances: count });
      }
      setBindings();
    };

    resizeAll();

    await Promise.all([
      sim.compile(),
      points.compile(targets!.scene),
      bright.compile(targets!.bloomA),
      blurH.compile(targets!.bloomB),
      blurV.compile(targets!.bloomA),
      composite.compile(output),
    ]);
    if (disposed) return;

    const renderChain = (currentFrame: Frame) => {
      currentFrame.pass({ target: targets!.scene, clear: CLEAR }, (pass) => pass.draw(points));
      currentFrame.pass({ target: targets!.bloomA, clear: CLEAR }, (pass) => pass.draw(bright));
      currentFrame.pass({ target: targets!.bloomB, clear: CLEAR }, (pass) => pass.draw(blurH));
      currentFrame.pass({ target: targets!.bloomA, clear: CLEAR }, (pass) => pass.draw(blurV));
      currentFrame.pass({ target: output!, clear: CLEAR }, (pass) => pass.draw(composite));
    };

    // Pointer scatter in world space.
    let pointerTarget = 0;
    const onMove = (event: PointerEvent) => {
      const r = canvas.getBoundingClientRect();
      const mx = (event.clientX - r.left) / Math.max(1, r.width);
      const my = (event.clientY - r.top) / Math.max(1, r.height);
      params.pointer = [(mx - 0.5) * WORLD_HEIGHT * params.aspect, (0.5 - my) * WORLD_HEIGHT];
      pointerTarget = 1;
    };
    const onLeave = () => {
      pointerTarget = 0;
    };
    canvas.style.touchAction = "none";
    canvas.addEventListener("pointermove", onMove);
    canvas.addEventListener("pointerleave", onLeave);
    cleanups.push(() => {
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerleave", onLeave);
    });

    if (reducedMotion) {
      // Settle the wordmark, then render a single still frame.
      for (let i = 0; i < 300; i++) {
        sim.set({ params: { ...params, time: i / 60, windAmp: 0, pointerStrength: 0 } });
        frame(gpu, (currentFrame) =>
          currentFrame.computePass((pass) => pass.dispatch(sim, Math.ceil(count / WORKGROUP))),
        );
      }
      frame(gpu, renderChain);
      return;
    }

    const gpuClock = clock(gpu);
    const handle = frameLoop(gpu, (currentFrame) => {
      if (disposed) return;
      const dt = Math.min(0.05, gpuClock.deltaTime);
      params.time += dt;
      params.dt = dt;
      // Wind bursts during the intro, then settles into a slow breathing.
      params.windAmp = 0.35 + 1.0 * Math.exp(-params.time / 2.2);
      params.pointerStrength += (pointerTarget - params.pointerStrength) * 0.12;
      currentFrame.computePass((pass) => pass.dispatch(sim, Math.ceil(count / WORKGROUP)));
      renderChain(currentFrame);
    });
    stopLoop = () => handle.stop();

    observer =
      typeof ResizeObserver === "undefined" ? undefined : new ResizeObserver(() => resizeAll());
    observer?.observe(canvas);
    cleanups.push(() => observer?.disconnect());
  };

  function dispose() {
    if (disposed) return;
    disposed = true;
    stopLoop?.();
    for (const cleanup of cleanups.reverse()) {
      try {
        cleanup();
      } catch {
        // teardown must complete
      }
    }
    if (targets) {
      try {
        destroyTargets(targets);
      } catch {
        // ignore
      }
    }
    gpu?.dispose();
  }

  const ready = initialize().catch((error) => {
    dispose();
    throw error;
  });

  return { ready, dispose };
}
