import {
  clock,
  effect,
  frame,
  frameLoop,
  init,
  sampler,
  surface,
  target,
  type Frame,
  type Gpu,
  type Surface,
  type Target,
} from "vgpu";
import sceneWgsl from "./scene.wgsl";
import brightWgsl from "@/scripts/webgpu/bright.wgsl";
import blurWgsl from "@/scripts/webgpu/blur.wgsl";
import compositeWgsl from "@/scripts/webgpu/composite.wgsl";

const MAX_DPR = 1.5;
const RENDER_SCALE = 0.7;
const CLEAR = [0, 0, 0, 1] as const;
const SCENE_FORMAT = "rgba16float" as const;
const CORRIDOR_LENGTH = 52.0; // camera stops short of the door at z=63.5

type HallTargets = { scene: Target; bloomA: Target; bloomB: Target };

function destroyTargets(targets: HallTargets): void {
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
  let targets: HallTargets | undefined;
  let stopLoop: (() => void) | undefined;
  let cleanups: (() => void)[] = [];

  const initialize = async () => {
    const context = await init();
    if (disposed) {
      context.dispose();
      return;
    }
    gpu = context;
    output = surface(gpu, canvas, { dpr: [1, MAX_DPR] });

    const reducedMotion =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const view = { resolution: [1, 1], camera_z: 2.0, yaw: 0, pitch: 0.02, time: 0 };
    const look = {
      bloomStrength: 0.65,
      exposure: 1.05,
      vignette: 0.8,
      bg: [0.004, 0.006, 0.011],
    };

    const samp = sampler(gpu, { minFilter: "linear", magFilter: "linear" });
    const scenePass = effect(gpu, sceneWgsl, { label: "hallen-scene", set: { view } });
    const bright = effect(gpu, brightWgsl, { label: "hallen-bright", set: { samp } });
    const blurH = effect(gpu, blurWgsl, {
      label: "hallen-blur-h",
      set: { samp, blur: { texelSize: [1, 1], direction: [1, 0] } },
    });
    const blurV = effect(gpu, blurWgsl, {
      label: "hallen-blur-v",
      set: { samp, blur: { texelSize: [1, 1], direction: [0, 1] } },
    });
    const composite = effect(gpu, compositeWgsl, {
      label: "hallen-composite",
      set: { samp, composite: look },
    });

    const createTargets = (): HallTargets => {
      const size = output!.size;
      const sw = Math.max(1, Math.round(size[0] * RENDER_SCALE));
      const sh = Math.max(1, Math.round(size[1] * RENDER_SCALE));
      const half: [number, number] = [Math.max(1, Math.round(sw / 2)), Math.max(1, Math.round(sh / 2))];
      return {
        scene: target(gpu!, { size: [sw, sh], format: SCENE_FORMAT }),
        bloomA: target(gpu!, { size: half, format: SCENE_FORMAT }),
        bloomB: target(gpu!, { size: half, format: SCENE_FORMAT }),
      };
    };

    const setBindings = () => {
      view.resolution = [targets!.scene.size[0], targets!.scene.size[1]];
      scenePass.set({ view });
      bright.set({ src: targets!.scene });
      blurH.set({ src: targets!.bloomA, blur: { texelSize: targets!.bloomA.texelSize, direction: [1, 0] } });
      blurV.set({ src: targets!.bloomB, blur: { texelSize: targets!.bloomB.texelSize, direction: [0, 1] } });
      composite.set({ scene: targets!.scene, bloom: targets!.bloomA });
    };

    const rebuild = () => {
      if (targets) destroyTargets(targets);
      targets = createTargets();
      setBindings();
    };
    rebuild();

    await Promise.all([
      scenePass.compile(targets.scene),
      bright.compile(targets.bloomA),
      blurH.compile(targets.bloomB),
      blurV.compile(targets.bloomA),
      composite.compile(output),
    ]);
    if (disposed) return;

    const renderChain = (currentFrame: Frame) => {
      currentFrame.pass({ target: targets!.scene, clear: CLEAR }, (pass) => pass.draw(scenePass));
      currentFrame.pass({ target: targets!.bloomA, clear: CLEAR }, (pass) => pass.draw(bright));
      currentFrame.pass({ target: targets!.bloomB, clear: CLEAR }, (pass) => pass.draw(blurH));
      currentFrame.pass({ target: targets!.bloomA, clear: CLEAR }, (pass) => pass.draw(blurV));
      currentFrame.pass({ target: output!, clear: CLEAR }, (pass) => pass.draw(composite));
    };

    // Camera state: scroll flies down the hall; the pointer adds parallax.
    let scrollProgress = 0;
    let cameraZ = 2.0;
    let yawTarget = 0;
    let pitchTarget = 0.02;
    let yaw = 0;
    let pitch = 0.02;

    const readScroll = () => {
      const doc = document.documentElement;
      const max = Math.max(1, doc.scrollHeight - window.innerHeight);
      scrollProgress = Math.min(1, Math.max(0, window.scrollY / max));
    };
    const onScroll = () => {
      readScroll();
      if (reducedMotion) {
        cameraZ = 2.0 + scrollProgress * CORRIDOR_LENGTH;
        frame(gpu!, renderChain);
      }
    };
    const onMove = (event: PointerEvent) => {
      const mx = event.clientX / Math.max(1, window.innerWidth);
      const my = event.clientY / Math.max(1, window.innerHeight);
      yawTarget = (mx - 0.5) * 0.22;
      pitchTarget = 0.02 + (0.5 - my) * 0.08;
    };
    readScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("pointermove", onMove, { passive: true });
    cleanups.push(() => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("pointermove", onMove);
    });

    if (reducedMotion) {
      onScroll();
      return;
    }

    const gpuClock = clock(gpu);
    const handle = frameLoop(gpu, (currentFrame) => {
      if (disposed || document.hidden) return;
      const dt = Math.min(0.05, gpuClock.deltaTime);
      view.time += dt;
      const targetZ = 2.0 + scrollProgress * CORRIDOR_LENGTH;
      cameraZ += (targetZ - cameraZ) * Math.min(1, dt * 4.5);
      yaw += (yawTarget - yaw) * Math.min(1, dt * 3.0);
      pitch += (pitchTarget - pitch) * Math.min(1, dt * 3.0);
      view.camera_z = cameraZ;
      view.yaw = yaw;
      view.pitch = pitch;
      renderChain(currentFrame);
    });
    stopLoop = () => handle.stop();

    const onResize = () => {
      rebuild();
      frame(gpu!, renderChain);
    };
    output.onResize(onResize);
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
