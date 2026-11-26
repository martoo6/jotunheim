// Headless render verification for the three vgpu pages.
// Renders each effect chain on the real device (Dawn) and writes PNGs.
import { writeFileSync, mkdirSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { init, target, effect, compute, storage, pingPongStorage, draw, frame, sampler } from "vgpu/node";
import { prepareShader } from "@vgpu/wgsl/prepare";
import { resolveShader } from "@vgpu/wgsl/runtime";
import { PNG } from "pngjs";

const OUT = "/tmp/opencode/vgpu-verify";
mkdirSync(OUT, { recursive: true });
const ROOT = resolve(import.meta.dirname, "..");
const results = [];

function check(name, ok, detail) {
  results.push({ name, ok, detail });
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}  ${detail}`);
}

async function loadWgsl(path) {
  const resolved = await resolveShader({ entry: resolve(ROOT, path) });
  return prepareShader(resolved.wgsl);
}

async function readTarget(t, file) {
  const bytes = await t.color.read({ mipLevel: 0, region: "all" });
  const png = new PNG({ width: t.size[0], height: t.size[1] });
  png.data = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.length);
  writeFileSync(`${OUT}/${file}`, PNG.sync.write(png));
  return { bytes, w: t.size[0], h: t.size[1] };
}

function stats({ bytes, w, h }) {
  let lumSum = 0, bright = 0, max = 0;
  const n = w * h;
  for (let i = 0; i < n; i++) {
    const r = bytes[i * 4], g = bytes[i * 4 + 1], b = bytes[i * 4 + 2];
    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    lumSum += lum;
    if (lum > 140) bright++;
    if (lum > max) max = lum;
  }
  return { mean: lumSum / n, brightFrac: bright / n, max };
}

// ---------------------------------------------------------------- blakk
async function verifyBlakk(gpu) {
  const [GW, GH] = [128, 72];
  const [DW, DH] = [512, 288];
  const CELLS = GW * GH, DYE_CELLS = DW * DH;
  const gridSet = { grid: { size: [GW, GH], dye_size: [DW, DH] } };
  const comp = (src) => compute(gpu, src, { set: gridSet });

  const [advV, advD, curlS, vort, divS, pres, proj, stampS, displayS] = await Promise.all([
    "blakk/advect-velocity.wgsl", "blakk/advect-dye.wgsl", "blakk/curl.wgsl",
    "blakk/vorticity.wgsl", "blakk/divergence.wgsl", "blakk/pressure.wgsl",
    "blakk/project.wgsl", "blakk/stamp.wgsl", "blakk/display.wgsl",
  ].map((f) => loadWgsl(`src/scripts/${f}`)));

  const P = {
    advectVelocity: comp(advV), curl: comp(curlS), vorticity: comp(vort),
    divergence: comp(divS), pressure: comp(pres), project: comp(proj),
    advectDye: comp(advD), stamp: comp(stampS), display: effect(gpu, displayS),
  };

  const velocity = pingPongStorage(gpu, CELLS * 8);
  const dye = pingPongStorage(gpu, DYE_CELLS * 16);
  const pressure = pingPongStorage(gpu, CELLS * 4);
  const divergence = storage(gpu, CELLS * 4, "read-write");
  const curl = storage(gpu, CELLS * 4, "read-write");
  const text = storage(gpu, DYE_CELLS * 4, "read");

  // Synthetic headline: a horizontal ink bar in the middle of the dye field.
  const ink = new Float32Array(DYE_CELLS);
  for (let y = 0; y < DH; y++) {
    for (let x = 0; x < DW; x++) {
      const inBand = y > DH / 2 - 14 && y < DH / 2 + 14 && x > DW * 0.18 && x < DW * 0.82;
      if (inBand) ink[y * DW + x] = 1;
    }
  }
  text.write(ink);

  const output = target(gpu, { size: [DW, DH] });
  await P.display.compile({ colors: [output.format] });
  P.display.set({ config: { output_size: output.size } });

  const dispatch = (p, x, y) =>
    frame(gpu, (fr) => fr.computePass((pass) => pass.dispatch(p, x, y)));

  let from = [0.2, 0.5], to = [0.8, 0.5];
  for (let step = 0; step < 14; step++) {
    const input = {
      step,
      pointer_active: 1,
      pointer_from: from,
      pointer_to: to,
      pointer_velocity: [1.4, 0.05],
      pointer_color: [0.24, 0.52, 0.95, 1],
      idle_a: [0.5, 0.5, 0.0, 0.007],
      idle_b: [0.5, 0.5, 0.0, 0.006],
    };
    P.advectVelocity.set({ input, src: velocity.read, dst: velocity.write }); dispatch(P.advectVelocity, 16, 9); velocity.swap();
    P.curl.set({ velocity: velocity.read, curl }); dispatch(P.curl, 16, 9);
    P.vorticity.set({ src: velocity.read, curl, dst: velocity.write }); dispatch(P.vorticity, 16, 9); velocity.swap();
    P.divergence.set({ velocity: velocity.read, divergence }); dispatch(P.divergence, 16, 9);
    for (let i = 0; i < 3; i++) {
      P.pressure.set({ params: { decay: i === 0 ? 0.8 : 1 }, src: pressure.read, divergence, dst: pressure.write }); dispatch(P.pressure, 16, 9); pressure.swap();
    }
    P.project.set({ src: velocity.read, pressure: pressure.read, dst: velocity.write }); dispatch(P.project, 16, 9); velocity.swap();
    P.advectDye.set({ input, src: dye.read, velocity: velocity.read, dst: dye.write }); dispatch(P.advectDye, 64, 36); dye.swap();
    P.stamp.set({ stamp: { strength: 0.75 }, text, dye: dye.read }); dispatch(P.stamp, 64, 36);
    from = to; to = [0.2 + Math.random() * 0.6, 0.3 + Math.random() * 0.4];
  }

  P.display.set({ dye: dye.read });
  frame(gpu, (fr) => fr.pass(output, P.display));
  const s = stats(await readTarget(output, "blakk.png"));

  // Center band must hold stamped ice-blue ink: blue dominant, clearly lit.
  const bytes = (await readTarget(output, "blakk.png")).bytes;
  let blueBand = 0, bandN = 0;
  for (let y = Math.floor(DH / 2) - 10; y < Math.floor(DH / 2) + 10; y++) {
    for (let x = Math.floor(DW * 0.25); x < Math.floor(DW * 0.75); x++) {
      const i = (y * DW + x) * 4;
      bandN++;
      if (bytes[i + 2] > bytes[i] + 12 && bytes[i + 2] > 70) blueBand++;
    }
  }
  check("blakk: render non-trivial", s.mean > 4 && s.max > 60, `mean=${s.mean.toFixed(1)} max=${s.max}`);
  check("blakk: stamped headline visible (ice-blue)", blueBand / bandN > 0.25, `blueFrac=${(blueBand / bandN).toFixed(2)}`);

  for (const t of [velocity.read, velocity.write, dye.read, dye.write, pressure.read, pressure.write, divergence, curl, text, output]) t.color ? t.color.destroy() : t.destroy();
}

// ---------------------------------------------------------------- kjempen
async function verifyKjempen() {
  const gpu = await init({ requiredLimits: { maxStorageBuffersInVertexStage: 1 } });
  try {
    const [simS, pointsS, brightS, blurS, compS] = await Promise.all([
      "kjempen/simulate.wgsl", "kjempen/points.wgsl", "webgpu/bright.wgsl",
      "webgpu/blur.wgsl", "webgpu/composite.wgsl",
    ].map((f) => loadWgsl(`src/scripts/${f}`)));

    const N = 4096, STRIDE = 12; // 48 bytes
    const state = new Float32Array(N * STRIDE);
    for (let i = 0; i < N; i++) {
      const o = i * STRIDE;
      const x = -3 + 6 * (i / (N - 1));
      const y = (Math.random() - 0.5) * 0.8;
      state[o] = x; state[o + 1] = y;           // pos
      state[o + 2] = 0; state[o + 3] = 0;       // vel
      state[o + 4] = x; state[o + 5] = y;       // origin
      state[o + 6] = x; state[o + 7] = y;       // goal
      state[o + 8] = i / N;                     // seed
    }
    const stateBuf = storage(gpu, N * 48, "read-write");
    stateBuf.write(state);

    const sim = compute(gpu, simS, {});
    const W = 960, H = 540;
    const scene = target(gpu, { size: [W, H], format: "rgba16float" });
    const bloomA = target(gpu, { size: [W >> 1, H >> 1], format: "rgba16float" });
    const bloomB = target(gpu, { size: [W >> 1, H >> 1], format: "rgba16float" });
    const output = target(gpu, { size: [W, H] });

    const points = draw(gpu, { shader: pointsS, vertices: 6, instances: N, blend: { color: { src: "src-alpha", dst: "one" }, alpha: { src: "one", dst: "one-minus-src-alpha" } } });
    const samp = sampler(gpu, { minFilter: "linear", magFilter: "linear" });
    const bright = effect(gpu, brightS, { set: { samp } });
    const blur = effect(gpu, blurS, { set: { samp } });
    const composite = effect(gpu, compS, { set: { samp } });
    await Promise.all([points.compile(scene), bright.compile(bloomA), blur.compile(bloomB), blur.compile(output), composite.compile(output)]);

    // 120 settle steps, then one full render.
    for (let i = 0; i < 120; i++) {
      sim.set({ params: { time: 10 + i / 60, dt: 1 / 60, aspect: W / H, pointer: [99, 99], pointerStrength: 0, windAmp: 0.2 }, state: stateBuf });
      frame(gpu, (fr) => fr.computePass((pass) => pass.dispatch(sim, Math.ceil(N / 64))));
    }
    points.set({ state: stateBuf, view: { resolution: [W, H] } });
    bright.set({ src: scene });
    blur.set({ src: bloomA, blur: { texelSize: bloomA.texelSize, direction: [1, 0] } });
    composite.set({ scene, bloom: bloomA, composite: { bloomStrength: 0.85, exposure: 1.0, vignette: 0.55, bg: [0.02, 0.027, 0.047] } });

    frame(gpu, (fr) => {
      fr.pass({ target: scene, clear: [0, 0, 0, 1] }, (pass) => pass.draw(points));
      fr.pass({ target: bloomA, clear: [0, 0, 0, 1] }, (pass) => pass.draw(bright));
      fr.pass({ target: bloomB, clear: [0, 0, 0, 1] }, (pass) => pass.draw(blur));
      blur.set({ src: bloomB, blur: { texelSize: bloomB.texelSize, direction: [0, 1] } });
      fr.pass({ target: bloomA, clear: [0, 0, 0, 1] }, (pass) => pass.draw(blur));
      composite.set({ bloom: bloomA });
      fr.pass({ target: output, clear: [0, 0, 0, 1] }, (pass) => pass.draw(composite));
    });
    const s = stats(await readTarget(output, "kjempen.png"));
    // The wordmark band must contain bright particles; the vignette-darkened
    // margins outside it must contain almost none (bg glow only).
    const bytes = (await readTarget(output, "kjempen.png")).bytes;
    let bandBright = 0, bandN = 0, edgeBright = 0, edgeN = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = (y * W + x) * 4;
        const lum = 0.2126 * bytes[i] + 0.7152 * bytes[i + 1] + 0.0722 * bytes[i + 2];
        const inBand = y > H * 0.42 && y < H * 0.58 && x > W * 0.15 && x < W * 0.85;
        if (inBand) { bandN++; if (lum > 120) bandBright++; }
        if ((x < W * 0.04 || x > W * 0.96) && y > H * 0.3 && y < H * 0.7) { edgeN++; if (lum > 120) edgeBright++; }
      }
    }
    const bandFrac = bandBright / bandN, edgeFrac = edgeBright / edgeN;
    check("kjempen: particles form wordmark band", bandFrac > 0.02 && bandFrac > edgeFrac * 5, `band=${(bandFrac * 100).toFixed(1)}% edge=${(edgeFrac * 100).toFixed(2)}% max=${s.max}`);

    for (const t of [scene, bloomA, bloomB, output]) t.color.destroy();
    stateBuf.destroy();
  } finally { gpu.dispose(); }
}

// ---------------------------------------------------------------- hallen
async function verifyHallen() {
  const gpu = await init();
  try {
    const [sceneS, brightS, blurS, compS] = await Promise.all([
      "hallen/scene.wgsl", "webgpu/bright.wgsl", "webgpu/blur.wgsl", "webgpu/composite.wgsl",
    ].map((f) => loadWgsl(`src/scripts/${f}`)));

    const SW = 672, SH = 378;
    const scene = target(gpu, { size: [SW, SH], format: "rgba16float" });
    const bloomA = target(gpu, { size: [SW >> 1, SH >> 1], format: "rgba16float" });
    const bloomB = target(gpu, { size: [SW >> 1, SH >> 1], format: "rgba16float" });
    const output = target(gpu, { size: [SW, SH] });

    const scenePass = effect(gpu, sceneS);
    const samp = sampler(gpu, { minFilter: "linear", magFilter: "linear" });
    const bright = effect(gpu, brightS, { set: { samp } });
    const blur = effect(gpu, blurS, { set: { samp } });
    const composite = effect(gpu, compS, { set: { samp } });
    await Promise.all([scenePass.compile(scene), bright.compile(bloomA), blur.compile(bloomB), blur.compile(output), composite.compile(output)]);

    scenePass.set({ view: { resolution: [SW, SH], camera_z: 12, yaw: 0, pitch: 0.02, time: 1.0 } });
    bright.set({ src: scene });
    blur.set({ src: bloomA, blur: { texelSize: bloomA.texelSize, direction: [1, 0] } });
    composite.set({ scene, bloom: bloomA, composite: { bloomStrength: 0.7, exposure: 1.05, vignette: 0.5, bg: [0.004, 0.007, 0.013] } });

    frame(gpu, (fr) => {
      fr.pass({ target: scene, clear: [0, 0, 0, 1] }, (pass) => pass.draw(scenePass));
      fr.pass({ target: bloomA, clear: [0, 0, 0, 1] }, (pass) => pass.draw(bright));
      fr.pass({ target: bloomB, clear: [0, 0, 0, 1] }, (pass) => pass.draw(blur));
      blur.set({ src: bloomB, blur: { texelSize: bloomB.texelSize, direction: [0, 1] } });
      fr.pass({ target: bloomA, clear: [0, 0, 0, 1] }, (pass) => pass.draw(blur));
      composite.set({ bloom: bloomA });
      fr.pass({ target: output, clear: [0, 0, 0, 1] }, (pass) => pass.draw(composite));
    });
    const img = await readTarget(output, "hallen.png");
    const s = stats(img);
    // Lit hall: emissive highlights (light bays/door) present, image structured.
    check("hallen: lit hall with emissive highlights", s.mean > 8 && s.max > 150 && s.brightFrac > 0.002, `mean=${s.mean.toFixed(1)} max=${s.max} brightFrac=${(s.brightFrac * 100).toFixed(2)}%`);

    for (const t of [scene, bloomA, bloomB, output]) t.color.destroy();
  } finally { gpu.dispose(); }
}

// ---------------------------------------------------------------- main
const t0 = Date.now();
{
  const gpu = await init();
  try { await verifyBlakk(gpu); } finally { gpu.dispose(); }
}
await verifyKjempen();
await verifyHallen();

const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} checks passed in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
process.exit(failed.length ? 1 : 0);
