struct State {
  pos: vec2f,
  vel: vec2f,
  origin: vec2f,
  goal: vec2f,
  seed: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
}

struct Params {
  time: f32,
  dt: f32,
  aspect: f32,
  pointer: vec2f,
  pointerStrength: f32,
  windAmp: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> state: array<State>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&state)) { return; }
  var s = state[id.x];

  // Staggered intro: each particle departs from its scattered origin on its own beat.
  let intro = smoothstep(0.0, 1.0, clamp((params.time - s.seed * 1.6) / 2.2, 0.0, 1.0));
  let goal = mix(s.origin, s.goal, intro);

  var acc = (goal - s.pos) * 7.0 - s.vel * 3.4;

  // A slow, wandering wind keeps the settled word breathing.
  acc.x += sin(s.pos.y * 0.9 + params.time * 0.8 + s.seed * 6.2831853) * params.windAmp;
  acc.y += cos(s.pos.x * 0.7 - params.time * 0.62 + s.seed * 6.2831853) * params.windAmp * 0.7;

  let d = s.pos - params.pointer;
  let w = exp(-dot(d, d) / 1.1) * params.pointerStrength;
  acc += normalize(d + vec2f(1e-4, 1e-4)) * w * 26.0;

  s.vel += acc * params.dt;
  let speed = length(s.vel);
  if (speed > 9.0) { s.vel *= 9.0 / speed; }
  s.pos += s.vel * params.dt;

  state[id.x] = s;
}
