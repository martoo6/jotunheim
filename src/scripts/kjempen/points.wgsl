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

struct View {
  resolution: vec2f,
}

@group(0) @binding(0) var<storage, read> state: array<State>;
@group(0) @binding(1) var<uniform> view: View;

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) local: vec2f,
  @location(1) diameter: f32,
  @location(2) brightness: f32,
  @location(3) color: vec3f,
}

@vertex fn vs_main(
  @builtin(vertex_index) vertex: u32,
  @builtin(instance_index) instance: u32,
) -> VertexOut {
  var quad = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
  );
  let corner = quad[vertex];
  let s = state[instance];
  let aspect = view.resolution.x / view.resolution.y;
  let ndc = vec2f(s.pos.x / (5.0 * aspect), s.pos.y / 5.0);

  let dpr = clamp(view.resolution.y / 720.0, 1.0, 2.0);
  let diameter = (2.1 + 2.3 * fract(s.seed * 7.31)) * dpr;

  var out: VertexOut;
  out.local = corner;
  out.diameter = diameter;
  out.brightness = 0.55 + 0.95 * fract(s.seed * 3.71);
  var color = mix(vec3f(0.45, 0.60, 0.85), vec3f(0.86, 0.92, 1.0), fract(s.seed * 5.19));
  if (fract(s.seed * 11.73) > 0.93) {
    color = vec3f(1.0, 0.78, 0.52); // a few embers in the dust
  }
  out.color = color;
  out.position = vec4f(ndc + corner * diameter / view.resolution, 0.0, 1.0);
  return out;
}

fn cubicCoverage(coordinate: f32) -> f32 {
  let x = abs(coordinate);
  if (x < 1.0) {
    return (4.0 - 6.0 * x * x + 3.0 * x * x * x) / 6.0;
  }
  let tail = max(2.0 - x, 0.0);
  return tail * tail * tail / 6.0;
}

fn filteredCore(pixel: vec2f, area: f32, diameter: f32) -> f32 {
  return cubicCoverage(pixel.x) * cubicCoverage(pixel.y) * area * diameter * diameter;
}

@fragment fn fs_main(in: VertexOut) -> @location(0) vec4f {
  let sizePx = max(in.diameter, 4.0);
  let pixel = in.local * 0.5 * sizePx;
  let point = pixel * 2.0 / max(in.diameter, 0.0001);
  let distanceToCenter = length(point);
  let disc = 1.0 - smoothstep(0.05, 1.0, distanceToCenter);
  let core = pow(disc, 2.4);
  let resolved = smoothstep(2.0, 4.0, in.diameter);
  let alpha = mix(filteredCore(pixel, 0.150904, in.diameter), core, resolved);
  if (alpha <= 0.0) {
    discard;
  }
  return vec4f(in.color * in.brightness, alpha);
}
