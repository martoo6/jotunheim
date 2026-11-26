import { Grid, index_of } from "./fluid-common.wgsl";

struct Stamp {
  strength: f32,
}

// Re-inks the wordmark every step: dye = max(dye, text * tint * strength).
// The core of each glyph stays legible while currents smear its edges.
@group(0) @binding(0) var<uniform> grid: Grid;
@group(0) @binding(1) var<uniform> stamp: Stamp;
@group(0) @binding(2) var<storage, read> text: array<f32>;
@group(0) @binding(3) var<storage, read_write> dye: array<vec4f>;

const INK = vec3f(0.62, 0.80, 1.0);

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= grid.dye_size)) { return; }
  let i = index_of(vec2i(id.xy), grid.dye_size);
  let ink = text[i];
  if (ink <= 0.0) { return; }
  let stamped = vec4f(INK * ink * stamp.strength, 1.0);
  dye[i] = max(dye[i], stamped);
}
