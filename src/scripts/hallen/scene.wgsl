struct View {
  resolution: vec2f,
  camera_z: f32,
  yaw: f32,
  pitch: f32,
  time: f32,
}

@group(0) @binding(0) var<uniform> view: View;

fn sdBox(p: vec3f, b: vec3f) -> f32 {
  let q = abs(p) - b;
  return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn hash13(p: vec3f) -> f32 {
  var q = fract(p * 0.1031);
  q += dot(q, q.zyx + 31.32);
  return fract((q.x + q.y) * q.z);
}

fn noise3(p: vec3f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash13(i), hash13(i + vec3f(1.0, 0.0, 0.0)), u.x), mix(hash13(i + vec3f(0.0, 1.0, 0.0)), hash13(i + vec3f(1.0, 1.0, 0.0)), u.x), u.y),
    mix(mix(hash13(i + vec3f(0.0, 0.0, 1.0)), hash13(i + vec3f(1.0, 0.0, 1.0)), u.x), mix(hash13(i + vec3f(0.0, 1.0, 1.0)), hash13(i + vec3f(1.0, 1.0, 1.0)), u.x), u.y),
    u.z,
  );
}

// Returns (distance, material): 0 concrete, 1 strip light, 2 exit door.
fn scene(p: vec3f) -> vec2f {
  var best = vec2f(p.y, 0.0); // floor

  let ceiling = 6.0 - p.y;
  if (ceiling < best.x) { best = vec2f(ceiling, 0.0); }

  let wall = 4.0 - abs(p.x);
  if (wall < best.x) { best = vec2f(wall, 0.0); }

  // Bays every 6 m: paired columns and a ceiling beam.
  let cz = floor(p.z / 6.0) * 6.0 + 3.0;
  let local = vec3f(abs(p.x) - 4.2, p.y - 3.0, p.z - cz);
  let column = sdBox(local, vec3f(0.45, 3.0, 0.42));
  if (column < best.x) { best = vec2f(column, 0.0); }

  let beam = sdBox(vec3f(p.x, p.y - 5.55, p.z - cz), vec3f(4.7, 0.24, 0.3));
  if (beam < best.x) { best = vec2f(beam, 0.0); }

  // Fluorescent strip on the ceiling of every bay.
  let strip = sdBox(vec3f(p.x, p.y - 5.94, p.z - cz), vec3f(0.55, 0.04, 2.1));
  if (strip < best.x) { best = vec2f(strip, 1.0); }

  // End wall with the exit door glowing at the far end of the hall.
  let endWall = sdBox(vec3f(p.x, p.y - 3.0, p.z - 64.0), vec3f(4.0, 3.0, 0.4));
  if (endWall < best.x) { best = vec2f(endWall, 0.0); }

  let door = sdBox(vec3f(p.x, p.y - 1.6, p.z - 63.55), vec3f(1.15, 1.55, 0.06));
  if (door < best.x) { best = vec2f(door, 2.0); }

  return best;
}

fn normalAt(p: vec3f) -> vec3f {
  let e = 0.0012;
  let k = vec2f(1.0, -1.0);
  return normalize(
    k.xyy * scene(p + k.xyy * e).x + k.yyx * scene(p + k.yyx * e).x +
    k.yxy * scene(p + k.yxy * e).x + k.xxx * scene(p + k.xxx * e).x
  );
}

fn ambientOcclusion(p: vec3f, n: vec3f) -> f32 {
  var occ = 0.0;
  var sca = 1.0;
  for (var i = 0; i < 4; i++) {
    let h = 0.04 + 0.11 * f32(i);
    let d = scene(p + n * h).x;
    occ += (h - d) * sca;
    sca *= 0.72;
  }
  return clamp(1.0 - 1.7 * occ, 0.0, 1.0);
}

@fragment fn fs_main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let aspect = view.resolution.x / max(1.0, view.resolution.y);
  var screen = (uv - 0.5) * 2.0;
  screen.x *= aspect;

  let camera = vec3f(0.0, 1.7, view.camera_z);
  let cy = cos(view.yaw);
  let sy = sin(view.yaw);
  let cp = cos(view.pitch);
  let sp = sin(view.pitch);
  let forward = normalize(vec3f(sy * cp, sp, -cy * cp));
  let right = normalize(cross(forward, vec3f(0.0, 1.0, 0.0)));
  let up = cross(right, forward);
  let rd = normalize(forward * 1.35 + right * screen.x + up * screen.y);

  // March
  var t = 0.02;
  var hit = -1.0;
  var mat = 0.0;
  for (var i = 0; i < 90; i++) {
    let pos = camera + rd * t;
    let s = scene(pos);
    let eps = max(0.0008, 0.0004 * t);
    if (s.x < eps) {
      hit = t;
      mat = s.y;
      break;
    }
    t += s.x * 0.9;
    if (t > 80.0) { break; }
  }

  var color = vec3f(0.004, 0.006, 0.011);
  if (hit > 0.0) {
    let pos = camera + rd * hit;
    let n = normalAt(pos);
    var albedo = vec3f(0.15) + 0.035 * noise3(pos * 2.4) - 0.02 * noise3(pos * 0.5);
    if (pos.y < 0.02) { albedo *= 0.72; } // polished floor reads darker

    if (mat > 1.5) {
      // Exit door: cold light spilling into the hall.
      color = vec3f(0.62, 0.85, 1.0) * 7.0;
    } else if (mat > 0.5) {
      // Strip lights: warm-white, faint fluorescent hum.
      let cell = floor(pos.z / 6.0);
      let hum = 0.9 + 0.1 * sin(view.time * 42.0 + hash13(vec3f(cell, 1.0, 2.0)) * 6.28);
      color = vec3f(1.0, 0.93, 0.8) * 5.5 * hum;
    } else {
      // Concrete lit by the strips of the three nearest bays.
      var lighting = vec3f(0.0);
      let cell = floor(pos.z / 6.0);
      for (var k = -1; k <= 1; k++) {
        let lightPos = vec3f(0.0, 5.85, (cell + f32(k)) * 6.0 + 3.0);
        let toLight = lightPos - pos;
        let d2 = dot(toLight, toLight);
        let l = toLight / sqrt(d2);
        let diff = max(dot(n, l), 0.0);
        let flick = 0.9 + 0.1 * sin(view.time * 42.0 + hash13(vec3f(cell + f32(k), 1.0, 2.0)) * 6.28);
        lighting += vec3f(1.0, 0.93, 0.8) * 5.0 * diff / (1.0 + d2 * 0.32) * flick;
      }
      // The door glow reaches down the whole hall.
      let toDoor = vec3f(0.0, 1.6, 63.4) - pos;
      let dd2 = dot(toDoor, toDoor);
      let doorLight = vec3f(0.55, 0.8, 1.0) * 26.0 * max(dot(n, normalize(toDoor)), 0.0) / (1.0 + dd2 * 0.06);
      let ao = ambientOcclusion(pos, n);
      color = albedo * (lighting + doorLight) * ao;
    }

    // Fog swallows the far end — except the door light, which pierces it.
    let fog = 1.0 - exp(-0.03 * hit);
    color = mix(color, vec3f(0.004, 0.006, 0.011), fog);
    if (mat < 0.5) {
      let doorDist = length(vec3f(0.0, 1.6, 63.4) - pos);
      color += vec3f(0.35, 0.55, 0.85) * exp(-doorDist * 0.055) * 0.5;
    }
  }

  return vec4f(color, 1.0);
}
