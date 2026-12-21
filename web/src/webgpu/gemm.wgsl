struct Params {
  n: u32,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

const TILE: u32 = 64u;
const BK: u32 = 16u;
const THREADS: u32 = 256u;

// A is stored transposed so each thread reads its four rows from consecutive addresses.
var<workgroup> tile_a: array<f32, 1024>;
var<workgroup> tile_b: array<f32, 1024>;

@compute @workgroup_size(16, 16)
fn main(
  @builtin(workgroup_id) group: vec3u,
  @builtin(local_invocation_id) local: vec3u,
  @builtin(local_invocation_index) tid: u32,
) {
  let n = params.n;
  let row0 = group.y * TILE;
  let col0 = group.x * TILE;
  var acc: array<f32, 16>;

  for (var k0 = 0u; k0 < n; k0 += BK) {
    for (var i = 0u; i < TILE * BK / THREADS; i++) {
      let index = tid + i * THREADS;
      let ar = row0 + index / BK;
      let ak = k0 + index % BK;
      var av = 0.0;
      if (ar < n && ak < n) {
        av = a[ar * n + ak];
      }
      tile_a[(index % BK) * TILE + index / BK] = av;

      let bk = k0 + index / TILE;
      let bc = col0 + index % TILE;
      var bv = 0.0;
      if (bk < n && bc < n) {
        bv = b[bk * n + bc];
      }
      tile_b[index] = bv;
    }
    workgroupBarrier();

    for (var k = 0u; k < BK; k++) {
      var a_reg: array<f32, 4>;
      var b_reg: array<f32, 4>;
      for (var i = 0u; i < 4u; i++) {
        a_reg[i] = tile_a[k * TILE + local.y * 4u + i];
        b_reg[i] = tile_b[k * TILE + local.x * 4u + i];
      }
      for (var i = 0u; i < 4u; i++) {
        for (var j = 0u; j < 4u; j++) {
          acc[i * 4u + j] = fma(a_reg[i], b_reg[j], acc[i * 4u + j]);
        }
      }
    }
    workgroupBarrier();
  }

  for (var i = 0u; i < 4u; i++) {
    for (var j = 0u; j < 4u; j++) {
      let row = row0 + local.y * 4u + i;
      let col = col0 + local.x * 4u + j;
      if (row < n && col < n) {
        c[row * n + col] = acc[i * 4u + j];
      }
    }
  }
}
