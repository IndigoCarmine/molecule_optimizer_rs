// Entry point of `GpuMinimizer::minimize`; see `minimize.wgsl`. Every
// invocation runs the minimizations of one structure for some evaluations.

struct Params {
    nactive: u32,
    evals: u32,
    max_iters: u32,
    gtol: f32,
    max_step: f32,
    // vector to return in `xyz`
    result: u32,
    // first entry of `systems` of this dispatch
    base: u32,
    pad: u32,
}

struct Ctl {
    status: u32,
    iter: u32,
    // updates of the inverse Hessian since the last reset (0: identity)
    updates: u32,
    // rejected trials along the current direction
    tries: u32,
    e: f32,
    // directional derivative at the current point
    dg: f32,
    step: f32,
    gmax: f32,
    // update of the inverse Hessian not yet applied to `hess`:
    // ss s s' - rho (h s' + s h'), h = H y
    ss: f32,
    rho: f32,
    // scale of the identity the updates started from
    scale: f32,
    pad: f32,
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let slot = wid.x + wid.y * nwg.x;
    if (slot >= P.nactive) {
        return;
    }
    let sy = systems[P.base + slot];
    lid = li;
    hdr = sy.hdr;
    v0 = sy.v0;
    f0 = sy.f0;
    h0 = sy.h0;
    n = idx[hdr];
    if (lid == 0u) {
        w_ctl = ctl[sy.id];
    }
    var c = workgroupUniformLoad(&w_ctl);
    if (c.status == NEW) {
        for (var a = lid; a < n; a += WG) {
            vecs[vi(VX, a)] = xyz[sy.x0 + a];
        }
        storageBarrier();
        begin(&c);
    }
    for (var it = 0u; it < P.evals && c.status == RUNNING; it++) {
        step(&c);
    }
    storageBarrier();
    for (var a = lid; a < n; a += WG) {
        xyz[sy.x0 + a] = vecs[vi(P.result, a)];
    }
    if (lid == 0u) {
        ctl[sy.id] = c;
    }
}
