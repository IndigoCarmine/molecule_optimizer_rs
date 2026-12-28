// Whole minimizations on the GPU: one workgroup minimizes one structure
// (see `minimize.rs`). This is the part shared by the entry points
// `minimize_main.wgsl` and `hopping.wgsl`, which define Params and Ctl. The Rust side prepends the constants WG, NKIND, the
// force field (MMFF, GAFF; neither: UFF), EXTRA (constraints, fixed atoms or custom torsions) and the status codes. The control state is computed by every invocation
// from reduced values, which are the same for all of them.

struct Sys {
    // template header in `idx`
    hdr: u32,
    // first element in `vecs`, `slots`, `hess` and `xyz`
    v0: u32,
    f0: u32,
    h0: u32,
    x0: u32,
    // structure number (`ctl`)
    id: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> systems: array<Sys>;
@group(0) @binding(2) var<storage, read> idx: array<u32>;
@group(0) @binding(3) var<storage, read> par: array<f32>;
@group(0) @binding(4) var<storage, read_write> vecs: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> slots: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> hess: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> xyz: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> ctl: array<Ctl>;

struct Red {
    sum: vec4<f32>,
    more: vec2<f32>,
    top: f32,
}

var<workgroup> w_ctl: Ctl;
var<workgroup> w_part: array<vec4<f32>, WG>;
var<workgroup> w_more: array<vec2<f32>, WG>;
var<workgroup> w_max: array<f32, WG>;
var<workgroup> w_red: Red;

// vectors of a structure: X, G, trial X, trial G, direction, H G, then two
// sets of s and H y (the pending and the new update)
const VX: u32 = 0u;
const VG: u32 = 1u;
const VXT: u32 = 2u;
const VGT: u32 = 3u;
const VD: u32 = 4u;
const VT: u32 = 5u;
const VU: u32 = 6u;

// constant during one invocation
var<private> lid: u32;
var<private> n: u32;
var<private> v0: u32;
var<private> f0: u32;
var<private> h0: u32;
var<private> hdr: u32;

fn vi(v: u32, a: u32) -> u32 {
    return v0 + v * n + a;
}

fn coord(x: u32, t: u32) -> vec3<f32> {
    return vecs[x + idx[t]].xyz;
}

/// Behind the table of the kinds, if EXTRA: position of a flag per atom.
fn is_fixed(a: u32) -> bool {
    return idx[idx[hdr + 4u + 6u * NKIND] + a] != 0u;
}

/// Sums of `v` and `u` and maximum of `m` over the workgroup.
fn reduce(v: vec4<f32>, u: vec2<f32>, m: f32) -> Red {
    w_part[lid] = v;
    w_more[lid] = u;
    w_max[lid] = m;
    workgroupBarrier();
    if (lid == 0u) {
        var s = vec4<f32>(0.0);
        var t = vec2<f32>(0.0);
        var x = 0.0;
        for (var i = 0u; i < WG; i++) {
            s += w_part[i];
            t += w_more[i];
            x = max(x, w_max[i]);
        }
        w_red = Red(s, t, x);
    }
    return workgroupUniformLoad(&w_red);
}

// ---------------------------------------------------------------------------
// evaluation
// ---------------------------------------------------------------------------

/// Gradient at vector `xv` into `gv`. Returns (energy, sum of the absolute
/// partial energies, gradient · direction) and the largest gradient component.
fn evaluate(xv: u32, gv: u32) -> Red {
    let x = vi(xv, 0u);
    var e = 0.0;
    var ea = 0.0;
    for (var k = 0u; k < NKIND; k++) {
        let h = hdr + 4u + 6u * k;
        let cnt = idx[h];
        let ti = idx[h + 1u];
        let tp = idx[h + 2u];
        let ts = idx[h + 3u];
        let na = idx[h + 4u];
        let np = idx[h + 5u];
        for (var t = lid; t < cnt; t += WG) {
            var v: f32;
            if (EXTRA && k >= 5u) {
                v = term_extra(k, x, ti + na * t, tp + np * t, f0 + ts + na * t);
            } else if (MMFF) {
                v = term_mmff(k, x, ti + na * t, tp + np * t, f0 + ts + na * t);
            } else if (GAFF) {
                v = term_gaff(k, x, ti + na * t, tp + np * t, f0 + ts + na * t);
            } else {
                v = term_uff(k, x, ti + na * t, tp + np * t, f0 + ts + na * t);
            }
            e += v;
            ea += abs(v);
        }
    }
    storageBarrier();
    let inc = idx[hdr + 1u];
    let row = idx[hdr + 2u];
    let rowp = idx[hdr + 3u];
    var gd = 0.0;
    var gm = 0.0;
    for (var a = lid; a < n; a += WG) {
        var g = vec3<f32>(0.0);
        for (var k = idx[inc + a]; k < idx[inc + a + 1u]; k++) {
            g += slots[f0 + idx[k]].xyz;
        }
        let xa = vecs[x + a].xyz;
        let k0 = idx[row];
        for (var k = idx[row + a]; k < idx[row + a + 1u]; k++) {
            let j = idx[k];
            let d = xa - vecs[x + (j & 0x7fffffffu)].xyz;
            let v = pair(dot(d, d), params_at(rowp + 3u * (k - k0)), (j >> 31u) != 0u);
            e += 0.5 * v.x;
            ea += 0.5 * abs(v.x);
            g += v.y * d;
        }
        // without forces and in no update of the Hessian a fixed atom rests
        if (EXTRA && is_fixed(a)) {
            g = vec3<f32>(0.0);
        }
        vecs[vi(gv, a)] = vec4<f32>(g, 0.0);
        gd += dot(g, vecs[vi(VD, a)].xyz);
        let m = abs(g);
        gm = max(gm, max(m.x, max(m.y, m.z)));
    }
    storageBarrier();
    return reduce(vec4<f32>(e, ea, gd, 0.0), vec2<f32>(0.0), gm);
}

/// First trial step along a direction whose longest atom vector is `top`.
fn first_step(top: f32, updates: u32) -> f32 {
    // with the identity as Hessian the length means nothing: go carefully
    let lim = select(P.max_step, 0.2 * P.max_step, updates == 0u);
    return min(1.0, lim / max(top, 1e-20));
}

/// Steepest descent from the current point.
fn restart(c: ptr<function, Ctl>) {
    var v = 0.0;
    var m = 0.0;
    for (var a = lid; a < n; a += WG) {
        let g = vecs[vi(VG, a)];
        vecs[vi(VD, a)] = -g;
        v += dot(g.xyz, g.xyz);
        m = max(m, length(g.xyz));
    }
    storageBarrier();
    let r = reduce(vec4<f32>(v, 0.0, 0.0, 0.0), vec2<f32>(0.0), m);
    (*c).updates = 0u;
    (*c).tries = 0u;
    (*c).dg = -r.sum.x;
    (*c).step = first_step(r.top, 0u);
}

/// First evaluation, at the current point.
fn begin(c: ptr<function, Ctl>) {
    let r = evaluate(VX, VG);
    (*c).e = r.sum.x;
    (*c).gmax = r.top;
    (*c).status = select(RUNNING, CONVERGED, r.top <= P.gtol);
    // infinite or NaN energy
    if (!(abs((*c).e) < 1e30)) {
        (*c).status = STALLED;
    }
    restart(c);
}

/// One evaluation along the current direction and what follows from it.
fn step(c: ptr<function, Ctl>) {
    for (var a = lid; a < n; a += WG) {
        vecs[vi(VXT, a)] = vecs[vi(VX, a)] + (*c).step * vecs[vi(VD, a)];
    }
    storageBarrier();
    let r = evaluate(VXT, VGT);
    let de = r.sum.x - (*c).e;
    // Armijo; or, where the energy change drowns in the rounding error
    // of the sum, the same condition on the slope (approximate Wolfe,
    // Hager & Zhang)
    let ok = de <= 1e-4 * (*c).step * (*c).dg
        || (de <= 3e-6 * r.sum.y && r.sum.z <= -0.9998 * (*c).dg);
    if (!ok) {
        (*c).tries += 1u;
        let q = -0.5 * (*c).dg * (*c).step / (de - (*c).dg * (*c).step);
        (*c).step *= select(0.1, clamp(q, 0.1, 0.5), q > 0.0);
        if ((*c).tries >= 12u) {
            // drop the Hessian once, then give up
            if ((*c).updates == 0u) {
                (*c).status = STALLED;
            } else {
                restart(c);
            }
        }
        return;
    }
    (*c).e = r.sum.x;
    (*c).gmax = r.top;
    (*c).iter += 1u;
    if ((*c).gmax <= P.gtol) {
        (*c).status = CONVERGED;
    } else if ((*c).iter >= P.max_iters) {
        (*c).status = MAX_ITERS;
    }

    // T = H g at the new point. The sweep over the matrix also applies
    // the update of the previous iteration, so that each iteration reads
    // and writes it once. H y = T - H g_old = T + direction.
    let old = VU + 2u * ((*c).updates & 1u);
    let new_ = VU + 2u - 2u * ((*c).updates & 1u);
    let first = (*c).updates == 0u;
    var v = vec4<f32>(0.0);
    var u = vec2<f32>(0.0);
    for (var a = lid; a < n; a += WG) {
        let d = vecs[vi(VD, a)].xyz;
        let g = vecs[vi(VGT, a)].xyz;
        let y = g - vecs[vi(VG, a)].xyz;
        let ds = (*c).step * d;
        var t = g;
        var hy = y;
        if (!first) {
            let sa = vecs[vi(old, a)].xyz;
            let ha = vecs[vi(old + 1u, a)].xyz;
            let fs = (*c).ss * sa - (*c).rho * ha;
            let fh = -(*c).rho * sa;
            let r0 = h0 + 3u * a * n;
            t = vec3<f32>(0.0);
            for (var b = 0u; b < n; b++) {
                let gb = vecs[vi(VGT, b)].xyz;
                let sb = vecs[vi(old, b)].xyz;
                let hb = vecs[vi(old + 1u, b)].xyz;
                let k = r0 + b;
                var hx = vec3<f32>(0.0);
                var hh = vec3<f32>(0.0);
                var hz = vec3<f32>(0.0);
                if ((*c).updates > 1u) {
                    hx = hess[k].xyz;
                    hh = hess[k + n].xyz;
                    hz = hess[k + 2u * n].xyz;
                } else if (a == b) {
                    hx.x = (*c).scale;
                    hh.y = (*c).scale;
                    hz.z = (*c).scale;
                }
                hx += fs.x * sb + fh.x * hb;
                hh += fs.y * sb + fh.y * hb;
                hz += fs.z * sb + fh.z * hb;
                hess[k] = vec4<f32>(hx, 0.0);
                hess[k + n] = vec4<f32>(hh, 0.0);
                hess[k + 2u * n] = vec4<f32>(hz, 0.0);
                t += vec3<f32>(dot(hx, gb), dot(hh, gb), dot(hz, gb));
            }
            hy = t + d;
        }
        vecs[vi(VT, a)] = vec4<f32>(t, 0.0);
        vecs[vi(new_, a)] = vec4<f32>(ds, 0.0);
        vecs[vi(new_ + 1u, a)] = vec4<f32>(hy, 0.0);
        v += vec4<f32>(dot(ds, y), dot(y, y), dot(y, hy), dot(ds, ds));
        u += vec2<f32>(dot(ds, g), dot(hy, g));
    }
    storageBarrier();
    let q = reduce(v, u, 0.0);
    for (var a = lid; a < n; a += WG) {
        vecs[vi(VX, a)] = vecs[vi(VXT, a)];
        vecs[vi(VG, a)] = vecs[vi(VGT, a)];
    }
    if ((*c).status != RUNNING) {
        return;
    }
    (*c).tries = 0u;
    // BFGS update (skipped without clearly positive curvature)
    let good = q.sum.x > 0.0 && q.sum.x * q.sum.x > 1e-8 * q.sum.y * q.sum.w;
    if (!good && first) {
        storageBarrier();
        restart(c);
        return;
    }
    // The identity is scaled before the first update. The usual scale
    // s.y / y.y fits the stiffest bonds and leaves the soft modes far
    // too short steps; the lower bound halves the number of iterations.
    let scale = select(1.0, max(0.01, q.sum.x / q.sum.y), first);
    (*c).scale = select((*c).scale, scale, first);
    (*c).rho = select(0.0, 1.0 / q.sum.x, good);
    (*c).ss = (*c).rho * (1.0 + scale * q.sum.z * (*c).rho);
    // direction -H g with the new update
    let cs = (*c).ss * q.more.x - (*c).rho * scale * q.more.y;
    let ch = -(*c).rho * q.more.x;
    var w = 0.0;
    var m = 0.0;
    for (var a = lid; a < n; a += WG) {
        let sa = vecs[vi(new_, a)].xyz;
        let ha = scale * vecs[vi(new_ + 1u, a)].xyz;
        let d = -(scale * vecs[vi(VT, a)].xyz + cs * sa + ch * ha);
        vecs[vi(new_ + 1u, a)] = vec4<f32>(ha, 0.0);
        vecs[vi(VD, a)] = vec4<f32>(d, 0.0);
        w += dot(d, vecs[vi(VGT, a)].xyz);
        m = max(m, length(d));
    }
    storageBarrier();
    let z = reduce(vec4<f32>(w, 0.0, 0.0, 0.0), vec2<f32>(0.0), m);
    (*c).updates += 1u;
    (*c).dg = z.sum.x;
    (*c).step = first_step(z.top, (*c).updates);
    // not a descent direction (rounding): start over
    if (!((*c).dg < 0.0)) {
        restart(c);
    }
}
