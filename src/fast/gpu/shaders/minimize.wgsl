// Whole minimizations on the GPU: one workgroup minimizes one structure
// (see `minimize.rs`). The Rust side prepends the constants WG, NKIND, the
// force field (MMFF, GAFF; neither: UFF) and the status codes. The control state is computed by every invocation
// from reduced values, which are the same for all of them.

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
// terms
// ---------------------------------------------------------------------------

const PI: f32 = 3.14159265358979;
const RAD2DEG: f32 = 57.29577951308232;
const DEG2RAD: f32 = 0.017453292519943295;

// WGSL only guarantees atan2 / acos to 4096 ULP; this is good to ~1e-7
fn atan01(x0: f32) -> f32 {
    var x = x0;
    var y = 0.0;
    if (x > 0.4142135623730950) {
        y = 0.7853981633974483;
        x = (x - 1.0) / (x + 1.0);
    }
    let z = x * x;
    return y + ((((8.05374449538e-2 * z - 1.38776856032e-1) * z + 1.99777106478e-1) * z
        - 3.33329491539e-1) * z * x + x);
}

/// Angle in [0, pi] with sine `s >= 0` and cosine `c` (any common scale).
fn angle_of(s: f32, c: f32) -> f32 {
    let a = abs(c);
    if (s <= a) {
        let t = atan01(s / max(a, 1e-30));
        return select(t, PI - t, c < 0.0);
    }
    let t = atan01(a / s);
    return select(0.5 * PI - t, 0.5 * PI + t, c < 0.0);
}

fn coord(x: u32, t: u32) -> vec3<f32> {
    return vecs[x + idx[t]].xyz;
}

struct Angle {
    u: vec3<f32>,
    v: vec3<f32>,
    lu: f32,
    lv: f32,
    cos: f32,
    sin: f32,
}

fn angle_geom(p1: vec3<f32>, p2: vec3<f32>, p3: vec3<f32>) -> Angle {
    var r: Angle;
    let a = p1 - p2;
    let b = p3 - p2;
    r.lu = max(length(a), 1e-10);
    r.lv = max(length(b), 1e-10);
    r.u = a / r.lu;
    r.v = b / r.lv;
    r.cos = clamp(dot(r.u, r.v), -1.0, 1.0);
    r.sin = length(cross(r.u, r.v));
    return r;
}

fn put(s: u32, g: vec3<f32>) {
    slots[s] = vec4<f32>(g, 0.0);
}

/// Forces of an angle term from dE/dcos.
fn put_angle(r: Angle, dc: f32, s: u32) {
    let g0 = dc * (r.v - r.cos * r.u) / r.lu;
    let g2 = dc * (r.u - r.cos * r.v) / r.lv;
    put(s, g0);
    put(s + 1u, -g0 - g2);
    put(s + 2u, g2);
}

struct Dihedral {
    r0: vec3<f32>,
    r1: vec3<f32>,
    r3: vec3<f32>,
    t0: vec3<f32>,
    t1: vec3<f32>,
    d0: f32,
    d1: f32,
    cos: f32,
}

fn dihedral(x: u32, t: u32) -> Dihedral {
    var h: Dihedral;
    let p2 = coord(x, t + 1u);
    let p3 = coord(x, t + 2u);
    h.r0 = coord(x, t) - p2;
    h.r1 = p3 - p2;
    h.r3 = coord(x, t + 3u) - p3;
    let a = cross(h.r0, h.r1);
    let b = cross(-h.r1, h.r3);
    h.d0 = max(length(a), 1e-5);
    h.d1 = max(length(b), 1e-5);
    h.t0 = a / h.d0;
    h.t1 = b / h.d1;
    h.cos = clamp(dot(h.t0, h.t1), -1.0, 1.0);
    return h;
}

/// Forces of a torsion term from dE/dcos (no division by the sine).
fn put_dihedral(h: Dihedral, dc: f32, s: u32) {
    let a = dc * (h.t1 - h.cos * h.t0) / h.d0;
    let b = dc * (h.t0 - h.cos * h.t1) / h.d1;
    let g0 = cross(h.r1, a);
    let g3 = cross(h.r1, b);
    // d(r0 x r1), d(-r1 x r3) with respect to r1
    let gr1 = cross(a, h.r0) - cross(h.r3, b);
    put(s, g0);
    put(s + 1u, -g0 - gr1);
    put(s + 2u, gr1 - g3);
    put(s + 3u, g3);
}

/// Forces of an out-of-plane term (Wilson angle): `sc`, `cc` sine and
/// cosine of the angle, `de` its derivative.
fn put_oop(ji: vec3<f32>, jk: vec3<f32>, jl: vec3<f32>, dji: f32, djk: f32, djl: f32,
           sc: f32, cc: f32, de: f32, s: u32) {
    let ct = clamp(dot(ji, jk), -1.0, 1.0);
    let st2 = max(1.0 - ct * ct, 1e-8);
    let t1 = cc * sqrt(st2);
    let t2 = sc / (cc * st2);
    let g0 = de * (cross(jl, jk) / t1 - (ji - jk * ct) * t2) / dji;
    let g2 = de * (cross(ji, jl) / t1 - (jk - ji * ct) * t2) / djk;
    let g3 = de * (cross(jk, ji) / t1 - jl * (sc / cc)) / djl;
    put(s, g0);
    put(s + 1u, -g0 - g2 - g3);
    put(s + 2u, g2);
    put(s + 3u, g3);
}

const MDYNE: f32 = 143.9325;

/// Term of kind `k` with atoms `idx[t..]`, parameters `par[p..]`; writes the
/// gradients to `slots[s..]` and returns the energy.
fn term_mmff(k: u32, x: u32, t: u32, p: u32, s: u32) -> f32 {
    switch k {
        case 0u: { // bond: r0, kb
            let d = coord(x, t) - coord(x, t + 1u);
            let r = max(length(d), 1e-10);
            let q = r - par[p];
            let kb = MDYNE * par[p + 1u];
            let g = kb * q * (1.0 - 3.0 * q + (14.0 / 3.0) * q * q) / r * d;
            put(s, g);
            put(s + 1u, -g);
            return 0.5 * kb * q * q * (1.0 - 2.0 * q + (7.0 / 3.0) * q * q);
        }
        case 1u: { // angle: theta0, ka, linear
            let r = angle_geom(coord(x, t), coord(x, t + 1u), coord(x, t + 2u));
            let ka = par[p + 1u];
            if (par[p + 2u] > 0.5) {
                put_angle(r, MDYNE * ka, s);
                return MDYNE * ka * (1.0 + r.cos);
            }
            const C2: f32 = MDYNE * DEG2RAD * DEG2RAD;
            const CB: f32 = -0.006981317;
            let q = RAD2DEG * angle_of(r.sin, r.cos) - par[p];
            let de = RAD2DEG * C2 * ka * q * (1.0 + 1.5 * CB * q);
            put_angle(r, -de / max(r.sin, 1e-4), s);
            return 0.5 * C2 * ka * q * q * (1.0 + CB * q);
        }
        case 2u: { // stretch-bend: r1, r2, theta0, k1, k2
            const C5: f32 = MDYNE * DEG2RAD;
            let r = angle_geom(coord(x, t), coord(x, t + 1u), coord(x, t + 2u));
            let q = RAD2DEG * angle_of(r.sin, r.cos) - par[p + 2u];
            let k1 = C5 * par[p + 3u];
            let k2 = C5 * par[p + 4u];
            let st = k1 * (r.lu - par[p]) + k2 * (r.lv - par[p + 1u]);
            let dc = -RAD2DEG * st / max(r.sin, 1e-4);
            let g0 = dc * (r.v - r.cos * r.u) / r.lu + k1 * q * r.u;
            let g2 = dc * (r.u - r.cos * r.v) / r.lv + k2 * q * r.v;
            put(s, g0);
            put(s + 1u, -g0 - g2);
            put(s + 2u, g2);
            return q * st;
        }
        case 3u: { // out-of-plane: koop
            const C2: f32 = MDYNE * DEG2RAD * DEG2RAD;
            let pj = coord(x, t + 1u);
            let a = coord(x, t) - pj;
            let b = coord(x, t + 2u) - pj;
            let c = coord(x, t + 3u) - pj;
            let la = max(length(a), 1e-10);
            let lb = max(length(b), 1e-10);
            let lc = max(length(c), 1e-10);
            let ji = a / la;
            let jk = b / lb;
            let jl = c / lc;
            let nn = cross(jk, ji);
            let sc = clamp(dot(jl, nn / max(length(nn), 1e-10)), -1.0, 1.0);
            let cc = max(sqrt(max(1.0 - sc * sc, 0.0)), 1e-4);
            let chi = sign(sc) * RAD2DEG * angle_of(abs(sc), cc);
            put_oop(ji, jk, jl, la, lb, lc, sc, cc, RAD2DEG * C2 * par[p] * chi, s);
            return 0.5 * C2 * par[p] * chi * chi;
        }
        default: { // torsion: v1, v2, v3
            let h = dihedral(x, t);
            let c = h.cos;
            let v = vec3<f32>(par[p], par[p + 1u], par[p + 2u]);
            put_dihedral(h, 0.5 * (v.x - 4.0 * v.y * c + v.z * (12.0 * c * c - 3.0)), s);
            return 0.5 * (v.x * (1.0 + c) + 2.0 * v.y * (1.0 - c * c)
                + v.z * (1.0 + c * (4.0 * c * c - 3.0)));
        }
    }
}

/// cos(o x) and its derivative by cos(x) for the orders UFF uses.
fn cheb(o: u32, c: f32) -> vec2<f32> {
    let c2 = c * c;
    switch o {
        case 1u: { return vec2<f32>(c, 1.0); }
        case 2u: { return vec2<f32>(2.0 * c2 - 1.0, 4.0 * c); }
        case 3u: { return vec2<f32>(c * (4.0 * c2 - 3.0), 12.0 * c2 - 3.0); }
        case 4u: { return vec2<f32>(8.0 * c2 * (c2 - 1.0) + 1.0, 16.0 * c * (2.0 * c2 - 1.0)); }
        case 6u: {
            return vec2<f32>(((32.0 * c2 - 48.0) * c2 + 18.0) * c2 - 1.0,
                12.0 * c * ((16.0 * c2 - 16.0) * c2 + 3.0));
        }
        default: { return vec2<f32>(0.0); }
    }
}

fn term_uff(k: u32, x: u32, t: u32, p: u32, s: u32) -> f32 {
    switch k {
        case 0u: { // bond: r0, k
            let d = coord(x, t) - coord(x, t + 1u);
            let r = max(length(d), 1e-10);
            let q = r - par[p];
            let g = par[p + 1u] * q / r * d;
            put(s, g);
            put(s + 1u, -g);
            return 0.5 * par[p + 1u] * q * q;
        }
        case 1u: { // angle: fc, c0, c1, c2, theta0, order
            let r = angle_geom(coord(x, t), coord(x, t + 1u), coord(x, t + 2u));
            let fc = par[p];
            let o = u32(par[p + 5u]);
            let c = r.cos;
            if (o == 0u) {
                let h = cheb(2u, c);
                put_angle(r, fc * (par[p + 2u] + par[p + 3u] * h.y), s);
                return fc * (par[p + 1u] + par[p + 2u] * c + par[p + 3u] * h.x);
            }
            var h = cheb(o, c);
            if (o == 1u) {
                h = -h;
            }
            let f = fc / f32(o * o);
            var e = f * (1.0 - h.x);
            var dc = -f * h.y;
            if (c > 0.8660) {
                let corr = exp(-20.0 * (angle_of(r.sin, c) - par[p + 4u] + 0.25));
                e += corr;
                dc += 20.0 * corr / max(r.sin, 1e-4);
            }
            put_angle(r, dc, s);
            return e;
        }
        case 2u: { // torsion: fc / 2, cos_term, order
            let h = dihedral(x, t);
            let q = cheb(u32(par[p + 2u]), h.cos);
            put_dihedral(h, -par[p] * par[p + 1u] * q.y, s);
            return par[p] * (1.0 - par[p + 1u] * q.x);
        }
        default: { // inversion: fc, c0, c1, c2
            let pj = coord(x, t + 1u);
            let a = coord(x, t) - pj;
            let b = coord(x, t + 2u) - pj;
            let c = coord(x, t + 3u) - pj;
            let la = max(length(a), 1e-10);
            let lb = max(length(b), 1e-10);
            let lc = max(length(c), 1e-10);
            let ji = a / la;
            let jk = b / lb;
            let jl = c / lc;
            let nn = cross(jk, ji);
            let cy = clamp(dot(jl, nn / max(length(nn), 1e-10)), -1.0, 1.0);
            let sy = max(sqrt(max(1.0 - cy * cy, 0.0)), 1e-4);
            let de = -par[p] * (par[p + 2u] * cy + 4.0 * par[p + 3u] * cy * sy);
            put_oop(ji, jk, jl, la, lb, lc, cy, sy, de, s);
            return par[p] * (par[p + 1u] + par[p + 2u] * sy + par[p + 3u] * (2.0 * sy * sy - 1.0));
        }
    }
}

/// GAFF; its bonds have the form and the table of UFF's.
fn term_gaff(k: u32, x: u32, t: u32, p: u32, s: u32) -> f32 {
    switch k {
        case 0u: {
            return term_uff(0u, x, t, p, s);
        }
        case 1u: { // angle: k, theta0
            let r = angle_geom(coord(x, t), coord(x, t + 1u), coord(x, t + 2u));
            let q = angle_of(r.sin, r.cos) - par[p + 1u];
            var f = q / max(r.sin, 1e-4);
            if (par[p + 1u] > 3.14159 && r.cos < 0.0 && r.sin < 0.01) {
                // theta0 = 180 degrees: the limit at the straight angle
                f = -1.0;
            }
            put_angle(r, -2.0 * par[p] * f, s);
            return par[p] * q * q;
        }
        default: { // torsion, improper: k, cos(phase), periodicity
            let h = dihedral(x, t);
            // T_n(cos) and U_(n-1)(cos)
            var a = vec2<f32>(1.0, 0.0);
            var b = vec2<f32>(h.cos, 1.0);
            let m = u32(par[p + 2u]);
            for (var i = 0u; i < m; i++) {
                let c = 2.0 * h.cos * b - a;
                a = b;
                b = c;
            }
            put_dihedral(h, par[p] * par[p + 1u] * f32(m) * a.y, s);
            return par[p] * (1.0 + par[p + 1u] * a.x);
        }
    }
}

/// Pair energy (x) and dE/dr / r (y); `q` = pair parameters.
fn pair(r2: f32, p: u32, flag: bool) -> vec2<f32> {
    let r = sqrt(max(r2, 1e-12));
    let q = vec3<f32>(par[p], par[p + 1u], par[p + 2u]);
    if (MMFF) { // R*, eps, scaled charge product
        let x = r / q.x;
        let x2 = x * x;
        let x6 = x2 * x2 * x2;
        let w = 1.0 / (x6 * x + 0.12);
        let a = 1.07 / (x + 0.07);
        let a2 = a * a;
        let a7 = q.y * a2 * a2 * a2 * a;
        let b = 1.12 * w - 2.0;
        let c = 1.0 / (r + 0.05);
        let el = q.z * select(c, c * c, flag);
        let dv = -7.0 * a7 * (b / (x + 0.07) + 1.12 * x6 * w * w) / q.x;
        let dl = -select(1.0, 2.0, flag) * el * c;
        return vec2<f32>(a7 * b + el, (dv + dl) / r);
    }
    // UFF: x_ij, D_ij, cutoff; GAFF: x_ij, D_ij, scaled charge product
    if (!GAFF && r > q.z) {
        return vec2<f32>(0.0);
    }
    let x = q.x / r;
    let x2 = x * x;
    let x6 = x2 * x2 * x2;
    let v = vec2<f32>(q.y * x6 * (x6 - 2.0), 12.0 * q.y * x6 * (1.0 - x6) / r / r);
    if (GAFF) {
        let el = q.z / r;
        return v + vec2<f32>(el, -el / r / r);
    }
    return v;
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
            if (MMFF) {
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
            let v = pair(dot(d, d), rowp + 3u * (k - k0), (j >> 31u) != 0u);
            e += 0.5 * v.x;
            ea += 0.5 * abs(v.x);
            g += v.y * d;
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
        let r = evaluate(VX, VG);
        c.e = r.sum.x;
        c.gmax = r.top;
        c.status = select(RUNNING, CONVERGED, r.top <= P.gtol);
        // infinite or NaN energy
        if (!(abs(c.e) < 1e30)) {
            c.status = STALLED;
        }
        restart(&c);
    }
    for (var it = 0u; it < P.evals && c.status == RUNNING; it++) {
        for (var a = lid; a < n; a += WG) {
            vecs[vi(VXT, a)] = vecs[vi(VX, a)] + c.step * vecs[vi(VD, a)];
        }
        storageBarrier();
        let r = evaluate(VXT, VGT);
        let de = r.sum.x - c.e;
        // Armijo; or, where the energy change drowns in the rounding error
        // of the sum, the same condition on the slope (approximate Wolfe,
        // Hager & Zhang)
        let ok = de <= 1e-4 * c.step * c.dg
            || (de <= 3e-6 * r.sum.y && r.sum.z <= -0.9998 * c.dg);
        if (!ok) {
            c.tries += 1u;
            let q = -0.5 * c.dg * c.step / (de - c.dg * c.step);
            c.step *= select(0.1, clamp(q, 0.1, 0.5), q > 0.0);
            if (c.tries >= 12u) {
                // drop the Hessian once, then give up
                if (c.updates == 0u) {
                    c.status = STALLED;
                } else {
                    restart(&c);
                }
            }
            continue;
        }
        c.e = r.sum.x;
        c.gmax = r.top;
        c.iter += 1u;
        if (c.gmax <= P.gtol) {
            c.status = CONVERGED;
        } else if (c.iter >= P.max_iters) {
            c.status = MAX_ITERS;
        }

        // T = H g at the new point. The sweep over the matrix also applies
        // the update of the previous iteration, so that each iteration reads
        // and writes it once. H y = T - H g_old = T + direction.
        let old = VU + 2u * (c.updates & 1u);
        let new_ = VU + 2u - 2u * (c.updates & 1u);
        let first = c.updates == 0u;
        var v = vec4<f32>(0.0);
        var u = vec2<f32>(0.0);
        for (var a = lid; a < n; a += WG) {
            let d = vecs[vi(VD, a)].xyz;
            let g = vecs[vi(VGT, a)].xyz;
            let y = g - vecs[vi(VG, a)].xyz;
            let ds = c.step * d;
            var t = g;
            var hy = y;
            if (!first) {
                let sa = vecs[vi(old, a)].xyz;
                let ha = vecs[vi(old + 1u, a)].xyz;
                let fs = c.ss * sa - c.rho * ha;
                let fh = -c.rho * sa;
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
                    if (c.updates > 1u) {
                        hx = hess[k].xyz;
                        hh = hess[k + n].xyz;
                        hz = hess[k + 2u * n].xyz;
                    } else if (a == b) {
                        hx.x = c.scale;
                        hh.y = c.scale;
                        hz.z = c.scale;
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
        if (c.status != RUNNING) {
            break;
        }
        c.tries = 0u;
        // BFGS update (skipped without clearly positive curvature)
        let good = q.sum.x > 0.0 && q.sum.x * q.sum.x > 1e-8 * q.sum.y * q.sum.w;
        if (!good && first) {
            storageBarrier();
            restart(&c);
            continue;
        }
        // The identity is scaled before the first update. The usual scale
        // s.y / y.y fits the stiffest bonds and leaves the soft modes far
        // too short steps; the lower bound halves the number of iterations.
        let scale = select(1.0, max(0.01, q.sum.x / q.sum.y), first);
        c.scale = select(c.scale, scale, first);
        c.rho = select(0.0, 1.0 / q.sum.x, good);
        c.ss = c.rho * (1.0 + scale * q.sum.z * c.rho);
        // direction -H g with the new update
        let cs = c.ss * q.more.x - c.rho * scale * q.more.y;
        let ch = -c.rho * q.more.x;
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
        c.updates += 1u;
        c.dg = z.sum.x;
        c.step = first_step(z.top, c.updates);
        // not a descent direction (rounding): start over
        if (!(c.dg < 0.0)) {
            restart(&c);
        }
    }
    storageBarrier();
    for (var a = lid; a < n; a += WG) {
        xyz[sy.x0 + a] = vecs[vi(P.result, a)];
    }
    if (lid == 0u) {
        ctl[sy.id] = c;
    }
}
