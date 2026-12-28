// Preconditioned L-BFGS for one large aggregate (see `aggregate.rs`). Every
// pass works on the whole system; `control` and `solve` decide.
// The Rust side prepends the force field (MMFF, GAFF), M (L-BFGS memory),
// NKIND, SPLIT, SLICE, ALL (renew the blocks in this step), EXTRA (constraints, fixed atoms or custom torsions) and
// the status codes, and appends `terms.wgsl` and, if EXTRA, `extra.wgsl`.

struct Params {
    n: u32,
    nblocks: u32,
    nslots: u32,
    // positions in `idx`: terms, rows of slots per atom, pair ids, blocks,
    // block of every atom, entries of the blocks
    hdr: u32,
    inc: u32,
    ids: u32,
    blocks: u32,
    place: u32,
    entries: u32,
    // position in `vecs`: parameters of a pair id
    kinds: u32,
    stride: u32,
    max_iters: u32,
    gtol: f32,
    damping: f32,
    cutoff2: f32,
    // elements of `blk` and `red` per descent
    nblk: u32,
    nred: u32,
    // position in `blk` of the lists of near pairs
    lists: u32,
    // descents side by side
    lanes: u32,
    near: f32,
    // number of pair parameters
    nkinds: u32,
    // most near pairs of an atom
    list: u32,
    pad0: u32,
    pad1: u32,
}

struct Ctl {
    status: u32,
    // which half of `pos` and of the gradients holds the current structure
    cur: u32,
    accepted: u32,
    iter: u32,
    evals: u32,
    tries: u32,
    // stored updates and the place of the next one
    count: u32,
    head: u32,
    e_hi: i32,
    e_lo: i32,
    step: f32,
    slope: f32,
    gmax: f32,
    // Å per unit of `pos`
    unit: f32,
    // the update of this step is stored
    fresh: u32,
    max_step: f32,
    // failed line searches since the last accepted step
    stalls: u32,
    // Å between near molecules; exact energy before, and how often it rose
    near: f32,
    ref_hi: i32,
    ref_lo: i32,
    rises: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    a: array<f32, M>,
    c: array<f32, M>,
    // s_i . y_j, y_i . H y_j
    sy: array<f32, MM>,
    yy: array<f32, MM>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> idx: array<u32>;
@group(0) @binding(2) var<storage, read> par: array<f32>;
@group(0) @binding(3) var<storage, read_write> pos: array<vec4<i32>>;
@group(0) @binding(4) var<storage, read_write> vecs: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> slots: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> blk: array<f32>;
@group(0) @binding(7) var<storage, read_write> red: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> ctl: array<Ctl>;

// vectors: two gradients, direction, H g, then s, y and H y of every update
const VP: u32 = 2u;
const VH: u32 = 3u;
const VS: u32 = 4u;
const VY: u32 = 4u + M;
const VZ: u32 = 4u + 2u * M;
// gradient (and energy) of the far pairs at the last exact evaluation
const VF: u32 = 4u + 3u * M;
const NVEC: u32 = 5u + 3u * M;

const WG: u32 = 64u;
// atoms per workgroup in the pair loop, invocations per atom
const ROWS: u32 = WG / SPLIT;
// the same for the loop over near pairs
const NEAR_ROWS: u32 = WG / NEAR_SPLIT;
const ESCALE: f32 = 1048576.0;

/// Coordinates relative to the first atom of the term: no digits are lost.
var<private> origin: vec3<i32>;

fn set_origin(t: Term, x: u32) {
    origin = pos[x + idx[t.atoms]].xyz;
    if (EXTRA && t.kind == 8u) {
        // a position constraint
        origin = vec3<i32>(0);
    }
}

fn coord(x: u32, t: u32) -> vec3<f32> {
    return vec3<f32>(pos[x + idx[t]].xyz - origin) * ctl[rep].unit;
}

/// Number of the descent. Several descents of one system run side by side,
/// so that they share the idle time between the passes.
var<private> rep: u32;

/// Behind the table of the kinds, if EXTRA: position of a flag per atom.
fn is_fixed(i: u32) -> bool {
    return idx[idx[P.hdr + 4u + 6u * NKIND] + i] != 0u;
}

fn other() -> u32 {
    return 1u - ctl[rep].cur;
}

/// Start of half `h` of the positions.
fn half(h: u32) -> u32 {
    return (2u * rep + h) * P.n;
}

/// Start of vector `v`.
fn row(v: u32) -> u32 {
    return (rep * NVEC + v) * P.n;
}

fn running() -> bool {
    return ctl[rep].status <= RUNNING;
}

fn unfinished() -> bool {
    return running() || ctl[rep].status == WAITING;
}

struct Term {
    kind: u32,
    atoms: u32,
    par: u32,
    slot: u32,
    na: u32,
}

/// Term `t` of all tables; `na` = 0 behind the last one.
fn term_of(t0: u32) -> Term {
    var t = t0;
    for (var k = 0u; k < NKIND; k++) {
        let h = P.hdr + 4u + 6u * k;
        if (t < idx[h]) {
            let na = idx[h + 4u];
            return Term(k, idx[h + 1u] + na * t, idx[h + 2u] + idx[h + 5u] * t, rep * 2u * P.nslots + idx[h + 3u] + na * t, na);
        }
        t -= idx[h];
    }
    return Term(0u, 0u, 0u, 0u, 0u);
}

// ---------------------------------------------------------------------------
// energy and gradient of the trial structure
// ---------------------------------------------------------------------------

@compute @workgroup_size(WG)
fn bonded(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    rep = id.z;
    if (running()) {
        bonded_term(id.x + id.y * nw.x * WG, half(other()));
    }
}

/// The same for the current structure.
@compute @workgroup_size(WG)
fn bonded_cur(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    rep = id.z;
    if (unfinished()) {
        bonded_term(id.x + id.y * nw.x * WG, half(ctl[rep].cur));
    }
}

fn bonded_term(i: u32, x: u32) {
    let t = term_of(i);
    if (t.na == 0u) {
        return;
    }
    set_origin(t, x);
    var e: f32;
    if (EXTRA && t.kind >= 5u) {
        e = term_extra(t.kind, x, t.atoms, t.par, t.slot);
    } else if (MMFF) {
        e = term_mmff(t.kind, x, t.atoms, t.par, t.slot);
    } else if (GAFF) {
        e = term_gaff(t.kind, x, t.atoms, t.par, t.slot);
    } else {
        e = term_uff(t.kind, x, t.atoms, t.par, t.slot);
    }
    slots[t.slot].w = e;
}

fn pair_id(i: u32, j: u32) -> u32 {
    let k = i * P.stride + j;
    return (idx[P.ids + (k >> 1u)] >> (16u * (k & 1u))) & 0xffffu;
}

var<workgroup> w4: array<vec4<f32>, WG>;
var<workgroup> w5: array<vec2<f32>, WG>;

/// List of the near pairs of an atom: their number, then `j << 16 | pair id`.
fn list_of(i: u32) -> u32 {
    return P.lists + (rep * P.n + i) * (P.list + 1u);
}

/// Structure of the last exact evaluation.
fn base() -> u32 {
    return (2u * P.lanes + rep) * P.n;
}

/// Adds the bonded terms to the pair sum `g` (w: energy) of atom `i`, stores
/// the gradient in half `h`; the energy as an integer (differences are
/// exact), slope and largest component.
fn finish_atom(i: u32, h: u32, g0: vec4<f32>) -> vec4<f32> {
    var g = g0;
    for (var s = idx[P.inc + i]; s < idx[P.inc + i + 1u]; s++) {
        g += slots[rep * 2u * P.nslots + idx[s]];
    }
    if (EXTRA && is_fixed(i)) {
        g = vec4<f32>(vec3<f32>(0.0), g.w);
    }
    vecs[row(h) + i] = vec4<f32>(g.xyz, 0.0);
    // (strong constraints can have much energy; the sum must fit 2^31 / 16)
    let top = min(1e6, 1.2e8 / f32(P.n));
    let w = clamp(g.w, -top, top) * 16.0;
    let hi = floor(w);
    let a = abs(g.xyz);
    return vec4<f32>(hi, round((w - hi) * 65536.0), dot(g.xyz, vecs[row(VP) + i].xyz), max(a.x, max(a.y, a.z)));
}

/// Trial structure: near pairs, and the far pairs with the forces they had at
/// the last exact evaluation.
@compute @workgroup_size(WG)
fn atoms(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    rep = wid.z;
    let i = wid.x * NEAR_ROWS + lid / NEAR_SPLIT;
    let part = lid % NEAR_SPLIT;
    let live = i < P.n && running();
    let x = half(other());
    var g = vec4<f32>(0.0);
    if (live) {
        let at = pos[x + i].xyz;
        let unit = ctl[rep].unit;
        let l = list_of(i);
        let end = l + 1u + bitcast<u32>(blk[l]);
        let kinds = P.kinds;
        for (var w = l + 1u + part; w < end; w += NEAR_SPLIT) {
            let v = bitcast<u32>(blk[w]);
            let d = vec3<f32>(at - pos[x + (v >> 16u)].xyz) * unit;
            let q = vecs[kinds + (v & 0xffffu)];
            let f = pair(dot(d, d), q.xyz, q.w != 0.0);
            g += vec4<f32>(f.y * d, 0.5 * f.x);
        }
    }
    w4[lid] = g;
    workgroupBarrier();
    var r = vec4<f32>(0.0);
    if (part == 0u && live) {
        for (var k = 1u; k < NEAR_SPLIT; k++) {
            g += w4[lid + k];
        }
        let far = vecs[row(VF) + i];
        let d = vec3<f32>(pos[x + i].xyz - pos[base() + i].xyz) * ctl[rep].unit;
        r = finish_atom(i, other(), g + far + vec4<f32>(0.0, 0.0, 0.0, dot(far.xyz, d)));
    }
    workgroupBarrier();
    w4[lid] = r;
    workgroupBarrier();
    if (lid == 0u) {
        for (var k = NEAR_SPLIT; k < WG; k += NEAR_SPLIT) {
            r = vec4<f32>(r.xyz + w4[k].xyz, max(r.w, w4[k].w));
        }
        red[rep * P.nred + wid.x] = r;
    }
}

var<workgroup> w_count: array<u32, WG>;

/// Box around block `b`: lowest and highest corner.
fn corners(b: u32) -> u32 {
    return P.kinds + P.nkinds + 2u * (rep * P.nblocks + b);
}

@compute @workgroup_size(WG)
fn boxes(@builtin(global_invocation_id) id: vec3<u32>) {
    rep = id.z;
    if (id.x >= P.nblocks || !unfinished()) {
        return;
    }
    let b = P.blocks + 3u * id.x;
    let list = idx[b];
    let na = idx[b + 1u];
    let x = half(ctl[rep].cur);
    var lo = pos[x + idx[list]].xyz;
    var hi = lo;
    for (var k = 1u; k < na; k++) {
        let p = pos[x + idx[list + k]].xyz;
        lo = min(lo, p);
        hi = max(hi, p);
    }
    // (f32 is precise enough for a selection)
    vecs[corners(id.x)] = vec4<f32>(vec3<f32>(lo) * ctl[rep].unit, 0.0);
    vecs[corners(id.x) + 1u] = vec4<f32>(vec3<f32>(hi) * ctl[rep].unit, 0.0);
}

/// Whether the gap between the boxes of block `lo`..`hi` and of atom `j` is
/// small. Whole molecules are near or far, because the forces of parts with a
/// charge change too much; and atoms in contact are always near.
fn is_near(lo: vec3<f32>, hi: vec3<f32>, j: u32) -> bool {
    let c = corners(idx[P.place + 2u * j]);
    let d = max(max(vecs[c].xyz - hi, lo - vecs[c + 1u].xyz), vec3<f32>(0.0));
    return dot(d, d) < ctl[rep].near * ctl[rep].near;
}

/// Current structure with all pairs; makes the lists of near pairs. Pairs
/// that do not fit a list count as far.
@compute @workgroup_size(WG)
fn exact(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    rep = wid.z;
    let i = wid.x;
    let live = i < P.n && unfinished();
    let x = half(ctl[rep].cur);
    let unit = ctl[rep].unit;
    let ids = P.ids + i * (P.stride >> 1u);
    let l = list_of(i);
    var count = 0u;
    let own = corners(idx[P.place + 2u * i]);
    let lo = vecs[own].xyz;
    let hi = vecs[own + 1u].xyz;
    if (live) {
        for (var w = lid; 2u * w < P.n; w += WG) {
            let word = idx[ids + w];
            for (var h = 0u; h < 2u; h++) {
                if (((word >> (16u * h)) & 0xffffu) != 0u) {
                    count += u32(is_near(lo, hi, 2u * w + h));
                }
            }
        }
    }
    w_count[lid] = count;
    workgroupBarrier();
    var near = vec4<f32>(0.0);
    var far = vec4<f32>(0.0);
    if (live) {
        var to = 0u;
        for (var k = 0u; k < lid; k++) {
            to += w_count[k];
        }
        let at = pos[x + i].xyz;
        for (var w = lid; 2u * w < P.n; w += WG) {
            let word = idx[ids + w];
            for (var h = 0u; h < 2u; h++) {
                let k = (word >> (16u * h)) & 0xffffu;
                if (k == 0u) {
                    continue;
                }
                let j = 2u * w + h;
                let d = vec3<f32>(at - pos[x + j].xyz) * unit;
                let q = vecs[P.kinds + k];
                let r2 = dot(d, d);
                let f = pair(r2, q.xyz, q.w != 0.0);
                let v = vec4<f32>(f.y * d, 0.5 * f.x);
                if (to < P.list && is_near(lo, hi, j)) {
                    near += v;
                    blk[l + 1u + to] = bitcast<f32>((j << 16u) | k);
                    to++;
                } else {
                    far += v;
                }
            }
        }
    }
    w4[lid] = near;
    w_far[lid] = far;
    workgroupBarrier();
    if (lid != 0u) {
        return;
    }
    var r = vec4<f32>(0.0);
    if (live) {
        for (var k = 1u; k < WG; k++) {
            near += w4[k];
            far += w_far[k];
            count += w_count[k];
        }
        blk[l] = bitcast<f32>(min(count, P.list));
        vecs[row(VF) + i] = far;
        pos[base() + i] = pos[x + i];
        let before = vecs[row(ctl[rep].cur) + i];
        r = finish_atom(i, ctl[rep].cur, near + far);
        // the update of this step keeps its difference of gradients
        let o = row(other()) + i;
        vecs[o] += vecs[row(ctl[rep].cur) + i] - before;
        if (count > P.list) {
            r.w = 1e35;
        }
    }
    red[rep * P.nred + i] = r;
}

var<workgroup> w_far: array<vec4<f32>, WG>;

/// Takes over the exact energy and gradient. Only here a descent ends.
@compute @workgroup_size(WG)
fn refit(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    rep = wid.z;
    let s = sums(lid, P.n);
    if (lid != 0u || !unfinished()) {
        return;
    }
    ctl[rep].status = RUNNING;
    ctl[rep].tries = 0u;
    // a new direction, also after a rejected step
    ctl[rep].accepted = 1u;
    // Far forces that change too much show in a rising energy.
    let de = f32(s.hi - ctl[rep].ref_hi) * 65536.0 + f32(s.lo - ctl[rep].ref_lo);
    if (de > 0.01 * ESCALE && ctl[rep].iter > 0u) {
        ctl[rep].rises += 1u;
        if (ctl[rep].rises >= 3u) {
            ctl[rep].rises = 0u;
            ctl[rep].near *= 1.4;
        }
    }
    ctl[rep].ref_hi = s.hi;
    ctl[rep].ref_lo = s.lo;
    ctl[rep].e_hi = s.hi;
    ctl[rep].e_lo = s.lo;
    ctl[rep].gmax = s.gmax;
    if (s.gmax <= P.gtol) {
        ctl[rep].status = CONVERGED;
    } else if (!(s.gmax < 1e30)) {
        // a list is too short
        ctl[rep].status = STALLED;
    }
}

struct Sums {
    hi: i32,
    lo: i32,
    slope: f32,
    gmax: f32,
}

var<workgroup> w_hi: array<i32, WG>;
var<workgroup> w_lo: array<i32, WG>;

/// Sums of `count` entries of `red` (for the first invocation).
fn sums(lid: u32, count: u32) -> Sums {
    var hi = 0;
    var lo = 0;
    var r = vec2<f32>(0.0);
    for (var k = lid; k < count; k += WG) {
        let v = red[rep * P.nred + k];
        hi += i32(v.x);
        lo += i32(v.y);
        r = vec2<f32>(r.x + v.z, max(r.y, v.w));
    }
    w_hi[lid] = hi;
    w_lo[lid] = lo;
    w5[lid] = r;
    workgroupBarrier();
    if (lid == 0u) {
        for (var k = 1u; k < WG; k++) {
            hi += w_hi[k];
            lo += w_lo[k];
            r = vec2<f32>(r.x + w5[k].x, max(r.y, w5[k].y));
        }
    }
    return Sums(hi, lo, r.x, r.y);
}

/// Accepts or rejects the trial structure.
@compute @workgroup_size(WG)
fn control(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    rep = wid.z;
    let sum = sums(lid, (P.n + NEAR_ROWS - 1u) / NEAR_ROWS);
    if (lid != 0u || !running()) {
        return;
    }
    let hi = sum.hi;
    let lo = sum.lo;
    let r = vec4<f32>(0.0, 0.0, sum.slope, sum.gmax);
    ctl[rep].evals += 1u;
    ctl[rep].fresh = 0u;
    let fresh = ctl[rep].status == NEW;
    let de = (f32(hi - ctl[rep].e_hi) * 65536.0 + f32(lo - ctl[rep].e_lo)) / ESCALE;
    let descent = ctl[rep].step * ctl[rep].slope;
    // Below the noise of the energy its derivative decides (approximate
    // Wolfe condition).
    let ok = fresh || de <= -1e-4 * descent || (abs(de) < 0.01 && -r.z <= 0.9 * ctl[rep].slope);
    // a NaN is never accepted
    if (!(ok && r.w < 1e30)) {
        ctl[rep].accepted = 0u;
        ctl[rep].tries += 1u;
        if (ctl[rep].tries > 12u || fresh) {
            ctl[rep].stalls += 1u;
            ctl[rep].status = select(WAITING, STALLED, fresh || ctl[rep].stalls > 2u);
            return;
        }
        let q = 0.5 * descent / (de + descent);
        ctl[rep].step *= select(0.1, clamp(q, 0.1, 0.5), q > 0.0);
        return;
    }
    ctl[rep].accepted = 1u;
    if (!fresh) {
        ctl[rep].iter += 1u;
        // s . y without the noise of differences
        let sy = ctl[rep].step * (ctl[rep].slope - r.z);
        ctl[rep].fresh = u32(sy > 1e-4 * descent);
    }
    ctl[rep].status = RUNNING;
    ctl[rep].tries = 0u;
    ctl[rep].e_hi = hi;
    ctl[rep].e_lo = lo;
    ctl[rep].gmax = r.w;
    ctl[rep].cur = other();
    ctl[rep].stalls = 0u;
    if (r.w <= P.gtol) {
        // with these far forces: waits for the exact ones
        ctl[rep].status = WAITING;
    } else if (ctl[rep].iter >= P.max_iters) {
        ctl[rep].status = MAX_ITERS;
    }
}

// ---------------------------------------------------------------------------
// blocks at the current structure
// ---------------------------------------------------------------------------

/// Largest force constant of a term for its internal coordinate.
fn curvature(k: u32, p: u32) -> f32 {
    let a = par[p];
    let b = par[p + 1u];
    if (MMFF) {
        switch k {
            case 0u, 1u: { return MDYNE * b; }
            case 2u: { return 0.0; }
            case 3u: { return MDYNE * a; }
            default: { return 0.5 * abs(a) + 2.0 * abs(b) + 4.5 * abs(par[p + 2u]); }
        }
    }
    if (k == 0u) {
        return b;
    }
    if (GAFF) {
        let m = par[p + 2u];
        return select(abs(a) * m * m, 2.0 * a, k == 1u);
    }
    switch k {
        case 1u: { return a; }
        case 2u: { return a * par[p + 2u] * par[p + 2u]; }
        default: { return a * (abs(par[p + 2u]) + 4.0 * abs(par[p + 3u])); }
    }
}

/// Gradients of the internal coordinates, scaled by the root of the force
/// constant, behind the forces in `slots`.
@compute @workgroup_size(WG)
fn internals(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    rep = id.z;
    let t = term_of(id.x + id.y * nw.x * WG);
    if (t.na == 0u || !running()) {
        return;
    }
    let x = half(ctl[rep].cur);
    set_origin(t, x);
    let s = P.nslots + t.slot;
    var k: f32;
    if (EXTRA && t.kind >= 5u) {
        k = sqrt(max(curvature_extra(t.kind, x, t.atoms, t.par), 0.0));
    } else {
        k = sqrt(max(curvature(t.kind, t.par), 0.0));
    }
    if (EXTRA && t.kind == 8u) {
        // position constraint: the same in all directions
        put(s, vec3<f32>(k, 0.0, 0.0));
        put(s + 1u, vec3<f32>(0.0, k, 0.0));
        put(s + 2u, vec3<f32>(0.0, 0.0, k));
        return;
    }
    let a = coord(x, t.atoms);
    let b = coord(x, t.atoms + 1u);
    if (t.na == 2u) {
        let v = k * normalize(a - b);
        put(s, v);
        put(s + 1u, -v);
        return;
    }
    let c = coord(x, t.atoms + 2u);
    if (t.na == 3u) {
        let r = angle_geom(a, b, c);
        put_angle(r, -k / max(r.sin, 0.1), s);
        return;
    }
    let d = coord(x, t.atoms + 3u);
    if (!GAFF && t.kind == 3u) {
        let la = length(a - b);
        let lc = length(c - b);
        let ld = length(d - b);
        let i = (a - b) / la;
        let j = (c - b) / lc;
        let l = (d - b) / ld;
        let ct = dot(i, j);
        let st2 = max(1.0 - ct * ct, 0.01);
        let sc = dot(l, cross(j, i)) / sqrt(st2);
        put_oop(i, j, l, la, lc, ld, sc, sqrt(max(1.0 - sc * sc, 0.01)), k, s);
        return;
    }
    let f = a - b;
    let g = b - c;
    let h = d - c;
    let p = cross(f, g);
    let q = cross(h, g);
    let lg = length(g);
    let p2 = max(dot(p, p), 0.05);
    let q2 = max(dot(q, q), 0.05);
    let g0 = -k * lg / p2 * p;
    let g3 = k * lg / q2 * q;
    let m = k * (dot(f, g) / (p2 * lg) * p - dot(h, g) / (q2 * lg) * q);
    put(s, g0);
    put(s + 1u, m - g0);
    put(s + 2u, -m - g3);
    put(s + 3u, g3);
}

/// Hessian of a pair, only what keeps the blocks positive definite.
fn pair_hessian(d: vec3<f32>, k: u32) -> mat3x3<f32> {
    let r2 = dot(d, d);
    if (k == 0u || r2 > P.cutoff2) {
        return mat3x3<f32>();
    }
    let r = max(sqrt(r2), 0.1);
    let q = vecs[P.kinds + k];
    var f1: f32;
    var f2: f32;
    if (MMFF) {
        let x = r / q.x;
        let x2 = x * x;
        let x5 = x2 * x2 * x;
        let x6 = x5 * x;
        let u = 1.0 / (x + 0.07);
        let w = 1.0 / (x6 * x + 0.12);
        let dw = -7.0 * x6 * w * w;
        let v = 1.07 * u;
        let v2 = v * v;
        let a = q.y * v2 * v2 * v2 * v;
        let b = 1.12 * w - 2.0;
        let t = b * u + 1.12 * x6 * w * w;
        let dt = 1.12 * dw * u - b * u * u + 1.12 * (6.0 * x5 * w * w + 2.0 * x6 * w * dw);
        let c = 1.0 / (r + 0.05);
        let c2 = c * c;
        let flag = q.w != 0.0;
        f1 = -7.0 * a * t / q.x - q.z * c2 * select(1.0, 2.0 * c, flag);
        f2 = 7.0 * a * (7.0 * u * t - dt) / (q.x * q.x) + q.z * c2 * c * select(2.0, 6.0 * c, flag);
    } else {
        if (!GAFF && r > q.z) {
            return mat3x3<f32>();
        }
        let x = q.x / r;
        let x2 = x * x;
        let x6 = x2 * x2 * x2;
        let el = select(0.0, q.z / r, GAFF);
        f1 = (12.0 * q.y * x6 * (1.0 - x6) - el) / r;
        f2 = (12.0 * q.y * x6 * (13.0 * x6 - 7.0) + 2.0 * el) / (r * r);
    }
    f1 = max(f1, 0.0) / r;
    f2 = (max(f2, 0.0) - f1) / (r * r);
    return mat3x3<f32>(
        f2 * d.x * d + vec3<f32>(f1, 0.0, 0.0),
        f2 * d.y * d + vec3<f32>(0.0, f1, 0.0),
        f2 * d.z * d + vec3<f32>(0.0, 0.0, f1),
    );
}

var<workgroup> w_a: array<vec3<f32>, WG>;
var<workgroup> w_b: array<vec3<f32>, WG>;
var<workgroup> w_c: array<vec3<f32>, WG>;

/// 3x3 entry of a block: `idx[entries + 6 e..]` = atoms, position in `blk`,
/// row length, first and last pair of slots.
@compute @workgroup_size(WG)
fn assemble(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
            @builtin(local_invocation_index) lid: u32) {
    rep = wid.z;
    let e = P.entries + 6u * ((wid.x + wid.y * nw.x) * WG + lid);
    if (e >= P.ids || !running()) {
        return;
    }
    let i = idx[e];
    let j = idx[e + 1u];
    let to = rep * P.nblk + idx[e + 2u];
    let len = idx[e + 3u];
    let x = half(ctl[rep].cur);
    var m = mat3x3<f32>();
    if (i != j && !(EXTRA && (is_fixed(i) || is_fixed(j)))) {
        m = pair_hessian(vec3<f32>(pos[x + i].xyz - pos[x + j].xyz) * ctl[rep].unit, pair_id(i, j));
        m = -1.0 * m;
    }
    for (var s = idx[e + 4u]; s < idx[e + 5u]; s += 2u) {
        let a = slots[(2u * rep + 1u) * P.nslots + idx[s]].xyz;
        let b = slots[(2u * rep + 1u) * P.nslots + idx[s + 1u]].xyz;
        m += mat3x3<f32>(b.x * a, b.y * a, b.z * a);
    }
    for (var r = 0u; r < 3u; r++) {
        for (var c = 0u; c < 3u; c++) {
            blk[to + r * len + c] = m[c][r];
        }
    }
}

/// Pairs of an atom on the diagonal.
@compute @workgroup_size(WG)
fn diagonal(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    rep = wid.z;
    let i = wid.x * ROWS + lid / SPLIT;
    let part = lid % SPLIT;
    let live = i < P.n && running();
    let x = half(ctl[rep].cur);
    var m = mat3x3<f32>();
    // (a fixed atom only has the damping, so that it gets no direction)
    if (live && !(EXTRA && is_fixed(i))) {
        let at = pos[x + i].xyz;
        for (var j = part; j < P.n; j += SPLIT) {
            let d = vec3<f32>(at - pos[x + j].xyz) * ctl[rep].unit;
            if (dot(d, d) <= P.cutoff2) {
                m += pair_hessian(d, pair_id(i, j));
            }
        }
    }
    w_a[lid] = m[0];
    w_b[lid] = m[1];
    w_c[lid] = m[2];
    workgroupBarrier();
    if (part != 0u || !live) {
        return;
    }
    for (var k = 1u; k < SPLIT; k++) {
        m += mat3x3<f32>(w_a[lid + k], w_b[lid + k], w_c[lid + k]);
    }
    let b = P.blocks + 3u * idx[P.place + 2u * i];
    let k = 3u * idx[P.place + 2u * i + 1u];
    let len = 3u * idx[b + 1u];
    let to = rep * P.nblk + idx[b + 2u] + k * len + k;
    for (var r = 0u; r < 3u; r++) {
        for (var c = 0u; c < 3u; c++) {
            blk[to + r * len + c] += m[c][r] + select(0.0, P.damping, r == c);
        }
    }
}

const LEN: u32 = 192u;
var<workgroup> w_len: u32;
var<workgroup> w_row: array<vec3<f32>, LEN>;
var<workgroup> w_col: array<vec3<f32>, LEN>;

fn inverse3(m: mat3x3<f32>) -> mat3x3<f32> {
    let a = cross(m[1], m[2]);
    let b = cross(m[2], m[0]);
    let c = cross(m[0], m[1]);
    return transpose(mat3x3<f32>(a, b, c)) * (1.0 / dot(m[0], a));
}

/// Gauss-Jordan inverse of one block in place, three rows at a time.
@compute @workgroup_size(256)
fn invert(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    rep = wid.z;
    let b = P.blocks + 3u * wid.x;
    if (lid == 0u) {
        w_len = select(0u, 3u * idx[b + 1u], wid.x < P.nblocks && running());
    }
    let len = workgroupUniformLoad(&w_len);
    let at = rep * P.nblk + idx[b + 2u];
    for (var k = 0u; k < len; k += 3u) {
        if (lid < len) {
            let r = at + k * len + lid;
            let c = at + lid * len + k;
            w_row[lid] = vec3<f32>(blk[r], blk[r + len], blk[r + 2u * len]);
            w_col[lid] = vec3<f32>(blk[c], blk[c + 1u], blk[c + 2u]);
        }
        workgroupBarrier();
        // (symmetric, so rows and columns are the same)
        let p = inverse3(mat3x3<f32>(w_row[k], w_row[k + 1u], w_row[k + 2u]));
        for (var q = lid; q < len * len; q += 256u) {
            let i = q / len;
            let j = q - i * len;
            let ik = i - k < 3u;
            let jk = j - k < 3u;
            var v: f32;
            if (ik && jk) {
                v = p[i - k][j - k];
            } else if (ik) {
                v = dot(p[i - k], w_row[j]);
            } else if (jk) {
                v = -dot(p[j - k], w_col[i]);
            } else {
                v = blk[at + q] - dot(p * w_col[i], w_row[j]);
            }
            blk[at + q] = v;
        }
        storageBarrier();
        workgroupBarrier();
    }
}

// ---------------------------------------------------------------------------
// direction
// ---------------------------------------------------------------------------

// partial products with g, the new y and (ALL) all y
var<workgroup> w_hg: array<vec3<f32>, WG>;
var<workgroup> w_hy: array<vec3<f32>, WG>;
var<workgroup> w_all: array<array<vec3<f32>, M>, WG>;
/// Invocations per atom.
const TEAM: u32 = 8u;

/// New s, y; products of the blocks with g and the new y (all y with ALL).
@compute @workgroup_size(WG)
fn apply(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    rep = wid.z;
    let i = wid.x * (WG / TEAM) + lid / TEAM;
    let part = lid % TEAM;
    let live = i < P.n && running() && (ALL || ctl[rep].accepted == 1u);
    let g = row(ctl[rep].cur);
    let o = row(other());
    let fresh = ctl[rep].fresh == 1u;
    let head = ctl[rep].head;
    let count = ctl[rep].count;
    var hg = vec3<f32>(0.0);
    var hy = vec3<f32>(0.0);
    if (ALL) {
        for (var q = 0u; q < M; q++) {
            w_all[lid][q] = vec3<f32>(0.0);
        }
    }
    if (live) {
        let b = P.blocks + 3u * idx[P.place + 2u * i];
        let list = idx[b];
        let na = idx[b + 1u];
        let w = 3u * na;
        let first = rep * P.nblk + idx[b + 2u] + 9u * na * idx[P.place + 2u * i + 1u];
        for (var k = part; k < na; k += TEAM) {
            let j = idx[list + k];
            let a = first + 3u * k;
            let m = mat3x3<f32>(
                blk[a], blk[a + w], blk[a + 2u * w],
                blk[a + 1u], blk[a + w + 1u], blk[a + 2u * w + 1u],
                blk[a + 2u], blk[a + w + 2u], blk[a + 2u * w + 2u],
            );
            let v = vecs[g + j].xyz;
            hg += m * v;
            if (fresh) {
                hy += m * (v - vecs[o + j].xyz);
            }
            if (ALL) {
                for (var q = 0u; q < count; q++) {
                    w_all[lid][q] += m * vecs[row(VY + q) + j].xyz;
                }
            }
        }
    }
    w_hg[lid] = hg;
    w_hy[lid] = hy;
    workgroupBarrier();
    if (part != 0u || !live) {
        return;
    }
    for (var k = 1u; k < TEAM; k++) {
        hg += w_hg[lid + k];
        hy += w_hy[lid + k];
    }
    vecs[row(VH) + i] = vec4<f32>(hg, 0.0);
    if (ALL) {
        for (var q = 0u; q < count; q++) {
            var v = w_all[lid][q];
            for (var k = 1u; k < TEAM; k++) {
                v += w_all[lid + k][q];
            }
            vecs[row(VZ + q) + i] = vec4<f32>(v, 0.0);
        }
    }
    if (fresh) {
        // (after the loop: this overwrites the oldest update)
        let s = vec3<f32>(pos[half(ctl[rep].cur) + i].xyz - pos[half(other()) + i].xyz);
        vecs[row(VS + head) + i] = vec4<f32>(s * ctl[rep].unit, 0.0);
        vecs[row(VY + head) + i] = vec4<f32>(vecs[g + i].xyz - vecs[o + i].xyz, 0.0);
        vecs[row(VZ + head) + i] = vec4<f32>(hy, 0.0);
    }
}

// dot products: s_i.g, y_i.Hg, s_i.y, s.y_i, y_i.Hy (new s, y), g.Hg, then
// with ALL all y_i.Hy_j; one invocation each per slice of the atoms
const NDOT: u32 = 5u * M + 1u;
const NALL: u32 = NDOT + select(0u, M * M, ALL);

@compute @workgroup_size(WG)
fn dots(@builtin(global_invocation_id) id: vec3<u32>) {
    rep = id.z;
    let q = id.x;
    let s = id.y;
    if (q >= NALL || !running() || (!ALL && ctl[rep].accepted == 0u)) {
        return;
    }
    let g = ctl[rep].cur;
    let h = ctl[rep].head;
    var u: u32;
    var v: u32;
    if (q < 5u * M) {
        let i = q % M;
        switch q / M {
            case 0u: { u = VS + i; v = g; }
            case 1u: { u = VY + i; v = VH; }
            case 2u: { u = VS + i; v = VY + h; }
            case 3u: { u = VS + h; v = VY + i; }
            default: { u = VY + i; v = VZ + h; }
        }
    } else if (q == 5u * M) {
        u = g;
        v = VH;
    } else {
        u = VY + (q - NDOT) / M;
        v = VZ + (q - NDOT) % M;
    }
    u = row(u);
    v = row(v);
    var t = 0.0;
    let end = min(P.n, (s + 1u) * SLICE);
    for (var a = s * SLICE; a < end; a++) {
        t += dot(vecs[u + a].xyz, vecs[v + a].xyz);
    }
    red[rep * P.nred + s * NALL + q].x = t;
}

var<workgroup> w_dot: array<f32, NALL>;
var<workgroup> w_sy: array<f32, MM>;
var<workgroup> w_yy: array<f32, MM>;

/// Two-loop recursion on the dot products.
@compute @workgroup_size(WG)
fn solve(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    rep = wid.z;
    let live = running() && (ALL || ctl[rep].accepted == 1u);
    if (live) {
        for (var q = lid; q < NALL; q += WG) {
            var t = 0.0;
            for (var s = 0u; s < (P.n + SLICE - 1u) / SLICE; s++) {
                t += red[rep * P.nred + s * NALL + q].x;
            }
            w_dot[q] = t;
        }
    }
    let fresh = ctl[rep].fresh == 1u;
    let slot = ctl[rep].head;
    let head = select(slot, (slot + 1u) % M, fresh);
    // the products of the updates, with those of a new one
    if (live && lid < MM) {
        w_sy[lid] = ctl[rep].sy[lid];
        w_yy[lid] = ctl[rep].yy[lid];
    }
    workgroupBarrier();
    if (live && lid < MM) {
        let i = lid / M;
        let j = lid % M;
        if (fresh && i == slot) {
            w_sy[lid] = w_dot[3u * M + j];
            w_yy[lid] = w_dot[4u * M + j];
        } else if (fresh && j == slot) {
            w_sy[lid] = w_dot[2u * M + i];
            w_yy[lid] = w_dot[4u * M + i];
        }
        if (ALL) {
            w_yy[lid] = w_dot[NDOT + lid];
        }
        if (fresh) {
            ctl[rep].sy[lid] = w_sy[lid];
        }
        if (fresh || ALL) {
            ctl[rep].yy[lid] = w_yy[lid];
        }
    }
    workgroupBarrier();
    if (lid != 0u || !live) {
        return;
    }
    // (only few accesses to storage from here on: they are slow one by one)
    var count = ctl[rep].count;
    if (fresh) {
        count = min(count + 1u, M);
        ctl[rep].head = head;
        ctl[rep].fresh = 0u;
    }
    if (ctl[rep].accepted == 0u) {
        ctl[rep].count = count;
        return;
    }
    var a: array<f32, M>;
    var c: array<f32, M>;
    // newest first
    for (var t = 1u; t <= count; t++) {
        let i = (head + M - t) % M;
        var v = w_dot[i];
        for (var j = 0u; j < M; j++) {
            v -= a[j] * w_sy[i * M + j];
        }
        a[i] = v / w_sy[i * M + i];
    }
    for (var t = count; t >= 1u; t--) {
        let i = (head + M - t) % M;
        var v = w_dot[M + i];
        for (var j = 0u; j < M; j++) {
            v += c[j] * w_sy[j * M + i] - a[j] * w_yy[i * M + j];
        }
        c[i] = a[i] - v / w_sy[i * M + i];
    }
    var slope = w_dot[5u * M];
    for (var j = 0u; j < M; j++) {
        slope += c[j] * w_dot[j] - a[j] * w_dot[M + j];
    }
    if (!(slope > 0.0)) {
        // forget everything
        count = 0u;
        a = array<f32, M>();
        c = array<f32, M>();
        slope = w_dot[5u * M];
    }
    ctl[rep].count = count;
    ctl[rep].a = a;
    ctl[rep].c = c;
    ctl[rep].slope = slope;
}

var<workgroup> w_max: array<f32, WG>;

@compute @workgroup_size(WG)
fn direction(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
             @builtin(local_invocation_index) lid: u32) {
    rep = wid.z;
    let i = id.x;
    let live = running() && ctl[rep].accepted == 1u;
    var top = 0.0;
    if (i < P.n && live) {
        var p = vecs[row(VH) + i].xyz;
        for (var k = 0u; k < ctl[rep].count; k++) {
            p += ctl[rep].c[k] * vecs[row(VS + k) + i].xyz - ctl[rep].a[k] * vecs[row(VZ + k) + i].xyz;
        }
        vecs[row(VP) + i] = vec4<f32>(p, 0.0);
        top = dot(p, p);
    }
    w_max[lid] = top;
    workgroupBarrier();
    if (lid == 0u && live) {
        for (var k = 1u; k < WG; k++) {
            top = max(top, w_max[k]);
        }
        red[rep * P.nred + wid.x].x = top;
    }
}

/// New trial structure; after a new direction with a new step length, which
/// every invocation computes.
@compute @workgroup_size(WG)
fn trial(@builtin(global_invocation_id) id: vec3<u32>) {
    rep = id.z;
    let i = id.x;
    if (i >= P.n || !running()) {
        return;
    }
    var step: f32;
    if (ctl[rep].accepted == 1u) {
        var top = 0.0;
        for (var k = 0u; k < (P.n + WG - 1u) / WG; k++) {
            top = max(top, red[rep * P.nred + k].x);
        }
        step = min(1.0, ctl[rep].max_step / sqrt(max(top, 1e-30)));
        if (i == 0u) {
            ctl[rep].step = step;
        }
    } else {
        step = ctl[rep].step;
    }
    let d = step * vecs[row(VP) + i].xyz / ctl[rep].unit;
    pos[half(other()) + i] = vec4<i32>(pos[half(ctl[rep].cur) + i].xyz - vec3<i32>(round(d)), 0);
}
