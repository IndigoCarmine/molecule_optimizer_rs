// Entry point of `basin_hopping_gpu`: every workgroup runs one Markov chain,
// minimizations (`minimize.wgsl`), moves and tests included. The moves and
// tests follow `calc/basin_hopping.rs` line by line.

struct Params {
    nactive: u32,
    evals: u32,
    max_iters: u32,
    gtol: f32,
    max_step: f32,
    // minima kept per chain
    keep: u32,
    // tables of the moves in `idx`
    tab: u32,
    seed: u32,
    max_torsions: u32,
    // tests: not 0: only make the move of this hop; 2^32-1: only the
    // Metropolis test, for an energy 0.01 * chain above the current one
    probe: u32,
    kt: f32,
    split0: f32,
    split1: f32,
    ring: f32,
    shift: f32,
    rotation: f32,
    radius: f32,
    // number of the first chain of the batch
    first: u32,
    // fixed atoms or position constraints: the structures must not be shifted
    anchored: u32,
    pad: u32,
}

struct Ctl {
    status: u32,
    iter: u32,
    updates: u32,
    tries: u32,
    e: f32,
    dg: f32,
    step: f32,
    gmax: f32,
    ss: f32,
    rho: f32,
    scale: f32,
    // energy of the current minimum of the chain
    ecur: f32,
    // current hop (0: minimization of the start)
    hop: u32,
    accepted: u32,
    // rejected: changed configuration, failed minimization
    structure: u32,
    failed: u32,
}

// `xyz` of a chain: current minimum, then the `keep` lowest ones with their
// energy in w of the first atom
var<private> x0: u32;
var<private> chain: u32;

const TAU: f32 = 6.283185307179586;

fn mix4(a: vec4<u32>) -> vec4<u32> {
    var v = a;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    return v;
}

/// Four uniform random numbers in [0, 1), number `k` of a hop.
fn uniform4(hop: u32, k: u32) -> vec4<f32> {
    var v = vec4<u32>(P.seed, chain, hop, k) * 1664525u + 1013904223u;
    v = mix4(v);
    v ^= v >> vec4<u32>(16u);
    v = mix4(v);
    return vec4<f32>(v >> vec4<u32>(8u)) / 16777216.0;
}

fn pick(u: f32, m: u32) -> u32 {
    return min(u32(u * f32(m)), m - 1u);
}

fn rotate(p: vec3<f32>, o: vec3<f32>, k: vec3<f32>, angle: f32) -> vec3<f32> {
    let v = p - o;
    let c = cos(angle);
    return o + v * c + cross(k, v) * sin(angle) + k * dot(k, v) * (1.0 - c);
}

/// Centroid of `cnt` atoms listed from `idx[at]`, from vector VX.
fn average(at: u32, cnt: u32) -> vec3<f32> {
    var s = vec4<f32>(0.0);
    for (var i = lid; i < cnt; i += WG) {
        s += vecs[vi(VX, idx[at + i])];
    }
    return reduce(s, vec2<f32>(0.0), 0.0).sum.xyz / f32(cnt);
}

/// A move of the current minimum into VX.
fn propose(hop: u32) {
    let ntor = idx[P.tab];
    let tor = idx[P.tab + 1u];
    let nring = idx[P.tab + 2u];
    let ring = idx[P.tab + 3u];
    // (the fragments that can move are the first ones)
    let nmol = idx[P.tab + 10u];
    let mol = idx[P.tab + 5u];
    for (var draw = 0u; draw < MAX_DRAWS; draw++) {
        for (var a = lid; a < n; a += WG) {
            vecs[vi(VX, a)] = vec4<f32>(xyz[x0 + a].xyz, 0.0);
        }
        storageBarrier();
        let k = draw * DRAW_STRIDE;
        let r = uniform4(hop, k);
        if (r.x < P.split0) {
            let m = pick(r.y, P.max_torsions);
            for (var t = 0u; t <= m; t++) {
                let q = uniform4(hop, k + 1u + t);
                let h = tor + 4u * pick(q.x, ntor);
                let o = vecs[vi(VX, idx[h])].xyz;
                let ax = normalize(vecs[vi(VX, idx[h + 1u])].xyz - o);
                let angle = (2.0 * q.y - 1.0) * PI;
                workgroupBarrier();
                for (var i = lid; i < idx[h + 3u]; i += WG) {
                    let v = vi(VX, idx[idx[h + 2u] + i]);
                    vecs[v] = vec4<f32>(rotate(vecs[v].xyz, o, ax, angle), 0.0);
                }
                storageBarrier();
            }
        } else if (r.x < P.split1) {
            let h = ring + 2u * pick(r.y, nring);
            for (var i = lid; i < idx[h + 1u]; i += WG) {
                let v = vi(VX, idx[idx[h] + 2u * i]);
                let u = uniform4(hop, k + 1u + idx[idx[h] + 2u * i + 1u]).xyz;
                vecs[v] += vec4<f32>(P.ring * (2.0 * u - 1.0), 0.0);
            }
        } else {
            let h = mol + 2u * pick(r.y, nmol);
            let q = uniform4(hop, k + 1u);
            let s = uniform4(hop, k + 2u).xyz;
            let z = 2.0 * q.x - 1.0;
            let w = sqrt(max(1.0 - z * z, 0.0));
            // sin and cos want arguments in [-pi, pi]
            let phi = TAU * select(q.y, q.y - 1.0, q.y > 0.5);
            let ax = vec3<f32>(w * cos(phi), w * sin(phi), z);
            let c = average(idx[h], idx[h + 1u]);
            for (var i = lid; i < idx[h + 1u]; i += WG) {
                let v = vi(VX, idx[idx[h] + i]);
                let p = rotate(vecs[v].xyz, c, ax, q.z * P.rotation);
                vecs[v] = vec4<f32>(p + P.shift * (2.0 * s - 1.0), 0.0);
            }
        }
        storageBarrier();
        var clash = 0.0;
        for (var a = lid; a < n; a += WG) {
            let xa = vecs[vi(VX, a)].xyz;
            for (var b = 0u; b < a; b++) {
                let d = xa - vecs[vi(VX, b)].xyz;
                if (dot(d, d) < MIN_DISTANCE * MIN_DISTANCE) {
                    clash = 1.0;
                }
            }
        }
        if (reduce(vec4<f32>(0.0), vec2<f32>(0.0), clash).top == 0.0) {
            break;
        }
    }
}

/// Atom `a` of the current (false) or the new (true) structure.
fn atom(new_: bool, a: u32) -> vec3<f32> {
    if (new_) {
        return vecs[vi(VX, a)].xyz;
    }
    return xyz[x0 + a].xyz;
}

fn centre_side(new_: bool, q: u32) -> bool {
    let o = atom(new_, idx[q]);
    let v = cross(atom(new_, idx[q + 2u]) - o, atom(new_, idx[q + 3u]) - o);
    return dot(atom(new_, idx[q + 1u]) - o, v) > 0.0;
}

fn bond_side(new_: bool, q: u32) -> bool {
    let b = atom(new_, idx[q + 1u]);
    let c = atom(new_, idx[q + 2u]);
    let ax = normalize(c - b);
    let u = atom(new_, idx[q]) - b;
    let w = atom(new_, idx[q + 3u]) - c;
    return dot(u, w) - dot(u, ax) * dot(w, ax) > 0.0;
}

/// Same configuration as the current minimum, and still together?
fn intact(c: vec3<f32>) -> bool {
    var bad = 0.0;
    let ctr = idx[P.tab + 7u];
    for (var i = lid; i < idx[P.tab + 6u]; i += WG) {
        if (centre_side(false, ctr + 4u * i) != centre_side(true, ctr + 4u * i)) {
            bad = 1.0;
        }
    }
    let dbl = idx[P.tab + 9u];
    for (var i = lid; i < idx[P.tab + 8u]; i += WG) {
        if (bond_side(false, dbl + 4u * i) != bond_side(true, dbl + 4u * i)) {
            bad = 1.0;
        }
    }
    let nmol = idx[P.tab + 4u];
    let mol = idx[P.tab + 5u];
    if (nmol > 1u) {
        for (var f = lid; f < nmol; f += WG) {
            let at = idx[mol + 2u * f];
            let cnt = idx[mol + 2u * f + 1u];
            var s = vec3<f32>(0.0);
            for (var i = 0u; i < cnt; i++) {
                s += vecs[vi(VX, idx[at + i])].xyz;
            }
            if (distance(s / f32(cnt), c) > P.radius) {
                bad = 1.0;
            }
        }
    }
    return reduce(vec4<f32>(0.0), vec2<f32>(0.0), bad).top == 0.0;
}

/// Tests, Metropolis step and list of minima after a minimization.
fn settle(c: ptr<function, Ctl>) {
    let later = u32((*c).hop > 0u);
    if ((*c).status != CONVERGED) {
        (*c).failed += later;
        return;
    }
    var s = vec4<f32>(0.0);
    for (var a = lid; a < n; a += WG) {
        s += vecs[vi(VX, a)];
    }
    let ctr = reduce(s, vec2<f32>(0.0), 0.0).sum.xyz / f32(n);
    if (!intact(ctr)) {
        (*c).structure += later;
        return;
    }
    // the slot of the same or of the highest minimum
    let e = (*c).e;
    var at = 0u;
    var top = -1e38;
    for (var k = 0u; k < P.keep; k++) {
        let p = xyz[x0 + (k + 1u) * n].w;
        if (abs(p - e) < SAME_ENERGY) {
            at = k;
            top = p;
            break;
        }
        if (p > top) {
            at = k;
            top = p;
        }
    }
    let u = uniform4((*c).hop, 0xffffffffu).x;
    let de = e - (*c).ecur;
    let ok = de <= 0.0 || u < exp(-de / P.kt);
    workgroupBarrier();
    storageBarrier();
    for (var a = lid; a < n; a += WG) {
        // around the origin, where f32 is finest
        let v = vecs[vi(VX, a)].xyz - select(ctr, vec3<f32>(0.0), P.anchored != 0u);
        if (e < top) {
            xyz[x0 + (at + 1u) * n + a] = vec4<f32>(v, e);
        }
        if (ok) {
            xyz[x0 + a] = vec4<f32>(v, e);
        }
    }
    storageBarrier();
    if (ok) {
        (*c).ecur = e;
        (*c).accepted += later;
    }
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let slot = wid.x + wid.y * nwg.x;
    if (slot >= P.nactive) {
        return;
    }
    let sy = systems[slot];
    lid = li;
    hdr = sy.hdr;
    v0 = sy.v0;
    f0 = sy.f0;
    h0 = sy.h0;
    x0 = sy.x0;
    chain = P.first + sy.id;
    n = idx[hdr];
    if (lid == 0u) {
        w_ctl = ctl[sy.id];
    }
    var c = workgroupUniformLoad(&w_ctl);
    if (P.probe == 0xffffffffu) {
        for (var a = lid; a < n; a += WG) {
            vecs[vi(VX, a)] = vec4<f32>(xyz[x0 + a].xyz, 0.0);
        }
        storageBarrier();
        c.status = CONVERGED;
        c.hop = 1u;
        c.ecur = 0.0;
        c.e = 0.01 * f32(chain);
        settle(&c);
        if (lid == 0u) {
            ctl[sy.id] = c;
        }
        return;
    }
    if (P.probe != 0u) {
        propose(P.probe);
        storageBarrier();
        for (var a = lid; a < n; a += WG) {
            xyz[x0 + a] = vecs[vi(VX, a)];
        }
        return;
    }
    if (c.status == NEW) {
        for (var a = lid; a < n; a += WG) {
            vecs[vi(VX, a)] = vec4<f32>(xyz[x0 + a].xyz, 0.0);
        }
        storageBarrier();
        begin(&c);
    }
    for (var it = 0u; it < P.evals; it++) {
        if (c.status == RUNNING) {
            step(&c);
            continue;
        }
        storageBarrier();
        settle(&c);
        c.hop += 1u;
        propose(c.hop);
        c.iter = 0u;
        begin(&c);
    }
    storageBarrier();
    if (lid == 0u) {
        ctl[sy.id] = c;
    }
}
