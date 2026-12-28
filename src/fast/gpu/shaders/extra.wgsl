// Constraints and custom torsions, behind `terms.wgsl`. Kinds: 5:
// distance, 6: angle, 7: dihedral, 8: position, from 9: custom torsions. The
// Rust side appends `custom_value` for their expressions. Angles in degrees,
// as in `ff/constraints.rs`.

/// Deviation from the range `lo`..`hi`.
fn outside(v: f32, lo: f32, hi: f32) -> f32 {
    return select(select(0.0, v - hi, v > hi), v - lo, v < lo);
}

/// Into -180..180 (from at most two turns away).
fn wrap(a: f32) -> f32 {
    return a - 360.0 * round(a / 360.0);
}

/// `outside` for a dihedral angle; `lo > hi`: the range contains 180.
fn outside_dihedral(v: f32, lo: f32, hi: f32) -> f32 {
    let above = v > lo;
    let below = v < hi;
    let inside = select(above && below, above || below, lo > hi);
    let a = wrap(v - lo);
    let b = wrap(v - hi);
    return select(select(b, a, abs(a) < abs(b)), 0.0, inside);
}

/// Dihedral angle in -pi..pi.
fn dihedral_angle(h: Dihedral) -> f32 {
    let s = -dot(normalize(cross(h.t0, h.r1)), h.t1);
    return select(1.0, -1.0, s < 0.0) * angle_of(abs(s), h.cos);
}

/// Forces of a torsion term from dE/dphi; `least`: lower bound of the squared
/// lengths of the normals.
fn put_dphi(f: vec3<f32>, g: vec3<f32>, h: vec3<f32>, de: f32, least: f32, s: u32) {
    let p = cross(f, g);
    let q = cross(h, g);
    let lg = length(g);
    let p2 = max(dot(p, p), least);
    let q2 = max(dot(q, q), least);
    let g0 = -de * lg / p2 * p;
    let g3 = de * lg / q2 * q;
    let m = de * (dot(f, g) / (p2 * lg) * p - dot(h, g) / (q2 * lg) * q);
    put(s, g0);
    put(s + 1u, m - g0);
    put(s + 2u, -m - g3);
    put(s + 3u, g3);
}

fn term_extra(k: u32, x: u32, t: u32, p: u32, s: u32) -> f32 {
    switch k {
        case 5u: { // distance: min, max, k
            let d = coord(x, t) - coord(x, t + 1u);
            let r = max(length(d), 1e-8);
            let q = outside(r, par[p], par[p + 1u]);
            let g = par[p + 2u] * q / r * d;
            put(s, g);
            put(s + 1u, -g);
            return 0.5 * par[p + 2u] * q * q;
        }
        case 6u: { // angle: min, max, k
            let r = angle_geom(coord(x, t), coord(x, t + 1u), coord(x, t + 2u));
            let q = outside(RAD2DEG * angle_of(r.sin, r.cos), par[p], par[p + 1u]);
            put_angle(r, -2.0 * RAD2DEG * par[p + 2u] * q / max(r.sin, 1e-4), s);
            return par[p + 2u] * q * q;
        }
        case 7u: { // dihedral: min, max, k
            let h = dihedral(x, t);
            let q = outside_dihedral(RAD2DEG * dihedral_angle(h), par[p], par[p + 1u]);
            put_dphi(h.r0, -h.r1, h.r3, 2.0 * RAD2DEG * par[p + 2u] * q, 1e-10, s);
            return par[p + 2u] * q * q;
        }
        case 8u: { // position: x, y, z, largest displacement, k
            let d = coord(x, t) - params_at(p);
            let r = length(d);
            let q = max(r - par[p + 3u], 0.0);
            put(s, par[p + 4u] * q / max(r, 1e-8) * d);
            put(s + 1u, vec3<f32>(0.0));
            put(s + 2u, vec3<f32>(0.0));
            return 0.5 * par[p + 4u] * q * q;
        }
        default: { // custom torsion: curvature, inputs of the expression
            let h = dihedral(x, t);
            let v = custom_value(k - 9u, dihedral_angle(h), p + 1u);
            put_dphi(h.r0, -h.r1, h.r3, v.y, 1e-10, s);
            return v.x;
        }
    }
}

/// Force constant for the internal coordinate, 0 within the range of a
/// constraint.
fn curvature_extra(k: u32, x: u32, t: u32, p: u32) -> f32 {
    var q: f32;
    switch k {
        case 5u: {
            q = outside(distance(coord(x, t), coord(x, t + 1u)), par[p], par[p + 1u]);
            return select(0.0, par[p + 2u], q != 0.0);
        }
        case 6u: {
            let r = angle_geom(coord(x, t), coord(x, t + 1u), coord(x, t + 2u));
            q = outside(RAD2DEG * angle_of(r.sin, r.cos), par[p], par[p + 1u]);
        }
        case 7u: {
            q = outside_dihedral(RAD2DEG * dihedral_angle(dihedral(x, t)), par[p], par[p + 1u]);
        }
        case 8u: {
            return select(0.0, par[p + 4u], distance(coord(x, t), params_at(p)) > par[p + 3u]);
        }
        default: {
            return par[p];
        }
    }
    return select(0.0, 2.0 * RAD2DEG * RAD2DEG * par[p + 2u], q != 0.0);
}
