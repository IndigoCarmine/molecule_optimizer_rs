//! Bookkeeping shared by the conformer and assembly searches: the running
//! list of unique structures and the final deduplication.

/// A search result with an energy and a stable id (conformer id / trial).
pub(crate) trait Ranked {
    fn energy(&self) -> f64;
    fn rank_id(&self) -> usize;
}

/// Sorts by energy, ties by id (deterministic).
pub(crate) fn sort_by_energy<T: Ranked>(items: &mut [T]) {
    items.sort_by(|a, b| {
        a.energy()
            .total_cmp(&b.energy())
            .then(a.rank_id().cmp(&b.rank_id()))
    });
}

/// Adds `item` to the energy-sorted list of unique structures `found`. If
/// it duplicates a structure already there, it replaces that one only if
/// it ranks lower (energy, then id), so the list does not depend on the
/// order in which structures arrive.
pub(crate) fn insert_found<T: Ranked>(
    found: &mut Vec<T>,
    item: T,
    is_duplicate: impl Fn(&T, &T) -> bool,
) {
    if let Some(p) = found.iter().position(|o| is_duplicate(o, &item)) {
        if (item.energy(), item.rank_id()) < (found[p].energy(), found[p].rank_id()) {
            found[p] = item;
        } else {
            return;
        }
    } else {
        found.push(item);
    }
    sort_by_energy(found);
}

/// Keeps the unique structures within `energy_window` of the lowest one, in
/// order of energy (ties by id), at most `max` of them.
pub(crate) fn deduplicate<T: Ranked>(
    mut all: Vec<T>,
    energy_window: f64,
    max: Option<usize>,
    is_duplicate: impl Fn(&T, &T) -> bool,
) -> Vec<T> {
    sort_by_energy(&mut all);
    let emin = all.first().map(|c| c.energy()).unwrap_or(0.0);
    let mut out: Vec<T> = Vec::new();
    for s in all {
        if s.energy() - emin > energy_window {
            break;
        }
        if !out.iter().any(|o| is_duplicate(o, &s)) {
            out.push(s);
        }
        if let Some(m) = max {
            if out.len() >= m {
                break;
            }
        }
    }
    out
}
