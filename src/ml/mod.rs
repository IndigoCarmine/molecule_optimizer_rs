//! Machine-learned interatomic potentials.
//!
//! * [`neighbor`]: radius graph shared by message-passing models (pure Rust).
//! * `mace` (cargo feature `mace`): the MACE potential evaluated with
//!   libtorch through the `tch` crate. See `docs/mace-notes.md`.

pub mod neighbor;

#[cfg(feature = "mace")]
pub mod mace;
