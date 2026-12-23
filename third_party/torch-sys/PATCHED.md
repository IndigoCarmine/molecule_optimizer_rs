# torch-sys 0.27.0 (patched)

Unmodified copy of the `torch-sys` 0.27.0 crate from crates.io
(<https://github.com/LaurentMazare/tch-rs>, MIT OR Apache-2.0; see
`LICENSE-MIT` and `LICENSE-APACHE`), except for one change:

* `libtch/torch_api.h`, `libtch/torch_api.cpp`: the C typedef `module` (a
  `torch::jit::script::Module *`) is renamed to `tch_module`.

Why: torch-sys 0.27 compiles libtch with `/std:c++20` on MSVC, and PyTorch
2.15 headers require C++20. In C++20 a line starting with `module <name>` is
a module declaration, so MSVC rejects every declaration of the form
`module atm_load(char *);` (errors C2059 / C7586). The Rust bindings only see
an opaque pointer, so the rename does not change the ABI or the Rust API.

The root `Cargo.toml` uses this copy through `[patch.crates-io]`. Remove it
once an upstream torch-sys release renames the typedef.
