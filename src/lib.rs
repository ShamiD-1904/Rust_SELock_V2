#![cfg_attr(not(any(test, feature = "wasm")), no_std)]

// Hosted builds (the `cdylib` artifact, benchmarks, integration tests) link `std` only for its
// panic handler. The lock code itself uses `core` alone. Bare-metal targets such as

#[cfg(all(not(test), not(feature = "wasm"), not(target_os = "none")))]
extern crate std;

pub mod baseline;
pub mod model;
pub mod se_lock;
pub mod sync;

#[cfg(test)]
mod tests {
    #[test]
    fn crate_scaffolding_compiles() {
        assert_eq!(2 + 2, 4);
    }
}

#[cfg(feature = "wasm")]
pub mod wasm;
