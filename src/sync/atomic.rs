//! Conditional atomic and memory-ordering primitives.
//!
//! Re-exports `core::sync::atomic` for `#![no_std]` kernel execution and swaps in
//! `loom::sync::atomic` when `cfg(loom)` is enabled for exhaustive weak-memory checking.

#[cfg(loom)]
pub use loom::{
    cell::UnsafeCell,
    sync::atomic::{fence, AtomicBool, AtomicPtr, AtomicU32, AtomicUsize, Ordering},
};

#[cfg(not(loom))]
pub use core::{
    cell::UnsafeCell,
    sync::atomic::{fence, AtomicBool, AtomicPtr, AtomicU32, AtomicUsize, Ordering},
};

/// Full symmetric memory barrier: the "+ fence" drawn in the V2 diagram.
///
/// On 64-bit Arm architecture (AArch64 / ARMv8.0), `Ordering::SeqCst` emits a
/// Data Memory Barrier, Inner Shareable (`DMB ISH`) instruction so a core's store
/// to its own flag becomes globally visible before its subsequent load of an opposing flag.
#[inline(always)]
pub fn dekker_fence() {
    fence(Ordering::SeqCst);
}

/// Ordering for every V2 flag access that the diagram does not mark with a fence.
///
/// The diagram assumes only cache coherence, so these accesses are `Relaxed`: they do not
/// order the protected data. This is deliberate (it is one of the V2 flaws the tests measure).
pub const COHERENT: Ordering = Ordering::Relaxed;

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    #[test]
    fn atomic_primitives_and_fence_work() {
        let flag = AtomicBool::new(false);
        flag.store(true, Ordering::Release);
        dekker_fence();
        assert!(flag.load(Ordering::Acquire));
    }
}
