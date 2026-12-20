//! Cache-line alignment and padding primitives to prevent false sharing across cores.

use core::ops::{Deref, DerefMut};

/// Level 1 (L1) data cache-line size in bytes (64 bytes on Arm Cortex-A72 and x86_64).
pub const L1_CACHE_LINE_SIZE: usize = 64;

/// Aligns and pads an inner value `T` to a dedicated 64-byte Level 1 (L1) cache line.
///
/// Prevents false sharing when multiple cores concurrently update adjacent per-core
/// reader slots or poll the global writer flag at scales of 40 or more cores.
#[repr(align(64))]
#[derive(Debug, Default)]
pub struct CachePadded<T> {
    value: T,
}

impl<T> CachePadded<T> {
    /// Wraps a value in a 64-byte cache-line-aligned container.
    #[inline(always)]
    pub const fn new(value: T) -> Self {
        Self { value }
    }

    /// Consumes the wrapper and returns the inner value.
    #[inline(always)]
    pub fn into_inner(self) -> T {
        self.value
    }
}

impl<T> Deref for CachePadded<T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T> DerefMut for CachePadded<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

// Compile-time invariants verifying 64-byte alignment and size isolation.
const _: () = {
    use crate::sync::atomic::AtomicBool;
    assert!(core::mem::align_of::<CachePadded<AtomicBool>>() == L1_CACHE_LINE_SIZE);
    assert!(core::mem::size_of::<CachePadded<AtomicBool>>() == L1_CACHE_LINE_SIZE);
};

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use crate::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn per_core_slots_sit_on_distinct_cache_lines() {
        let slots: [CachePadded<AtomicBool>; 40] =
            core::array::from_fn(|_| CachePadded::new(AtomicBool::new(false)));

        for i in 0..39 {
            let addr_curr = &slots[i] as *const _ as usize;
            let addr_next = &slots[i + 1] as *const _ as usize;
            assert_eq!(addr_curr % L1_CACHE_LINE_SIZE, 0);
            assert_eq!(addr_next - addr_curr, L1_CACHE_LINE_SIZE);
        }

        // Verify Deref ergonomics on atomic operations
        slots[0].store(true, Ordering::Release);
        assert!(slots[0].load(Ordering::Acquire));
    }
}