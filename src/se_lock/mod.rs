//! Per-processor Shared-Exclusive (SE) lock, hand-drawn design V2.
//!
//! Shared state, exactly as in the V2 diagram:
//!
//! | Name      | Meaning                                                        |
//! |-----------|----------------------------------------------------------------|
//! | `R[i]`    | core `i` is reading or trying to (one flag per core, packed)   |
//! | `W`       | the head writer of the queue holds or is acquiring the lock    |
//! | `U`       | a reader has won the in-place upgrade                          |
//! | queue     | FIFO CLH queue of exclusive writers ("spin on predecessor")    |
//!
//! Per-core state machine (step names match `tests/model_check.rs` and the docs):
//!
//! ```text
//! Idle(R[i]=0) --Enter--> [S1] Set R[i]=1 + fence
//!   S1 --(W & U = 0)--------------------------> Read
//!   S1 --(W or U = 1) clear R[i]=0------------> Back off --spin--> Back off --retry--> Idle
//!   Read --(W = 0; win U) keep R[i]=1---------> Wait(U=1) --(all other R[x]=0)--> Write upgrade
//!   Write upgrade --clear U--> release --clear R[i]--> Idle
//!   Read --(lost U or W = 1) clear R[i]-------> Queued --spin on predecessor--> Queued
//!   Queued --hand off--> Head: W=1 + fence --(U = 0)--> Scan --(all R[x]=0)--> redo lookup; write
//!   write --(successor waiting) keep W=1, hand off--------> Idle
//!   write --(queue empty) W=0, leave queue----------------> Idle
//! ```
//!
//! The diagram ends with "we still need some rules for fairness": V2 has none, and none are
//! added here. Every flag access the diagram does not mark with a fence is `Relaxed`
//! ([`COHERENT`]), as in the original (V1) repository.

pub mod exclusive;
pub mod queue;
pub mod shared;
pub mod upgrade;

use crate::{
    se_lock::queue::ClhQueueLock,
    sync::{
        atomic::{AtomicBool, UnsafeCell, COHERENT},
        kernel_env::{spin_wait_step, SpinWaitHook},
    },
};

pub use upgrade::UpgradeOutcome;

/// V2 per-processor Shared-Exclusive (SE) lock parameterized over `N` cores.
#[repr(C)] // keep the C field order, so R[], W and U sit next to each other as in seL4
pub struct SeLockV2<T, const N: usize> {
    pub(crate) readers: [AtomicBool; N],      // R[0..N-1], packed (the diagram has no padding)
    pub(crate) w_flag: AtomicBool,            // W
    pub(crate) u_flag: AtomicBool,            // U
    pub(crate) writer_queue: ClhQueueLock<N>, // CLH nodes are cache-aligned
    pub(crate) data: UnsafeCell<T>,
}

// SAFETY: `SeLockV2` is meant to synchronize access to `T` across cores. The tests in
// `tests/` show where the V2 protocol fails to do so; that is the point of this crate.
unsafe impl<T: Send, const N: usize> Send for SeLockV2<T, N> {}
unsafe impl<T: Send + Sync, const N: usize> Sync for SeLockV2<T, N> {}

impl<T, const N: usize> SeLockV2<T, N> {
    /// Creates a new unlocked lock wrapping `initial`. Every core starts in Idle (`R[i] = 0`).
    pub fn new(initial: T) -> Self {
        assert!(N > 0, "SeLockV2 requires at least 1 core");
        Self {
            readers: core::array::from_fn(|_| AtomicBool::new(false)),
            w_flag: AtomicBool::new(false),
            u_flag: AtomicBool::new(false),
            writer_queue: ClhQueueLock::new(),
            data: UnsafeCell::new(initial),
        }
    }

    /// Returns `true` if core `core` currently advertises `R[core] == 1`.
    #[inline(always)]
    pub fn is_reader_active(&self, core: usize) -> bool {
        debug_assert!(core < N, "core index out of bounds");
        self.readers[core].load(COHERENT)
    }

    /// Returns `true` if the head writer holds or is acquiring the lock (`W == 1`).
    #[inline(always)]
    pub fn is_writer_active(&self) -> bool {
        self.w_flag.load(COHERENT)
    }

    /// Returns `true` if a reader has won the upgrade flag (`U == 1`).
    #[inline(always)]
    pub fn is_upgrade_active(&self) -> bool {
        self.u_flag.load(COHERENT)
    }

    /// `true` when every reader slot is 0, ignoring `except` (the caller's own slot).
    /// "Until all `R[x] = 0`": every slot is re-read on each call.
    #[inline(always)]
    pub(crate) fn slots_clear(&self, except: Option<usize>) -> bool {
        (0..N).all(|i| Some(i) == except || !self.readers[i].load(COHERENT))
    }

    /// Spins (servicing IPIs through `hook`) until every slot other than `except` is 0.
    #[inline(always)]
    pub(crate) fn wait_slots_clear<H: SpinWaitHook>(&self, except: Option<usize>, hook: &mut H) {
        while !self.slots_clear(except) {
            spin_wait_step(hook);
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use crate::sync::cache::L1_CACHE_LINE_SIZE;

    #[test]
    fn v2_layout_is_packed_like_the_diagram() {
        let lock = SeLockV2::<u64, 40>::new(0);

        assert!(!lock.is_writer_active());
        assert!(!lock.is_upgrade_active());
        for core in 0..40 {
            assert!(!lock.is_reader_active(core));
        }

        // R[0..N-1] is a packed byte array: no padding between slots.
        assert_eq!(core::mem::size_of::<[AtomicBool; 40]>(), 40);
        let r0 = &lock.readers[0] as *const _ as usize;
        let r1 = &lock.readers[1] as *const _ as usize;
        assert_eq!(r1 - r0, 1);

        // W and U follow R[] directly (repr(C)), so they share a cache line with the slots.
        let w = &lock.w_flag as *const _ as usize;
        let u = &lock.u_flag as *const _ as usize;
        assert_eq!(w, r0 + 40);
        assert_eq!(u, w + 1);

        // The CLH queue keeps its own cache-line alignment.
        assert_eq!(&lock.writer_queue as *const _ as usize % L1_CACHE_LINE_SIZE, 0);
    }
}
