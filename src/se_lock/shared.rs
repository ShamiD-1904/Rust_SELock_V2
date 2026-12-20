//! Shared-mode (reader) path of the V2 diagram: Enter, Set `R[i]=1` + fence, Read, Back off.
//!
//! ```text
//! Idle --Enter--> Set R[i]=1 + fence --(W & U = 0)--> Read
//!                                    --(W or U = 1) clear R[i]=0--> Back off
//! Back off --spin--> Back off --retry--> Idle (then Enter again)
//! ```
//!
//! The diagram does not say what "spin" waits for. Here the backed-off core spins
//! **read-only** on `W` and `U` until both read 0, then retries from Idle (`R[i]` is raised
//! and fenced again). The diagram also draws no plain reader exit; [`SeLockV2::shared_release`]
//! uses the same "clear `R[i]`" step that ends every other path.
//!
//! All stores and loads are `COHERENT` (relaxed); the only barrier is the drawn fence.

use crate::{
    se_lock::SeLockV2,
    sync::{
        atomic::{dekker_fence, COHERENT},
        kernel_env::{spin_wait_step, SpinWaitHook},
    },
};

impl<T, const N: usize> SeLockV2<T, N> {
    /// One pass of Enter: `Set R[i]=1 + fence`, then check `W & U = 0`.
    ///
    /// Returns `true` in **Read** (`R[core]` stays 1). Returns `false` after taking the
    /// "W or U = 1" edge, which clears `R[core]` again (the core is now in Back off).
    #[inline(always)]
    pub fn try_shared_acquire(&self, core: usize) -> bool {
        debug_assert!(core < N, "core index out of bounds");
        self.readers[core].store(true, COHERENT); // Set R[i] = 1
        dekker_fence(); //                           + fence
        if !self.w_flag.load(COHERENT) && !self.u_flag.load(COHERENT) {
            true //                                  W & U = 0 -> Read
        } else {
            self.readers[core].store(false, COHERENT); // W or U = 1: clear R[i] = 0
            false
        }
    }

    /// Acquires shared (reader) access for `core`: Enter, and on failure Back off, spin
    /// until `W` and `U` read 0, retry. Every spin iteration calls `hook` (IPI servicing).
    #[inline(always)]
    pub fn shared_acquire<H: SpinWaitHook>(&self, core: usize, hook: &mut H) {
        while !self.try_shared_acquire(core) {
            // Back off: spin (read-only) ...
            while self.w_flag.load(COHERENT) || self.u_flag.load(COHERENT) {
                spin_wait_step(hook);
            }
            // ... then retry: back to Idle and Enter again.
        }
    }

    /// Releases shared (reader) access for `core`: clear `R[i]`, back to Idle.
    ///
    /// Relaxed, like every other unfenced step: nothing orders the reads made in **Read**
    /// before this store, so a writer can see `R[i] = 0` while those reads are still
    /// in flight on a weakly ordered CPU.
    #[inline(always)]
    pub fn shared_release(&self, core: usize) {
        debug_assert!(core < N, "core index out of bounds");
        self.readers[core].store(false, COHERENT);
    }

    /// Executes `f` with a shared reference to the protected data while `core` is in **Read**.
    ///
    /// # Safety
    /// Caller must be in Read (`shared_acquire` or a successful `try_shared_acquire`, and no
    /// `shared_release`/`try_upgrade` since). The V2 protocol itself does not make this
    /// sound on weak memory: see `tests/loom_concurrency.rs`.
    #[inline(always)]
    pub unsafe fn read_unchecked<R>(&self, core: usize, f: impl FnOnce(&T) -> R) -> R {
        debug_assert!(core < N, "core index out of bounds");

        #[cfg(loom)]
        {
            self.data.with(|ptr| unsafe { f(&*ptr) })
        }

        #[cfg(not(loom))]
        {
            let ptr = self.data.get();
            unsafe { f(&*ptr) }
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use crate::sync::kernel_env::NoOpSpinHook;
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    use std::sync::{Arc, Barrier};
    use std::thread;

    #[test]
    fn concurrent_readers_enter_and_release_independently() {
        const CORES: usize = 4;
        let lock = Arc::new(SeLockV2::<u64, CORES>::new(42));
        let barrier = Arc::new(Barrier::new(CORES));

        let mut handles = Vec::new();
        for core in 0..CORES {
            let lock_ref = Arc::clone(&lock);
            let barrier_ref = Arc::clone(&barrier);

            handles.push(thread::spawn(move || {
                let mut hook = NoOpSpinHook;
                lock_ref.shared_acquire(core, &mut hook);
                assert!(lock_ref.is_reader_active(core));

                // All 4 cores are in Read at the same time.
                barrier_ref.wait();
                let val = unsafe { lock_ref.read_unchecked(core, |v| *v) };
                assert_eq!(val, 42);
                barrier_ref.wait();

                lock_ref.shared_release(core);
                assert!(!lock_ref.is_reader_active(core));
            }));
        }

        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn reader_backs_off_with_flag_cleared_while_w_or_u_is_set() {
        let lock = SeLockV2::<(), 2>::new(());

        lock.w_flag.store(true, SeqCst);
        assert!(!lock.try_shared_acquire(0), "W = 1 must send the reader to Back off");
        assert!(!lock.is_reader_active(0), "Back off clears R[i]");
        lock.w_flag.store(false, SeqCst);

        lock.u_flag.store(true, SeqCst);
        assert!(!lock.try_shared_acquire(0), "U = 1 must send the reader to Back off");
        assert!(!lock.is_reader_active(0));
        lock.u_flag.store(false, SeqCst);

        assert!(lock.try_shared_acquire(0), "W & U = 0 enters Read");
        assert!(lock.is_reader_active(0));
        lock.shared_release(0);
    }

    #[test]
    fn backed_off_reader_spins_read_only_then_retries() {
        struct Probe<'a> {
            lock: &'a SeLockV2<(), 2>,
            spins: usize,
            raised_while_spinning: bool,
        }
        impl crate::sync::kernel_env::SpinWaitHook for Probe<'_> {
            fn on_spin(&mut self) {
                self.spins += 1;
                self.raised_while_spinning |= self.lock.is_reader_active(0);
                if self.spins == 50 {
                    self.lock.w_flag.store(false, SeqCst); // the writer leaves
                }
            }
        }

        let lock = SeLockV2::<(), 2>::new(());
        lock.w_flag.store(true, SeqCst);
        let mut probe = Probe { lock: &lock, spins: 0, raised_while_spinning: false };
        lock.shared_acquire(0, &mut probe);

        assert_eq!(probe.spins, 50, "the reader spins in Back off until W = 0");
        assert!(!probe.raised_while_spinning, "Back off must not re-raise R[i] while spinning");
        assert!(lock.is_reader_active(0), "retry succeeded: the reader is in Read");
        lock.shared_release(0);
    }

    #[test]
    fn reader_waits_for_writer_then_enters() {
        let lock = Arc::new(SeLockV2::<u64, 2>::new(0));
        let mut hook = NoOpSpinHook;
        lock.exclusive_acquire(1, &mut hook);

        let entered = Arc::new(AtomicBool::new(false));
        let (l, e) = (Arc::clone(&lock), Arc::clone(&entered));
        let reader = thread::spawn(move || {
            let mut hook = NoOpSpinHook;
            l.shared_acquire(0, &mut hook);
            e.store(true, SeqCst);
            l.shared_release(0);
        });

        thread::sleep(std::time::Duration::from_millis(50));
        assert!(!entered.load(SeqCst), "reader entered while W = 1");
        lock.exclusive_release(1);
        reader.join().unwrap();
        assert!(entered.load(SeqCst));
    }
}
