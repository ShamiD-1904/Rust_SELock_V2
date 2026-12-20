//! In-place upgrade path of the V2 diagram (from **Read**).
//!
//! ```text
//! Read --(W = 0; win U) keep R[i]=1--> Wait(U=1) --(all other R[x]=0)--> Write upgrade
//! Write upgrade --clear U--> release --clear R[i]--> Idle
//! Read --(lost U or W = 1) clear R[i]--> Queued   (then the writer path; caller redoes lookup)
//! ```
//!
//! Implemented exactly as drawn. The winner **keeps `R[i] = 1`** from Read until its release,
//! so a head writer's scan always waits for it. Two V2 rules stay as drawn
//! (see `docs/v2_design_flaws.md`):
//!
//! * **Check-then-act on `W`.** "W = 0" and "win U" are two separate steps, so a writer can
//!   set `W` (and pass its "U = 0" check) between them. Because the upgrader keeps `R[i] = 1`,
//!   that writer then waits in its scan: the race costs time, not safety.
//! * **No fence after winning `U`.** The reader side fences between `R[i]=1` and its load of
//!   `U`; the upgrader does not fence between its `U` swap and its loads of `R[x]`.
//!
//! `U` is won with an atomic exchange (`__atomic_exchange_n`), as in the original repository.

use crate::{
    se_lock::SeLockV2,
    sync::{atomic::COHERENT, kernel_env::SpinWaitHook},
};

/// Result of [`SeLockV2::upgrade`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpgradeOutcome {
    /// Won `U`: holds exclusive access "in place". Release with `upgrade_release`.
    InPlace,
    /// Lost `U` or saw `W = 1`: went through the writer queue ("Queued" -> "Head").
    /// Release with `exclusive_release`. Anything read before the upgrade may be stale:
    /// the caller must **redo the lookup**, as the diagram's head state says.
    Queued,
}

impl<T, const N: usize> SeLockV2<T, N> {
    /// Attempts the in-place upgrade from **Read**.
    ///
    /// - Returns `true` after "W = 0; win U", "keep `R[i]=1`" and "Wait (U=1)" until every other
    ///   `R[x]` reads 0. The core is in **Write upgrade**; release with `upgrade_release`.
    /// - Returns `false` on "lost U or W = 1", after clearing `R[core]`. The core holds
    ///   nothing; [`SeLockV2::upgrade`] continues into the writer queue.
    pub fn try_upgrade<H: SpinWaitHook>(&self, core: usize, hook: &mut H) -> bool {
        debug_assert!(core < N, "core index out of bounds");
        debug_assert!(self.is_reader_active(core), "core must be in Read before upgrading");

        // "W = 0; win U": the W check and the U exchange are separate steps (flaw).
        if !self.w_flag.load(COHERENT) && !self.u_flag.swap(true, COHERENT) {
            // "keep R[i] = 1": R[core] stays raised until upgrade_release.
            // Wait (U = 1) until all other R[x] = 0. No fence after winning U (flaw).
            self.wait_slots_clear(Some(core), hook);
            true
        } else {
            self.readers[core].store(false, COHERENT); // lost U or W = 1: clear R[i]
            false
        }
    }

    /// The whole upgrade as drawn: the winner upgrades in place (release with
    /// `upgrade_release`); the loser clears its slot and joins the writer queue at the tail
    /// (release with `exclusive_release`, and redo the lookup first).
    pub fn upgrade<H: SpinWaitHook>(&self, core: usize, hook: &mut H) -> UpgradeOutcome {
        if self.try_upgrade(core, hook) {
            UpgradeOutcome::InPlace
        } else {
            self.exclusive_acquire(core, hook);
            UpgradeOutcome::Queued
        }
    }

    /// Leaves **Write upgrade**: "clear U", "release", then "clear `R[i]`" back to Idle.
    ///
    /// The order matters: `R[core]` (kept at 1 through the upgrade) is cleared only after `U`,
    /// so a waiting head writer cannot pass its scan while the upgrader still holds `U`.
    #[inline(always)]
    pub fn upgrade_release(&self, core: usize) {
        debug_assert!(core < N, "core index out of bounds");
        debug_assert!(self.is_upgrade_active(), "U must be set on upgrade_release");

        self.u_flag.store(false, COHERENT); // clear U
        self.readers[core].store(false, COHERENT); // release -> clear R[i] -> Idle
    }

    /// Executes `f` with a mutable reference to the protected data while `core` holds
    /// exclusive access (after `try_upgrade` returned `true`, or after `exclusive_acquire`).
    ///
    /// # Safety
    /// Caller must hold exclusive ownership as the V2 protocol defines it. The protocol
    /// does not guarantee that this is actually exclusive: see `tests/`.
    #[inline(always)]
    pub unsafe fn write_unchecked<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        #[cfg(loom)]
        {
            self.data.with_mut(|ptr| unsafe { f(&mut *ptr) })
        }

        #[cfg(not(loom))]
        {
            let ptr = self.data.get();
            unsafe { f(&mut *ptr) }
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use crate::sync::kernel_env::NoOpSpinHook;
    use std::sync::atomic::Ordering::SeqCst;
    use std::sync::{Arc, Barrier};
    use std::thread;

    #[test]
    fn single_reader_wins_upgrade_and_loser_drops_slot() {
        const CORES: usize = 2;
        let lock = Arc::new(SeLockV2::<u64, CORES>::new(10));
        let barrier = Arc::new(Barrier::new(CORES));

        let mut handles = Vec::new();
        for core in 0..CORES {
            let lock_ref = Arc::clone(&lock);
            let barrier_ref = Arc::clone(&barrier);

            handles.push(thread::spawn(move || {
                let mut hook = NoOpSpinHook;
                lock_ref.shared_acquire(core, &mut hook);
                barrier_ref.wait();

                let won = lock_ref.try_upgrade(core, &mut hook);
                if won {
                    unsafe {
                        lock_ref.write_unchecked(|val| *val += 5);
                    }
                    lock_ref.upgrade_release(core);
                } else {
                    assert!(!lock_ref.is_reader_active(core));
                }
                won
            }));
        }

        let results: Vec<bool> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(results.iter().filter(|&&w| w).count(), 1);
        assert!(!lock.is_upgrade_active());
        assert!(!lock.is_reader_active(0));
        assert!(!lock.is_reader_active(1));

        let mut hook = NoOpSpinHook;
        lock.shared_acquire(0, &mut hook);
        let final_val = unsafe { lock.read_unchecked(0, |v| *v) };
        lock.shared_release(0);
        assert_eq!(final_val, 15);
    }

    /// The drawn "keep `R[i]=1`": the winner's own flag stays raised for the whole upgrade.
    #[test]
    fn upgrade_winner_keeps_its_reader_flag_raised() {
        let lock = SeLockV2::<u64, 2>::new(0);
        let mut hook = NoOpSpinHook;
        lock.shared_acquire(0, &mut hook);
        assert!(lock.is_reader_active(0));

        assert!(lock.try_upgrade(0, &mut hook));
        assert!(lock.is_upgrade_active(), "winner holds U");
        assert!(lock.is_reader_active(0), "winner keeps R[i] = 1 during the upgrade");
        lock.upgrade_release(0);
        assert!(!lock.is_upgrade_active());
        assert!(!lock.is_reader_active(0), "release clears R[i]");
    }

    /// The race the "W = 0; win U" check leaves open is now harmless: a writer that became head
    /// and passed "U = 0" before the upgrader won `U` waits in its scan for `R[upgrader]`.
    #[test]
    fn head_writer_waits_for_an_upgrader_that_kept_its_flag() {
        let lock = Arc::new(SeLockV2::<u64, 2>::new(0));
        let mut hook = NoOpSpinHook;
        lock.shared_acquire(0, &mut hook);
        assert!(lock.try_upgrade(0, &mut hook)); // core 0 in Write upgrade, R[0] = 1, U = 1

        // Simulate the window: the writer is head and already past "U = 0".
        lock.u_flag.store(false, SeqCst);
        let l = Arc::clone(&lock);
        let writer = thread::spawn(move || {
            let mut hook = NoOpSpinHook;
            l.exclusive_acquire(1, &mut hook);
            l.exclusive_release(1);
        });
        while !lock.is_writer_active() {
            std::hint::spin_loop();
        }
        thread::sleep(std::time::Duration::from_millis(30));
        assert!(!writer.is_finished(), "the writer passed its scan while R[0] = 1");
        lock.u_flag.store(true, SeqCst);
        lock.upgrade_release(0);
        writer.join().unwrap();
    }

    /// "Lost U or W = 1": a reader that sees W = 1 never touches U and leaves Read.
    #[test]
    fn upgrade_loses_when_w_is_set_and_leaves_u_alone() {
        let lock = SeLockV2::<u64, 2>::new(0);
        let mut hook = NoOpSpinHook;
        lock.shared_acquire(0, &mut hook);
        lock.w_flag.store(true, SeqCst); // a writer became head after we entered Read

        assert!(!lock.try_upgrade(0, &mut hook));
        assert!(!lock.is_upgrade_active(), "a loser must not set or clear U");
        assert!(!lock.is_reader_active(0), "the loser clears R[i]");
        lock.w_flag.store(false, SeqCst);
    }

    /// The upgrade winner waits in "Wait (U=1)" until every other reader has left.
    #[test]
    fn upgrade_winner_waits_for_other_readers() {
        let lock = Arc::new(SeLockV2::<u64, 2>::new(0));
        let mut hook = NoOpSpinHook;
        lock.shared_acquire(1, &mut hook); // another reader is in Read

        let l = Arc::clone(&lock);
        let upgrader = thread::spawn(move || {
            let mut hook = NoOpSpinHook;
            l.shared_acquire(0, &mut hook);
            let won = l.try_upgrade(0, &mut hook);
            let reader_still_in = l.is_reader_active(1);
            l.upgrade_release(0);
            (won, reader_still_in)
        });

        while !lock.is_upgrade_active() {
            std::hint::spin_loop();
        }
        thread::sleep(std::time::Duration::from_millis(30));
        assert!(!upgrader.is_finished(), "the upgrader passed an active reader");
        lock.shared_release(1);
        let (won, reader_still_in) = upgrader.join().unwrap();
        assert!(won);
        assert!(!reader_still_in);
    }

    /// The designed stale path, shown deterministically: core 0 wins U and writes; core 1
    /// read the value before that, loses, is queued, and gets exclusive access to a changed
    /// value. This is why the diagram's head state says "redo lookup".
    #[test]
    fn failed_upgrade_sees_stale_state() {
        let lock = Arc::new(SeLockV2::<(), 2>::new(()));
        let epoch = Arc::new(std::sync::atomic::AtomicU64::new(1));
        let mut hook = NoOpSpinHook;

        lock.shared_acquire(0, &mut hook);
        lock.shared_acquire(1, &mut hook);
        let seen_by_1 = epoch.load(SeqCst);

        let (l0, e0) = (Arc::clone(&lock), Arc::clone(&epoch));
        let winner = thread::spawn(move || {
            let mut hook = NoOpSpinHook;
            assert_eq!(l0.upgrade(0, &mut hook), UpgradeOutcome::InPlace);
            e0.fetch_add(1, SeqCst);
            l0.upgrade_release(0);
        });
        while !lock.is_upgrade_active() {
            std::hint::spin_loop();
        }

        assert_eq!(lock.upgrade(1, &mut hook), UpgradeOutcome::Queued);
        let now = epoch.load(SeqCst);
        lock.exclusive_release(1);
        winner.join().unwrap();

        assert_ne!(now, seen_by_1, "the loser's earlier lookup is stale: it must redo it");
    }
}
