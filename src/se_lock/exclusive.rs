//! Exclusive-mode (writer) path of the V2 diagram: Queued, Head, Scan, write, release.
//!
//! ```text
//! Queued --spin on predecessor--> Queued --hand off--> Head: W=1 + fence
//! Head --(U = 0)--> Scan --(all R[x]=0)--> redo lookup; write
//! write --(successor waiting) keep W=1, hand off--> Idle
//! write --(queue empty) W=0, leave queue---------> Idle
//! ```
//!
//! Writers wait for each other in FIFO order (CLH queue). While a chain of writers keeps
//! handing off, `W` never drops to 0, so readers wait for the whole chain. The diagram's
//! note "we still need some rules for fairness" is left unanswered on purpose.

use crate::{
    se_lock::SeLockV2,
    sync::{
        atomic::{dekker_fence, COHERENT},
        kernel_env::{spin_wait_step, SpinWaitHook},
    },
};

impl<T, const N: usize> SeLockV2<T, N> {
    /// Acquires exclusive (writer) access for `core`.
    ///
    /// Joins the queue and spins on its predecessor; once handed off it is **Head**: sets
    /// `W = 1` + fence, waits for `U = 0`, then **Scan**s until every `R[x]` reads 0.
    /// The caller is then in "redo lookup; write".
    pub fn exclusive_acquire<H: SpinWaitHook>(&self, core: usize, hook: &mut H) {
        debug_assert!(core < N, "core index out of bounds");
        self.writer_queue.acquire(core, hook); // Queued: spin on predecessor until hand off
        self.w_flag.store(true, COHERENT); //     Head: W = 1
        dekker_fence(); //                         + fence
        while self.u_flag.load(COHERENT) {
            spin_wait_step(hook); //               wait for U = 0
        }
        self.wait_slots_clear(None, hook); //      Scan: all R[x] = 0
    }

    /// Releases exclusive (writer) access for `core`.
    ///
    /// "Successor waiting": keep `W = 1` and hand off. "Queue empty": `W = 0`, then leave
    /// the queue. The successor check is a plain read of the queue tail.
    #[inline(always)]
    pub fn exclusive_release(&self, core: usize) {
        debug_assert!(core < N, "core index out of bounds");
        debug_assert!(self.is_writer_active(), "W must be set on exclusive_release");
        if !self.writer_queue.has_successor(core) {
            self.w_flag.store(false, COHERENT); // queue empty: W = 0
        } //                                       successor waiting: keep W = 1
        self.writer_queue.release(core); //        hand off / leave queue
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
    fn exclusive_writers_drain_readers_and_serialize_updates() {
        const CORES: usize = 4;
        const WRITES_PER_CORE: u64 = 250;

        let lock = Arc::new(SeLockV2::<u64, CORES>::new(0));
        let barrier = Arc::new(Barrier::new(CORES));

        // The writer must not pass while R[0] == 1 (flags only: with relaxed orderings,
        // touching `data` from both sides here would be a data race).
        let mut hook = NoOpSpinHook;
        lock.shared_acquire(0, &mut hook);
        let lock_writer = Arc::clone(&lock);
        let entered = Arc::new(AtomicBool::new(false));
        let entered_w = Arc::clone(&entered);
        let writer_handle = thread::spawn(move || {
            let mut hook = NoOpSpinHook;
            lock_writer.exclusive_acquire(1, &mut hook);
            entered_w.store(true, SeqCst);
            lock_writer.exclusive_release(1);
        });

        thread::sleep(std::time::Duration::from_millis(50));
        assert!(!entered.load(SeqCst), "writer passed an active reader");
        lock.shared_release(0);
        writer_handle.join().unwrap();
        assert!(entered.load(SeqCst));

        // 4 concurrent exclusive writers increment the protected value.
        let mut handles = Vec::new();
        for core in 0..CORES {
            let lock_ref = Arc::clone(&lock);
            let barrier_ref = Arc::clone(&barrier);

            handles.push(thread::spawn(move || {
                let mut hook = NoOpSpinHook;
                barrier_ref.wait();

                for _ in 0..WRITES_PER_CORE {
                    lock_ref.exclusive_acquire(core, &mut hook);
                    unsafe {
                        lock_ref.write_unchecked(|v| *v += 1);
                    }
                    lock_ref.exclusive_release(core);
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        lock.shared_acquire(0, &mut hook);
        let final_val = unsafe { lock.read_unchecked(0, |v| *v) };
        lock.shared_release(0);
        assert_eq!(final_val, (CORES as u64) * WRITES_PER_CORE);
    }

    #[test]
    fn head_waits_for_upgrader_to_clear_u() {
        let lock = Arc::new(SeLockV2::<u64, 2>::new(0));
        let mut hook = NoOpSpinHook;
        lock.shared_acquire(0, &mut hook);
        assert!(lock.try_upgrade(0, &mut hook)); // core 0 is in Write upgrade, U = 1

        let l = Arc::clone(&lock);
        let writer = thread::spawn(move || {
            let mut hook = NoOpSpinHook;
            l.exclusive_acquire(1, &mut hook);
            let u_seen = l.is_upgrade_active();
            l.exclusive_release(1);
            u_seen
        });
        while !lock.is_writer_active() {
            std::hint::spin_loop();
        }
        thread::sleep(std::time::Duration::from_millis(30));
        assert!(!writer.is_finished(), "the head passed U = 1");
        lock.upgrade_release(0);
        assert!(!writer.join().unwrap());
    }

    /// Queue empty at release: "W = 0, leave queue".
    #[test]
    fn release_with_empty_queue_clears_w() {
        let lock = SeLockV2::<u64, 2>::new(0);
        let mut hook = NoOpSpinHook;
        lock.exclusive_acquire(0, &mut hook);
        assert!(lock.is_writer_active());
        lock.exclusive_release(0);
        assert!(!lock.is_writer_active());
    }

    /// Successor waiting at release: "keep W = 1, hand off". `W` never reads 0 between
    /// the two writers, so a reader cannot get in between them.
    #[test]
    fn release_with_successor_keeps_w_set_across_hand_off() {
        let lock = Arc::new(SeLockV2::<u64, 2>::new(0));
        let inside = Arc::new(AtomicBool::new(false));
        let go = Arc::new(AtomicBool::new(false));
        let mut hook = NoOpSpinHook;
        lock.exclusive_acquire(0, &mut hook);

        let (l, i, g) = (Arc::clone(&lock), Arc::clone(&inside), Arc::clone(&go));
        let successor = thread::spawn(move || {
            let mut hook = NoOpSpinHook;
            l.exclusive_acquire(1, &mut hook);
            i.store(true, SeqCst);
            while !g.load(SeqCst) {
                std::hint::spin_loop();
            }
            l.exclusive_release(1);
        });
        while !lock.writer_queue.has_successor(0) {
            std::hint::spin_loop();
        }

        lock.exclusive_release(0);
        while !inside.load(SeqCst) {
            assert!(lock.is_writer_active(), "W dropped to 0 during the hand-off");
        }
        assert!(lock.is_writer_active());
        go.store(true, SeqCst);
        successor.join().unwrap();
        assert!(!lock.is_writer_active(), "the last writer found the queue empty: W = 0");
    }
}
