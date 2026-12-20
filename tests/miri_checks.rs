//! Miri Undefined Behavior (UB), pointer-aliasing, and 64-byte alignment audit for `SeLockV2`.
//!
//! Run with:
//! `cargo +nightly miri test --test miri_checks`
//!
//! The default tests must pass under Miri: they exercise every V2 path (Enter, Back off, Read,
//! in-place upgrade, lost upgrade, queue, head, scan, hand-off) with Stacked Borrows checks on
//! the `UnsafeCell` accesses, including multi-threaded runs that touch only the flags.
//!
//! The `#[ignore]`d `miri_flaw_*` test is expected to **fail** under Miri: Miri's data-race
//! detector reports the reader/writer race that V2's relaxed "clear R[i]" allows. Run it with
//! `cargo +nightly miri test --test miri_checks -- --ignored` and use several seeds
//! (`MIRIFLAGS="-Zmiri-many-seeds=0..32"`) because Miri explores one schedule per seed.

#![cfg(not(loom))]

use se_lock_v2::{
    se_lock::{SeLockV2, UpgradeOutcome},
    sync::{
        cache::L1_CACHE_LINE_SIZE,
        kernel_env::{NoOpSpinHook, SpinWaitHook},
    },
};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::Arc;
use std::thread;

#[test]
fn miri_verifies_40_core_alignment_and_non_overlapping_slots() {
    let lock = SeLockV2::<[u64; 4], 40>::new([1, 2, 3, 4]);
    let mut hook = NoOpSpinHook;

    assert_eq!(core::mem::align_of::<SeLockV2<[u64; 4], 40>>(), L1_CACHE_LINE_SIZE);

    // Touch every reader slot across all 40 cores to verify bounds and alignment under Miri.
    for core in 0..40 {
        lock.shared_acquire(core, &mut hook);
        assert!(lock.is_reader_active(core));
        let sum = unsafe { lock.read_unchecked(core, |arr| arr.iter().sum::<u64>()) };
        assert_eq!(sum, 10);
        lock.shared_release(core);
        assert!(!lock.is_reader_active(core));
    }
}

#[test]
fn miri_verifies_aliasing_across_shared_upgrade_and_exclusive_cycles() {
    let lock = SeLockV2::<u64, 4>::new(0);
    let mut hook = NoOpSpinHook;

    // 1. Read -> in-place upgrade -> write -> clear U -> release -> clear R[i]
    lock.shared_acquire(0, &mut hook);
    let v0 = unsafe { lock.read_unchecked(0, |v| *v) };
    assert_eq!(v0, 0);
    assert_eq!(lock.upgrade(0, &mut hook), UpgradeOutcome::InPlace);
    unsafe { lock.write_unchecked(|v| *v += 25) };
    lock.upgrade_release(0);

    // 2. Queued -> head -> scan -> write -> queue empty: W = 0, leave queue
    lock.exclusive_acquire(1, &mut hook);
    unsafe { lock.write_unchecked(|v| *v *= 2) };
    lock.exclusive_release(1);

    // 3. A second writer on another core reuses recycled CLH nodes.
    lock.exclusive_acquire(2, &mut hook);
    unsafe { lock.write_unchecked(|v| *v += 1) };
    lock.exclusive_release(2);
    lock.exclusive_acquire(1, &mut hook);
    unsafe { lock.write_unchecked(|v| *v += 1) };
    lock.exclusive_release(1);

    // 4. Shared read sees all writes.
    lock.shared_acquire(3, &mut hook);
    let v = unsafe { lock.read_unchecked(3, |v| *v) };
    lock.shared_release(3);
    assert_eq!(v, 52);
    assert!(!lock.is_writer_active() && !lock.is_upgrade_active());
}

/// "Lost U or W = 1": a writer becomes head while core 0 is in Read, so core 0's upgrade
/// sees `W = 1`, clears `R[0]`, joins the queue behind the writer and gets the lock by hand-off.
#[test]
fn miri_verifies_lost_upgrade_goes_through_the_queue() {
    let lock = Arc::new(SeLockV2::<(), 2>::new(()));
    let mut hook = NoOpSpinHook;
    lock.shared_acquire(0, &mut hook);

    let l = Arc::clone(&lock);
    let writer = thread::spawn(move || {
        let mut hook = NoOpSpinHook;
        l.exclusive_acquire(1, &mut hook); // head: W = 1, then waits for R[0] = 0
        l.exclusive_release(1);
    });
    while !lock.is_writer_active() {
        thread::yield_now();
    }

    assert_eq!(lock.upgrade(0, &mut hook), UpgradeOutcome::Queued);
    assert!(!lock.is_reader_active(0), "the loser cleared R[0]");
    assert!(lock.is_writer_active(), "core 0 is now head: W = 1");
    lock.exclusive_release(0);
    writer.join().unwrap();
    assert!(!lock.is_writer_active());
}

/// Back off: the reader's spin calls the IPI hook and never re-raises `R[i]` while spinning.
#[test]
fn miri_verifies_backoff_spin_and_retry() {
    struct Release<'a>(&'a SeLockV2<u64, 2>, usize);
    impl SpinWaitHook for Release<'_> {
        fn on_spin(&mut self) {
            self.1 += 1;
            assert!(!self.0.is_reader_active(0));
            if self.1 == 3 {
                self.0.exclusive_release(1);
            }
        }
    }
    let lock = SeLockV2::<u64, 2>::new(5);
    let mut hook = NoOpSpinHook;
    lock.exclusive_acquire(1, &mut hook);
    let mut rel = Release(&lock, 0);
    lock.shared_acquire(0, &mut rel);
    assert_eq!(rel.1, 3);
    assert_eq!(unsafe { lock.read_unchecked(0, |v| *v) }, 5);
    lock.shared_release(0);
}

/// Real threads, flags only: readers, writers and upgraders run every path concurrently
/// without touching the protected data (so this test is free of the V2 data race).
#[test]
fn miri_verifies_concurrent_paths_on_flags_only() {
    const CORES: usize = 3;
    let lock = Arc::new(SeLockV2::<(), CORES>::new(()));
    let done = Arc::new(AtomicUsize::new(0));
    let hs: Vec<_> = (0..CORES)
        .map(|core| {
            let (l, d) = (Arc::clone(&lock), Arc::clone(&done));
            thread::spawn(move || {
                let mut hook = NoOpSpinHook;
                for round in 0..3 {
                    match (core + round) % 3 {
                        0 => {
                            l.shared_acquire(core, &mut hook);
                            l.shared_release(core);
                        }
                        1 => {
                            l.exclusive_acquire(core, &mut hook);
                            l.exclusive_release(core);
                        }
                        _ => {
                            l.shared_acquire(core, &mut hook);
                            match l.upgrade(core, &mut hook) {
                                UpgradeOutcome::InPlace => l.upgrade_release(core),
                                UpgradeOutcome::Queued => l.exclusive_release(core),
                            }
                        }
                    }
                }
                d.fetch_add(1, SeqCst);
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    assert_eq!(done.load(SeqCst), CORES);
    assert!(!lock.is_writer_active() && !lock.is_upgrade_active());
    for c in 0..CORES {
        assert!(!lock.is_reader_active(c));
    }
}

/// Expected to FAIL under Miri (data race): V2's relaxed "clear R[i]" lets the writer's write
/// race with the reader's read. Not run by default.
#[test]
#[ignore = "V2 flaw demo: Miri reports a data race; run with --ignored"]
fn miri_flaw_reader_writer_data_race() {
    let lock = Arc::new(SeLockV2::<u64, 2>::new(0));
    let l = Arc::clone(&lock);
    let reader = thread::spawn(move || {
        let mut hook = NoOpSpinHook;
        l.shared_acquire(0, &mut hook);
        let v = unsafe { l.read_unchecked(0, |v| *v) };
        l.shared_release(0);
        v
    });
    let mut hook = NoOpSpinHook;
    lock.exclusive_acquire(1, &mut hook);
    unsafe { lock.write_unchecked(|v| *v += 1) };
    lock.exclusive_release(1);
    let _ = reader.join().unwrap();
}
