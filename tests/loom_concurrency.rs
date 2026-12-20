//! Exhaustive weak-memory concurrency permutation tests using Loom (C11 memory model).
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo test --release --test loom_concurrency -- --nocapture --test-threads=1`
//!
//! Loom runs the **real** `SeLockV2` code under every interleaving and every weak-memory
//! outcome the C11 model allows (preemption bound 3 unless stated). Its `UnsafeCell` reports a
//! "Causality violation" whenever two accesses to the protected data are not ordered by
//! happens-before, which is exactly a data race on a weakly ordered CPU such as the Cortex-A72.
//!
//! Tests named `flaw_*` reproduce a V2 flaw and are `#[should_panic]` with the exact message
//! expected, so they cannot pass for an unrelated reason. The other tests are properties V2
//! does keep. `tests/model_check.rs` checks the same protocol under sequential consistency,
//! which separates logic flaws (fail there too) from memory-ordering flaws (fail only here).

#![cfg(loom)]

use loom::{
    sync::atomic::{fence, AtomicBool, AtomicUsize, Ordering::{Relaxed, SeqCst}},
    thread,
};
// `std::sync::Arc`, not `loom::sync::Arc`: loom's Arc touches the model from its destructor,
// which aborts the process when a `flaw_*` test unwinds out of the model.
use std::sync::Arc;
use se_lock_v2::{
    se_lock::{SeLockV2, UpgradeOutcome},
    sync::kernel_env::NoOpSpinHook,
};

fn model(bound: usize, f: impl Fn() + Sync + Send + 'static) {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(bound);
    builder.max_branches = 20_000; // V2 has several relaxed spin loops per path
    builder.check(f);
}

// ------------------------------ tool sanity ------------------------------

/// Store buffering without fences: both loads may miss the other core's store.
/// Loom must find this, or it could not check the "+ fence" handshake at all.
#[test]
#[should_panic(expected = "store buffering")]
fn litmus_store_buffering_without_fence_is_observable() {
    model(3, || {
        let (x, y) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let (x1, y1) = (x.clone(), y.clone());
        let t = thread::spawn(move || {
            x1.store(true, Relaxed);
            y1.load(Relaxed)
        });
        y.store(true, Relaxed);
        let a = x.load(Relaxed);
        let b = t.join().unwrap();
        assert!(a || b, "store buffering");
    });
}

/// With a SeqCst fence between each store and load (the diagram's "Set R[i]=1 + fence" vs
/// "Head W=1 + fence"), at least one core sees the other's store.
#[test]
fn litmus_store_buffering_with_seqcst_fences_holds() {
    model(3, || {
        let (x, y) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let (x1, y1) = (x.clone(), y.clone());
        let t = thread::spawn(move || {
            x1.store(true, Relaxed);
            fence(SeqCst);
            y1.load(Relaxed)
        });
        y.store(true, Relaxed);
        fence(SeqCst);
        let a = x.load(Relaxed);
        let b = t.join().unwrap();
        assert!(a || b, "store buffering");
    });
}

// ------------------------------ properties V2 keeps ------------------------------

/// Two writers are serialized by the CLH queue, and the queue's own Release/Acquire
/// hand-off orders their writes: no data race between writers.
#[test]
fn writers_are_serialized_by_the_queue() {
    model(3, || {
        let lock = Arc::new(SeLockV2::<u64, 2>::new(0));
        let hs: Vec<_> = (0..2)
            .map(|core| {
                let l = lock.clone();
                thread::spawn(move || {
                    let mut hook = NoOpSpinHook;
                    l.exclusive_acquire(core, &mut hook);
                    unsafe { l.write_unchecked(|v| *v += 1) };
                    l.exclusive_release(core);
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        assert_eq!(unsafe { lock.write_unchecked(|v| *v) }, 2);
    });
}

/// Two cores are in Read together and both try to upgrade: `U` is one atomic exchange, so
/// exactly one wins in place and the other leaves Read.
///
/// Only `try_upgrade` is used: the loser's full path (queue, spin on `U`) plus the winner's
/// spin on `R[x]` are two relaxed spin loops waiting on each other, and Loom cannot show
/// progress through those (it keeps exploring stale reads). The queue path of a loser is
/// covered by `tests/model_check.rs` and `tests/stress.rs`.
#[test]
fn two_upgraders_exactly_one_wins_in_place() {
    model(3, || {
        let lock = Arc::new(SeLockV2::<(), 2>::new(()));
        let wins = Arc::new(AtomicUsize::new(0));
        // A core is a slot index, so both slots can enter Read here, before either upgrades.
        let mut hook = NoOpSpinHook;
        lock.shared_acquire(0, &mut hook);
        lock.shared_acquire(1, &mut hook);
        let hs: Vec<_> = (0..2)
            .map(|core| {
                let (l, w) = (lock.clone(), wins.clone());
                thread::spawn(move || {
                    let mut hook = NoOpSpinHook;
                    if l.try_upgrade(core, &mut hook) {
                        w.fetch_add(1, SeqCst);
                        l.upgrade_release(core);
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        assert_eq!(wins.load(SeqCst), 1, "exactly one in-place winner");
    });
}

/// Readers never wait for each other: two readers can both be in Read.
#[test]
fn readers_share_the_lock() {
    model(3, || {
        let lock = Arc::new(SeLockV2::<u64, 2>::new(7));
        let hs: Vec<_> = (0..2)
            .map(|core| {
                let l = lock.clone();
                thread::spawn(move || {
                    let mut hook = NoOpSpinHook;
                    l.shared_acquire(core, &mut hook);
                    assert_eq!(unsafe { l.read_unchecked(core, |v| *v) }, 7);
                    l.shared_release(core);
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
    });
}

/// The upgrade's "W = 0" check and its `U` exchange are separate steps, but the winner keeps
/// `R[i] = 1`, so a head writer that slipped in between waits in its scan. Counted with an
/// atomic witness: the two are never inside exclusive sections together, even under C11.
#[test]
fn upgrader_and_writer_are_never_both_exclusive() {
    model(3, || {
        let lock = Arc::new(SeLockV2::<(), 2>::new(()));
        let inside = Arc::new(AtomicUsize::new(0));

        let (lw, iw) = (lock.clone(), inside.clone());
        let writer = thread::spawn(move || {
            let mut hook = NoOpSpinHook;
            lw.exclusive_acquire(1, &mut hook);
            assert_eq!(iw.fetch_add(1, SeqCst), 0, "two exclusive holders");
            iw.fetch_sub(1, SeqCst);
            lw.exclusive_release(1);
        });

        let mut hook = NoOpSpinHook;
        lock.shared_acquire(0, &mut hook);
        if lock.try_upgrade(0, &mut hook) {
            assert_eq!(inside.fetch_add(1, SeqCst), 0, "two exclusive holders");
            inside.fetch_sub(1, SeqCst);
            lock.upgrade_release(0);
        }
        writer.join().unwrap();
    });
}

// ------------------------------ V2 flaws ------------------------------

/// F1: "clear R[i]" and "W = 0" are plain (relaxed) stores. A writer that sees `R[i] = 0`
/// has no happens-before edge with the reader's reads, so its write races with them.
/// (Under sequential consistency this scenario is safe: see `model_check.rs`.)
#[test]
#[should_panic(expected = "Causality violation")]
fn flaw_reader_and_writer_race_on_data() {
    model(3, || {
        let lock = Arc::new(SeLockV2::<u64, 2>::new(0));
        let l = lock.clone();
        let reader = thread::spawn(move || {
            let mut hook = NoOpSpinHook;
            l.shared_acquire(0, &mut hook);
            let _ = unsafe { l.read_unchecked(0, |v| *v) };
            l.shared_release(0);
        });
        let mut hook = NoOpSpinHook;
        lock.exclusive_acquire(1, &mut hook);
        unsafe { lock.write_unchecked(|v| *v += 1) };
        lock.exclusive_release(1);
        reader.join().unwrap();
    });
}

/// F1, other direction: "W = 0, leave queue" is relaxed, so a reader that then enters Read
/// is not ordered after the writer's write.
#[test]
#[should_panic(expected = "Causality violation")]
fn flaw_writer_then_reader_race_on_data() {
    model(3, || {
        let lock = Arc::new(SeLockV2::<u64, 2>::new(0));
        let l = lock.clone();
        let writer = thread::spawn(move || {
            let mut hook = NoOpSpinHook;
            l.exclusive_acquire(1, &mut hook);
            unsafe { l.write_unchecked(|v| *v = 1) };
            l.exclusive_release(1);
        });
        let mut hook = NoOpSpinHook;
        lock.shared_acquire(0, &mut hook);
        let _ = unsafe { lock.read_unchecked(0, |v| *v) };
        lock.shared_release(0);
        writer.join().unwrap();
    });
}

/// F1 again, between an upgrader and a writer: they never overlap (see
/// `upgrader_and_writer_are_never_both_exclusive`), but "clear U" / "clear R[i]" are relaxed,
/// so the writer's write is not ordered after the upgrader's write.
#[test]
#[should_panic(expected = "Causality violation")]
fn flaw_upgrader_and_writer_race_on_data() {
    model(3, || {
        let lock = Arc::new(SeLockV2::<u64, 2>::new(0));
        let l = lock.clone();
        let writer = thread::spawn(move || {
            let mut hook = NoOpSpinHook;
            l.exclusive_acquire(1, &mut hook);
            unsafe { l.write_unchecked(|v| *v += 1) };
            l.exclusive_release(1);
        });
        let mut hook = NoOpSpinHook;
        lock.shared_acquire(0, &mut hook);
        match lock.upgrade(0, &mut hook) {
            UpgradeOutcome::InPlace => {
                unsafe { lock.write_unchecked(|v| *v += 1) };
                lock.upgrade_release(0);
            }
            UpgradeOutcome::Queued => {
                unsafe { lock.write_unchecked(|v| *v += 1) };
                lock.exclusive_release(0);
            }
        }
        writer.join().unwrap();
    });
}

/// F2: no fence after winning `U`, plus the relaxed hand-over. A reader and an in-place
/// upgrader are safe under sequential consistency, but not under C11: the upgrader's `U`
/// exchange and its load of `R[x]` are not fenced, so both sides can miss each other.
/// Both changes are needed to remove it (ablation in `docs/v2_design_flaws.md`).
#[test]
#[should_panic(expected = "Causality violation")]
fn flaw_reader_and_upgrader_race_on_data() {
    model(3, || {
        let lock = Arc::new(SeLockV2::<u64, 2>::new(0));
        let l = lock.clone();
        let reader = thread::spawn(move || {
            let mut hook = NoOpSpinHook;
            l.shared_acquire(1, &mut hook);
            let _ = unsafe { l.read_unchecked(1, |v| *v) };
            l.shared_release(1);
        });
        let mut hook = NoOpSpinHook;
        lock.shared_acquire(0, &mut hook);
        if lock.try_upgrade(0, &mut hook) {
            unsafe { lock.write_unchecked(|v| *v += 1) };
            lock.upgrade_release(0);
        }
        reader.join().unwrap();
    });
}
