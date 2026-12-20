//! Host stress and seL4-requirement tests on real threads.
//!
//! Run with:
//! `cargo test --release --test stress -- --nocapture`
//! and the report-only hunter with
//! `cargo test --release --test stress -- --ignored --nocapture`
//!
//! Real hardware explores far fewer interleavings than the model checker or Loom, and x86 is
//! TSO, so the weak-memory flaws do not show up here. These tests check what must hold on any
//! machine (exact write counts, shared reading, no upgrader/writer overlap, IPI servicing in
//! every wait loop).

#![cfg(not(loom))]

use se_lock_v2::{
    se_lock::{SeLockV2, UpgradeOutcome},
    sync::kernel_env::{NoOpSpinHook, SpinWaitHook},
};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

/// A spin hook standing in for seL4's `ipi_handle_call`: counts every serviced spin.
struct IpiCounter(Arc<AtomicUsize>);
impl SpinWaitHook for IpiCounter {
    fn on_spin(&mut self) {
        self.0.fetch_add(1, Relaxed);
        thread::yield_now();
    }
}

fn wait_until(what: &str, cond: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting for: {what}");
        thread::yield_now();
    }
}

fn threads() -> usize {
    thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(2, 8)
}

// ------------------------------ correctness on real threads ------------------------------

#[test]
fn writers_only_write_count_is_exact() {
    const N: usize = 8;
    const OPS: u64 = 20_000;
    let t = threads();
    let lock = Arc::new(SeLockV2::<u64, N>::new(0));
    let bar = Arc::new(Barrier::new(t));
    let hs: Vec<_> = (0..t)
        .map(|core| {
            let (l, b) = (Arc::clone(&lock), Arc::clone(&bar));
            thread::spawn(move || {
                let mut hook = NoOpSpinHook;
                b.wait();
                for _ in 0..OPS {
                    l.exclusive_acquire(core, &mut hook);
                    unsafe { l.write_unchecked(|v| *v += 1) };
                    l.exclusive_release(core);
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    let mut hook = NoOpSpinHook;
    lock.exclusive_acquire(0, &mut hook);
    assert_eq!(unsafe { lock.write_unchecked(|v| *v) }, t as u64 * OPS);
    lock.exclusive_release(0);
}

#[test]
fn all_cores_can_be_in_read_together() {
    const N: usize = 8;
    let t = threads();
    let lock = Arc::new(SeLockV2::<u64, N>::new(9));
    let inside = Arc::new(AtomicUsize::new(0));
    let max_inside = Arc::new(AtomicUsize::new(0));
    let bar = Arc::new(Barrier::new(t));
    let hs: Vec<_> = (0..t)
        .map(|core| {
            let (l, i, m, b) = (Arc::clone(&lock), Arc::clone(&inside), Arc::clone(&max_inside), Arc::clone(&bar));
            thread::spawn(move || {
                let mut hook = NoOpSpinHook;
                l.shared_acquire(core, &mut hook);
                let now = i.fetch_add(1, SeqCst) + 1;
                m.fetch_max(now, SeqCst);
                b.wait(); // every core is in Read here
                assert_eq!(unsafe { l.read_unchecked(core, |v| *v) }, 9);
                i.fetch_sub(1, SeqCst);
                l.shared_release(core);
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    assert_eq!(max_inside.load(SeqCst), t);
}

/// Without upgrades, V2's reader/writer protocol is sound under sequential consistency
/// (`model_check.rs`). On this host no overlap may be seen, and the write count is exact.
#[test]
fn readers_and_writers_without_upgrades_never_overlap_here() {
    const N: usize = 8;
    let t = threads();
    let lock = Arc::new(SeLockV2::<(), N>::new(()));
    let (readers_in, writers_in) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let violations = Arc::new(AtomicU64::new(0));
    let writes = Arc::new(AtomicU64::new(0));
    let bar = Arc::new(Barrier::new(t));
    let hs: Vec<_> = (0..t)
        .map(|core| {
            let (l, ri, wi, v, w, b) = (
                Arc::clone(&lock),
                Arc::clone(&readers_in),
                Arc::clone(&writers_in),
                Arc::clone(&violations),
                Arc::clone(&writes),
                Arc::clone(&bar),
            );
            thread::spawn(move || {
                let mut hook = NoOpSpinHook;
                b.wait();
                for k in 0..20_000u32 {
                    if (k as usize + core).is_multiple_of(8) {
                        l.exclusive_acquire(core, &mut hook);
                        if wi.fetch_add(1, SeqCst) != 0 || ri.load(SeqCst) != 0 {
                            v.fetch_add(1, Relaxed);
                        }
                        w.fetch_add(1, Relaxed);
                        wi.fetch_sub(1, SeqCst);
                        l.exclusive_release(core);
                    } else {
                        l.shared_acquire(core, &mut hook);
                        ri.fetch_add(1, SeqCst);
                        if wi.load(SeqCst) != 0 {
                            v.fetch_add(1, Relaxed);
                        }
                        ri.fetch_sub(1, SeqCst);
                        l.shared_release(core);
                    }
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    println!("reader/writer mix: {} writes, {} overlaps", writes.load(Relaxed), violations.load(Relaxed));
    assert_eq!(violations.load(Relaxed), 0);
}

/// Every upgrade ends as exactly one of InPlace or Queued, the lock returns to idle, and the
/// number of exclusive sections equals the number of upgrades.
#[test]
fn upgrade_storm_completes_and_returns_to_idle() {
    const N: usize = 8;
    let t = threads();
    let lock = Arc::new(SeLockV2::<(), N>::new(()));
    let (in_place, queued) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    let bar = Arc::new(Barrier::new(t));
    let hs: Vec<_> = (0..t)
        .map(|core| {
            let (l, ip, q, b) = (Arc::clone(&lock), Arc::clone(&in_place), Arc::clone(&queued), Arc::clone(&bar));
            thread::spawn(move || {
                let mut hook = NoOpSpinHook;
                b.wait();
                for _ in 0..10_000 {
                    l.shared_acquire(core, &mut hook);
                    match l.upgrade(core, &mut hook) {
                        UpgradeOutcome::InPlace => {
                            ip.fetch_add(1, Relaxed);
                            l.upgrade_release(core);
                        }
                        UpgradeOutcome::Queued => {
                            q.fetch_add(1, Relaxed);
                            l.exclusive_release(core);
                        }
                    }
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    let (ip, q) = (in_place.load(Relaxed), queued.load(Relaxed));
    println!("upgrade storm: {ip} in place, {q} queued (redo lookup)");
    assert_eq!(ip + q, t as u64 * 10_000);
    assert!(!lock.is_writer_active() && !lock.is_upgrade_active());
    for c in 0..N {
        assert!(!lock.is_reader_active(c));
    }
}

// ------------------------------ seL4: every wait loop services IPIs ------------------------------

/// seL4 kernel rule: a core spinning with interrupts off must keep handling remote-call IPIs
/// (`clh_lock_acquire_slowpath` calls `ipi_handle_call`). Each of the five V2 wait loops is
/// blocked here on purpose; the test passes only if the blocked core keeps calling the hook.
#[test]
fn every_wait_loop_services_ipis() {
    let mut hook = NoOpSpinHook;

    // 1. Back off: a reader waits for W = 0.
    {
        let lock = Arc::new(SeLockV2::<(), 2>::new(()));
        lock.exclusive_acquire(1, &mut hook);
        let ipis = Arc::new(AtomicUsize::new(0));
        let (l, n) = (Arc::clone(&lock), Arc::clone(&ipis));
        let h = thread::spawn(move || {
            l.shared_acquire(0, &mut IpiCounter(n));
            l.shared_release(0);
        });
        wait_until("back-off spin services IPIs", || ipis.load(Relaxed) > 100);
        lock.exclusive_release(1);
        h.join().unwrap();
    }
    // 2. Queued: a writer spins on its predecessor.
    {
        let lock = Arc::new(SeLockV2::<(), 2>::new(()));
        lock.exclusive_acquire(1, &mut hook);
        let ipis = Arc::new(AtomicUsize::new(0));
        let (l, n) = (Arc::clone(&lock), Arc::clone(&ipis));
        let h = thread::spawn(move || {
            l.exclusive_acquire(0, &mut IpiCounter(n));
            l.exclusive_release(0);
        });
        wait_until("queue spin services IPIs", || ipis.load(Relaxed) > 100);
        lock.exclusive_release(1);
        h.join().unwrap();
    }
    // 3. Head: a writer waits for U = 0.
    {
        let lock = Arc::new(SeLockV2::<(), 2>::new(()));
        lock.shared_acquire(1, &mut hook);
        assert!(lock.try_upgrade(1, &mut hook));
        let ipis = Arc::new(AtomicUsize::new(0));
        let (l, n) = (Arc::clone(&lock), Arc::clone(&ipis));
        let h = thread::spawn(move || {
            l.exclusive_acquire(0, &mut IpiCounter(n));
            l.exclusive_release(0);
        });
        wait_until("U = 0 spin services IPIs", || ipis.load(Relaxed) > 100);
        lock.upgrade_release(1);
        h.join().unwrap();
    }
    // 4. Scan: a writer waits for a reader.
    {
        let lock = Arc::new(SeLockV2::<(), 2>::new(()));
        lock.shared_acquire(1, &mut hook);
        let ipis = Arc::new(AtomicUsize::new(0));
        let (l, n) = (Arc::clone(&lock), Arc::clone(&ipis));
        let h = thread::spawn(move || {
            l.exclusive_acquire(0, &mut IpiCounter(n));
            l.exclusive_release(0);
        });
        wait_until("scan spin services IPIs", || ipis.load(Relaxed) > 100);
        lock.shared_release(1);
        h.join().unwrap();
    }
    // 5. Wait (U = 1): an upgrader waits for another reader.
    {
        let lock = Arc::new(SeLockV2::<(), 2>::new(()));
        lock.shared_acquire(1, &mut hook);
        let ipis = Arc::new(AtomicUsize::new(0));
        let (l, n) = (Arc::clone(&lock), Arc::clone(&ipis));
        let h = thread::spawn(move || {
            let mut c = IpiCounter(n);
            l.shared_acquire(0, &mut c);
            assert!(l.try_upgrade(0, &mut c));
            l.upgrade_release(0);
        });
        wait_until("upgrade wait services IPIs", || ipis.load(Relaxed) > 100);
        lock.shared_release(1);
        h.join().unwrap();
    }
}

/// seL4 kernel rule: lock state lives in a fixed, statically sized object (no allocation),
/// one reader slot per core, sized for up to 64 cores.
#[test]
fn lock_is_a_fixed_size_object() {
    use core::mem::size_of;
    println!(
        "size_of SeLockV2<(), N>: N=4 -> {} B, N=8 -> {} B, N=64 -> {} B",
        size_of::<SeLockV2<(), 4>>(),
        size_of::<SeLockV2<(), 8>>(),
        size_of::<SeLockV2<(), 64>>()
    );
    // CLH: tail + dummy + N nodes + N my_node + N pred_node, each on its own 64 B line.
    assert_eq!(size_of::<SeLockV2<(), 64>>() % 64, 0);
    assert!(size_of::<SeLockV2<(), 64>>() <= 64 * (3 * 64 + 4));
}

// ------------------------------ upgrades vs writers on real threads ------------------------------

/// The racy "W = 0; win U" check is harmless because the winner keeps `R[i] = 1`: an even
/// core writes, an odd core reads and upgrades, and an atomic witness counts cores inside
/// exclusive sections. No overlap may be seen (2 s run).
#[test]
fn upgrades_and_writers_never_overlap_here() {
    let (ops, overlaps) = overlap_run(Duration::from_secs(2), true);
    println!("upgrader vs writer: {ops} exclusive sections, {overlaps} overlaps");
    assert_eq!(overlaps, 0, "an upgrader and a writer were inside together");
}

/// Same workload for longer, report only (for runs on the Pi 4).
#[test]
#[ignore = "report-only; run with --ignored --nocapture"]
fn hunt_upgrade_writer_overlap() {
    let t = threads();
    let (ops, overlaps) = overlap_run(Duration::from_secs(10), false);
    println!("upgrader vs writer ({t} threads, 10 s): {ops} exclusive sections, {overlaps} overlaps");
}

fn overlap_run(limit: Duration, stop_at_first: bool) -> (u64, u64) {
    const N: usize = 8;
    let t = threads();
    let lock = Arc::new(SeLockV2::<(), N>::new(()));
    let inside = Arc::new(AtomicUsize::new(0));
    let overlaps = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let ops = Arc::new(AtomicU64::new(0));
    let hs: Vec<_> = (0..t)
        .map(|core| {
            let (l, i, o, s, n) = (Arc::clone(&lock), Arc::clone(&inside), Arc::clone(&overlaps), Arc::clone(&stop), Arc::clone(&ops));
            thread::spawn(move || {
                let mut hook = NoOpSpinHook;
                let section = |i: &AtomicUsize, o: &AtomicU64| {
                    if i.fetch_add(1, SeqCst) != 0 {
                        o.fetch_add(1, Relaxed);
                    }
                    for _ in 0..50 {
                        core::hint::spin_loop();
                    }
                    i.fetch_sub(1, SeqCst);
                };
                while !s.load(Relaxed) {
                    if core % 2 == 0 {
                        l.exclusive_acquire(core, &mut hook);
                        section(&i, &o);
                        l.exclusive_release(core);
                    } else {
                        l.shared_acquire(core, &mut hook);
                        match l.upgrade(core, &mut hook) {
                            UpgradeOutcome::InPlace => {
                                section(&i, &o);
                                l.upgrade_release(core);
                            }
                            UpgradeOutcome::Queued => {
                                section(&i, &o);
                                l.exclusive_release(core);
                            }
                        }
                    }
                    n.fetch_add(1, Relaxed);
                }
            })
        })
        .collect();
    let deadline = Instant::now() + limit;
    while Instant::now() < deadline && !(stop_at_first && overlaps.load(Relaxed) > 0) {
        thread::sleep(Duration::from_millis(1));
    }
    stop.store(true, Relaxed);
    for h in hs {
        h.join().unwrap();
    }
    (ops.load(Relaxed), overlaps.load(Relaxed))
}
