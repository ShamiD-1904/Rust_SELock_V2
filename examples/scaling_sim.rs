//! Multi-core scaling and bottleneck latency benchmark for `SeLockV2`.
//!
//! Part A (single thread): struct size and L1 footprint, and the uncontended cost of a read,
//! a write (O(N) scan of the packed `R[]` array) and an in-place upgrade, for N = 1..64.
//! Part B (real threads): tail latency of pure readers, 1 writer + readers, and an upgrade
//! storm. Part B times flag-only critical sections because V2 is not data-race free.
//!
//! Run with:
//! `cargo run --release --example scaling_sim`

use se_lock_v2::{
    se_lock::SeLockV2,
    sync::kernel_env::{NoOpSpinHook, SpinWaitHook},
};
use std::{
    hint::black_box,
    mem::size_of,
    sync::{Arc, Barrier},
    thread,
    time::Instant,
};

const L1D_CACHE_BYTES: f64 = 32.0 * 1024.0;
const STRUCTURAL_ITERS: u64 = 200_000;
const CONTENTION_ITERS: usize = 20_000;

/// Spin hook that records total spin-wait / IPI poll iterations.
#[derive(Default)]
struct CountingSpinHook {
    spins: u64,
}

impl SpinWaitHook for CountingSpinHook {
    #[inline(always)]
    fn on_spin(&mut self) {
        self.spins += 1;
    }
}

fn measure_structural_scaling<const N: usize>() {
    let lock = SeLockV2::<u64, N>::new(0);
    let mut hook = NoOpSpinHook;

    let bytes = size_of::<SeLockV2<u64, N>>();
    let l1_pct = (bytes as f64 / L1D_CACHE_BYTES) * 100.0;

    // 1. Shared reader acquire + read + release (expected O(1))
    let t_read = Instant::now();
    for _ in 0..STRUCTURAL_ITERS {
        lock.shared_acquire(0, &mut hook);
        let v = unsafe { lock.read_unchecked(0, |x| *x) };
        black_box(v);
        lock.shared_release(0);
    }
    let read_ns = t_read.elapsed().as_nanos() as f64 / STRUCTURAL_ITERS as f64;

    // 2. Exclusive writer acquire (O(N) reader scan) + write + release
    let t_write = Instant::now();
    for _ in 0..STRUCTURAL_ITERS {
        lock.exclusive_acquire(0, &mut hook);
        unsafe {
            lock.write_unchecked(|x| *x = x.wrapping_add(1));
        }
        lock.exclusive_release(0);
    }
    let write_ns = t_write.elapsed().as_nanos() as f64 / STRUCTURAL_ITERS as f64;

    // 3. In-place upgrade acquire (u_flag swap + O(N) reader scan) + release
    let t_upg = Instant::now();
    for _ in 0..STRUCTURAL_ITERS {
        lock.shared_acquire(0, &mut hook);
        if lock.try_upgrade(0, &mut hook) {
            unsafe {
                lock.write_unchecked(|x| *x = x.wrapping_add(1));
            }
            lock.upgrade_release(0);
        }
    }
    let upg_ns = t_upg.elapsed().as_nanos() as f64 / STRUCTURAL_ITERS as f64;

    println!(
        "{:>5} | {:>7} B ({:>5.1}%) | {:>11.2} ns | {:>12.2} ns | {:>12.2} ns",
        N, bytes, l1_pct, read_ns, write_ns, upg_ns
    );
}

fn percentile(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * pct).round() as usize;
    sorted[idx]
}

/// Stand-in for a short critical section (no access to the protected value).
#[inline(always)]
fn critical_section() {
    for i in 0..16u32 {
        black_box(i);
        core::hint::spin_loop();
    }
}

fn run_contention_workload(threads: usize, mode: &str) {
    // Flags only: V2's relaxed hand-over is not data-race free on weakly ordered CPUs (F1, F2),
    // so touching the protected value from several threads here would be undefined behaviour.
    let lock = Arc::new(SeLockV2::<(), 64>::new(()));
    let barrier = Arc::new(Barrier::new(threads));

    let mut handles = Vec::with_capacity(threads);
    for core in 0..threads {
        let lock_ref = Arc::clone(&lock);
        let barrier_ref = Arc::clone(&barrier);
        let mode_str = mode.to_string();

        handles.push(thread::spawn(move || {
            let mut hook = CountingSpinHook::default();
            let mut samples_ns = Vec::with_capacity(CONTENTION_ITERS);
            barrier_ref.wait();

            for _ in 0..CONTENTION_ITERS {
                let t0 = Instant::now();
                match mode_str.as_str() {
                    "pure_readers" => {
                        lock_ref.shared_acquire(core, &mut hook);
                        critical_section();
                        lock_ref.shared_release(core);
                    }
                    "mixed_rw" => {
                        if core == 0 {
                            lock_ref.exclusive_acquire(core, &mut hook);
                            critical_section();
                            lock_ref.exclusive_release(core);
                        } else {
                            lock_ref.shared_acquire(core, &mut hook);
                            critical_section();
                            lock_ref.shared_release(core);
                        }
                    }
                    "upgrade_storm" => {
                        lock_ref.shared_acquire(core, &mut hook);
                        if lock_ref.try_upgrade(core, &mut hook) {
                            critical_section();
                            lock_ref.upgrade_release(core);
                        } else {
                            lock_ref.exclusive_acquire(core, &mut hook);
                            critical_section();
                            lock_ref.exclusive_release(core);
                        }
                    }
                    _ => unreachable!(),
                }
                samples_ns.push(t0.elapsed().as_nanos() as u64);
            }

            (samples_ns, hook.spins)
        }));
    }

    let mut all_samples = Vec::with_capacity(threads * CONTENTION_ITERS);
    let mut total_spins = 0u64;
    for h in handles {
        let (mut s, spins) = h.join().unwrap();
        all_samples.append(&mut s);
        total_spins += spins;
    }

    all_samples.sort_unstable();
    let p50 = percentile(&all_samples, 0.50);
    let p95 = percentile(&all_samples, 0.95);
    let p99 = percentile(&all_samples, 0.99);
    let avg_spins = total_spins as f64 / all_samples.len() as f64;

    println!(
        "{:<15} | {:>7} | {:>7} ns | {:>7} ns | {:>8} ns | {:>10.2}",
        mode, threads, p50, p95, p99, avg_spins
    );
}

fn main() {
    println!("=== Part A: Structural O(N) Array-Scan & Cache Footprint (N = 1..64) ===");
    println!(
        "{:>5} | {:>17} | {:>14} | {:>15} | {:>15}",
        "Cores", "Struct Size (L1%)", "Shared Acq/Rel", "Excl O(N) Scan", "Upg O(N) Scan"
    );
    println!("{}", "-".repeat(78));

    measure_structural_scaling::<1>();
    measure_structural_scaling::<2>();
    measure_structural_scaling::<4>();
    measure_structural_scaling::<8>();
    measure_structural_scaling::<16>();
    measure_structural_scaling::<32>();
    measure_structural_scaling::<40>();
    measure_structural_scaling::<64>();

    let hw_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let max_test_threads = hw_threads.min(8);

    println!("\n=== Part B: Concurrent Contention Tail Latency on 64-Slot Lock ===");
    println!(
        "{:<15} | {:>7} | {:>10} | {:>10} | {:>11} | {:>10}",
        "Workload", "Threads", "p50", "p95", "p99", "Spins/Op"
    );
    println!("{}", "-".repeat(78));

    for &t in &[1usize, 2, 4, 8] {
        if t <= max_test_threads {
            run_contention_workload(t, "pure_readers");
            run_contention_workload(t, "mixed_rw");
            run_contention_workload(t, "upgrade_storm");
            println!("{}", "-".repeat(78));
        }
    }
}
