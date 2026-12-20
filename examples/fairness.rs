//! Fairness benchmark for `SeLockV2` (the diagram's open note: "we still need some rules for
//! fairness").
//!
//! Run:
//!   cargo run --release --example fairness
//!
//! Optional environment variables (defaults in brackets):
//!   SEL_THREADS      thread counts to test                 [2,3,4,8 capped at 2 x CPU count]
//!   SEL_DURATION_MS  run time per scenario/thread count    [1000]
//!
//! Scenarios:
//! 1. **Writer stream vs one reader.** All other threads write back to back. While a writer is
//!    waiting in the queue at release time, V2 keeps `W = 1` across the hand-off, so the reader
//!    can wait for the whole chain. Reports the reader's throughput and worst wait.
//! 2. **Reader stream vs one writer.** Writers are preferred (a head writer sets `W` and new
//!    readers back off), so the writer's wait stays bounded by the readers already inside.
//! 3. **Mixed 10 % writes.** Per-thread throughput fairness (Jain's index: 1.0 = equal shares).
//! 4. **Upgrade storm.** Every operation reads then upgrades: share of in-place wins and how
//!    evenly the wins are spread over cores.
//!
//! No data is accessed through `UnsafeCell` (V2 is not data-race free); critical sections are
//! short spins. When there are more threads than CPUs the spin hook yields every 64 spins, so
//! oversubscribed runs still make progress (on seL4 this hook services IPIs instead).

use se_lock_v2::{
    se_lock::{SeLockV2, UpgradeOutcome},
    sync::kernel_env::SpinWaitHook,
};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

const SLOTS: usize = 64;

struct Hook {
    spins: u64,
    yield_every: u64,
}
impl SpinWaitHook for Hook {
    #[inline(always)]
    fn on_spin(&mut self) {
        self.spins += 1;
        if self.yield_every != 0 && self.spins.is_multiple_of(self.yield_every) {
            thread::yield_now();
        }
    }
}

#[inline(always)]
fn hold() {
    for _ in 0..32 {
        core::hint::spin_loop();
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Role {
    Reader,
    Writer,
    Mixed,
    Upgrader,
}

#[derive(Default, Clone)]
struct Stats {
    ops: u64,
    in_place: u64,
    queued: u64,
    waits_ns: Vec<u64>,
}

fn worker(lock: &SeLockV2<(), SLOTS>, stop: &AtomicBool, core: usize, role: Role, yield_every: u64) -> Stats {
    let mut st = Stats::default();
    let mut hook = Hook { spins: 0, yield_every };
    let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ ((core as u64 + 1) * 0x1234_5678);
    while !stop.load(Relaxed) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let write = match role {
            Role::Writer => true,
            Role::Mixed => rng % 100 < 10,
            _ => false,
        };
        let t0 = Instant::now();
        if write {
            lock.exclusive_acquire(core, &mut hook);
            st.waits_ns.push(t0.elapsed().as_nanos() as u64);
            hold();
            lock.exclusive_release(core);
        } else {
            lock.shared_acquire(core, &mut hook);
            st.waits_ns.push(t0.elapsed().as_nanos() as u64);
            hold();
            if role == Role::Upgrader {
                match lock.upgrade(core, &mut hook) {
                    UpgradeOutcome::InPlace => {
                        st.in_place += 1;
                        hold();
                        lock.upgrade_release(core);
                    }
                    UpgradeOutcome::Queued => {
                        st.queued += 1;
                        hold(); // redo the lookup
                        hold();
                        lock.exclusive_release(core);
                    }
                }
            } else {
                lock.shared_release(core);
            }
        }
        st.ops += 1;
    }
    st
}

fn run(roles: &[Role], dur: Duration, ncpu: usize) -> Vec<Stats> {
    let lock = Arc::new(SeLockV2::<(), SLOTS>::new(()));
    let stop = Arc::new(AtomicBool::new(false));
    let bar = Arc::new(Barrier::new(roles.len() + 1));
    let yield_every = if roles.len() > ncpu { 64 } else { 0 };
    let hs: Vec<_> = roles
        .iter()
        .enumerate()
        .map(|(core, &role)| {
            let (l, s, b) = (lock.clone(), stop.clone(), bar.clone());
            thread::spawn(move || {
                b.wait();
                worker(&l, &s, core, role, yield_every)
            })
        })
        .collect();
    bar.wait();
    thread::sleep(dur);
    stop.store(true, Relaxed);
    hs.into_iter().map(|h| h.join().unwrap()).collect()
}

fn jain(xs: &[f64]) -> f64 {
    let s: f64 = xs.iter().sum();
    let s2: f64 = xs.iter().map(|x| x * x).sum();
    if s2 == 0.0 {
        return 0.0;
    }
    s * s / (xs.len() as f64 * s2)
}

fn pct(v: &mut [u64], p: f64) -> String {
    if v.is_empty() {
        return "-".into();
    }
    v.sort_unstable();
    fmt_ns(v[((v.len() - 1) as f64 * p).round() as usize])
}

fn fmt_ns(x: u64) -> String {
    if x >= 10_000_000 {
        format!("{:.1}ms", x as f64 / 1e6)
    } else if x >= 10_000 {
        format!("{:.1}us", x as f64 / 1e3)
    } else {
        format!("{x}ns")
    }
}

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() {
    let ncpu = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let threads: Vec<usize> = std::env::var("SEL_THREADS")
        .ok()
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).filter(|&t: &usize| (2..=SLOTS).contains(&t)).collect())
        .unwrap_or_else(|| [2usize, 3, 4, 8].into_iter().filter(|&t| t <= (2 * ncpu).max(3)).collect());
    let dur = Duration::from_millis(env("SEL_DURATION_MS", 1000));
    let secs = dur.as_secs_f64();
    println!("CPUs: {ncpu}  run: {dur:?} per row  (rows with more threads than CPUs yield while spinning)");

    println!("\n== 1. writer stream vs one reader (reader = core 0) ==");
    println!("{:>4} | {:>12} | {:>12} | {:>26} | {:>10}", "thr", "reader op/s", "writer op/s", "reader wait p50/p99/max", "reader %");
    for &t in &threads {
        let mut roles = vec![Role::Writer; t];
        roles[0] = Role::Reader;
        let mut st = run(&roles, dur, ncpu);
        let w: u64 = st[1..].iter().map(|s| s.ops).sum();
        let r = &mut st[0];
        let share = 100.0 * r.ops as f64 / (r.ops + w).max(1) as f64;
        let waits = format!("{} / {} / {}", pct(&mut r.waits_ns, 0.5), pct(&mut r.waits_ns, 0.99), pct(&mut r.waits_ns, 1.0));
        println!("{:>4} | {:>12.0} | {:>12.0} | {:>26} | {:>9.2}%", t, r.ops as f64 / secs, w as f64 / secs, waits, share);
    }

    println!("\n== 2. reader stream vs one writer (writer = core 0) ==");
    println!("{:>4} | {:>12} | {:>12} | {:>26}", "thr", "writer op/s", "reader op/s", "writer wait p50/p99/max");
    for &t in &threads {
        let mut roles = vec![Role::Reader; t];
        roles[0] = Role::Writer;
        let mut st = run(&roles, dur, ncpu);
        let r: u64 = st[1..].iter().map(|s| s.ops).sum();
        let w = &mut st[0];
        let waits = format!("{} / {} / {}", pct(&mut w.waits_ns, 0.5), pct(&mut w.waits_ns, 0.99), pct(&mut w.waits_ns, 1.0));
        println!("{:>4} | {:>12.0} | {:>12.0} | {:>26}", t, w.ops as f64 / secs, r as f64 / secs, waits);
    }

    println!("\n== 3. mixed, 10% writes: per-thread fairness ==");
    println!("{:>4} | {:>12} | {:>10} | {:>16} | {:>26}", "thr", "total op/s", "Jain index", "min/max thread", "acquire wait p50/p99/max");
    for &t in &threads {
        let st = run(&vec![Role::Mixed; t], dur, ncpu);
        let ops: Vec<f64> = st.iter().map(|s| s.ops as f64).collect();
        let (mn, mx) = ops.iter().fold((f64::MAX, 0f64), |(a, b), &x| (a.min(x), b.max(x)));
        let mut all: Vec<u64> = st.iter().flat_map(|s| s.waits_ns.iter().copied()).collect();
        let waits = format!("{} / {} / {}", pct(&mut all, 0.5), pct(&mut all, 0.99), pct(&mut all, 1.0));
        println!("{:>4} | {:>12.0} | {:>10.3} | {:>16} | {:>26}", t, ops.iter().sum::<f64>() / secs, jain(&ops), format!("{:.0}/{:.0}", mn, mx), waits);
    }

    println!("\n== 4. upgrade storm: in-place share and fairness of wins ==");
    println!("{:>4} | {:>12} | {:>10} | {:>14} | {:>14}", "thr", "upgrades/s", "in place %", "Jain (wins)", "Jain (ops)");
    for &t in &threads {
        let st = run(&vec![Role::Upgrader; t], dur, ncpu);
        let ip: u64 = st.iter().map(|s| s.in_place).sum();
        let q: u64 = st.iter().map(|s| s.queued).sum();
        let wins: Vec<f64> = st.iter().map(|s| s.in_place as f64).collect();
        let ops: Vec<f64> = st.iter().map(|s| s.ops as f64).collect();
        println!(
            "{:>4} | {:>12.0} | {:>9.1}% | {:>14.3} | {:>14.3}",
            t,
            (ip + q) as f64 / secs,
            100.0 * ip as f64 / (ip + q).max(1) as f64,
            jain(&wins),
            jain(&ops)
        );
    }

    println!("\nReading the results: in (1) a reader share far below 1/threads and a worst wait of");
    println!("many writer sections show the starvation V2 allows (W stays 1 across hand-offs).");
    println!("The model checker proves the unbounded case: tests/model_check.rs, flaw_reader_starved_*.");
}
