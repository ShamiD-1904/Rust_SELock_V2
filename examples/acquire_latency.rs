//! Acquire-latency benchmark for `SeLockV2`.
//!
//! Measures how long readers and writers wait to *acquire* the lock as the thread count grows,
//! and whether the in-place upgrade path is a bottleneck compared with simply dropping the read
//! lock and taking the write lock.
//!
//! Run:
//!   cargo run --release --example acquire_latency
//!
//! Optional environment variables (defaults in brackets):
//!   SEL_THREADS      thread counts to test           [1,2,4,8,12,16 capped at CPU count]
//!   SEL_DURATION_MS  run time per scenario/thread count [1000]
//!   SEL_HOLD_NS      time a lock is held                [100]
//!   SEL_THINK_NS     time between operations            [200]
//!   SEL_WRITE_PCT    % of ops that are writes (mixed)   [10]
//!   SEL_UPGRADE_PCT  % of reads that need to write      [10]
//!
//! Design notes:
//! * Timing uses the CPU cycle counter (x86_64 TSC, aarch64 CNTVCT), not `Instant::now()`, so a
//!   slow clocksource such as HPET does not swamp the result. Only the acquire call is timed.
//! * Threads are pinned to CPUs (Linux) so each lock "core" maps to one CPU.
//! * No data is read or written through `UnsafeCell`; overlaps are counted with atomics instead,
//!   so flawed interleavings are reported as violations rather than executed as undefined behaviour.
//! * The median cost of reading the counter twice is measured at start-up and subtracted.
//! * On a Raspberry Pi 4 the aarch64 counter runs at 54 MHz (about 18.5 ns per tick), so
//!   single-sample percentiles are quantised to that step there.

use se_lock_v2::{se_lock::SeLockV2, sync::kernel_env::SpinWaitHook};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

const SLOTS: usize = 64;

// ---------- cycle counter ----------
#[inline(always)]
fn ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_lfence();
        let t = core::arch::x86_64::_rdtsc();
        core::arch::x86_64::_mm_lfence();
        t
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let t: u64;
        core::arch::asm!("isb", "mrs {t}, cntvct_el0", t = out(reg) t, options(nostack));
        t
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        use std::sync::OnceLock;
        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_nanos() as u64
    }
}

fn calibrate() -> f64 {
    let (t0, i0) = (ticks(), Instant::now());
    std::thread::sleep(Duration::from_millis(200));
    let (t1, i1) = (ticks(), Instant::now());
    (i1 - i0).as_nanos() as f64 / (t1 - t0) as f64 // ns per tick
}

#[inline(always)]
fn spin_for(n: u64) {
    if n == 0 { return; }
    let end = ticks() + n;
    while ticks() < end { core::hint::spin_loop(); }
}

// ---------- helpers ----------
#[cfg(target_os = "linux")]
fn pin(cpu: usize) {
    extern "C" { fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32; }
    let mut mask = [0u64; 16];
    mask[(cpu / 64) % 16] |= 1 << (cpu % 64);
    unsafe { sched_setaffinity(0, core::mem::size_of_val(&mask), mask.as_ptr()); }
}
#[cfg(not(target_os = "linux"))]
fn pin(_cpu: usize) {}

struct Rng(u64);
impl Rng {
    fn pct(&mut self, p: u32) -> bool {
        self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17;
        (self.0 % 100) < p as u64
    }
}

#[derive(Default)]
struct Spins(u64);
impl SpinWaitHook for Spins { fn on_spin(&mut self) { self.0 += 1; } }

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

// ---------- per-thread results ----------
#[derive(Default)]
struct Stats {
    r_acq: Vec<u64>,      // shared_acquire
    w_acq: Vec<u64>,      // exclusive_acquire (pure writers / mixed writers)
    up_win: Vec<u64>,     // try_upgrade that returned true
    up_lose: Vec<u64>,    // try_upgrade that returned false
    to_write: Vec<u64>,   // "I need to write" -> "I hold write access" (upgrade scenarios)
    ops: u64,
    spins: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum Scenario { Read, Write, Mixed, UpgradeInPlace, DropAndReacquire }

impl Scenario {
    fn name(self) -> &'static str {
        match self {
            Scenario::Read => "pure readers",
            Scenario::Write => "pure writers",
            Scenario::Mixed => "mixed read/write",
            Scenario::UpgradeInPlace => "read, then in-place upgrade",
            Scenario::DropAndReacquire => "read, then drop + exclusive (baseline)",
        }
    }
}

struct Shared {
    lock: SeLockV2<(), SLOTS>,
    stop: AtomicBool,
    readers_in: AtomicUsize,
    writers_in: AtomicUsize,
    violations: AtomicU64,
}

impl Shared {
    #[inline(always)]
    fn write_section(&self, hold: u64, self_is_reader: bool) {
        if self.writers_in.fetch_add(1, SeqCst) > 0 { self.violations.fetch_add(1, Relaxed); }
        let own = self_is_reader as usize;
        if self.readers_in.load(SeqCst) > own { self.violations.fetch_add(1, Relaxed); }
        spin_for(hold);
        self.writers_in.fetch_sub(1, SeqCst);
    }
}

fn worker(sh: &Shared, core: usize, sc: Scenario, hold: u64, think: u64, wpct: u32, upct: u32) -> Stats {
    let mut st = Stats::default();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ ((core as u64 + 1) * 0x1234_5678));
    let mut hk = Spins::default();
    while !sh.stop.load(Relaxed) {
        let write = match sc {
            Scenario::Read => false,
            Scenario::Write => true,
            Scenario::Mixed => rng.pct(wpct),
            _ => false,
        };
        if write {
            let t0 = ticks();
            sh.lock.exclusive_acquire(core, &mut hk);
            st.w_acq.push(ticks() - t0);
            sh.write_section(hold, false);
            sh.lock.exclusive_release(core);
        } else {
            let t0 = ticks();
            sh.lock.shared_acquire(core, &mut hk);
            st.r_acq.push(ticks() - t0);
            // the read part (e.g. the capability lookup)
            sh.readers_in.fetch_add(1, SeqCst);
            if sh.writers_in.load(SeqCst) > 0 { sh.violations.fetch_add(1, Relaxed); }
            spin_for(hold);
            let needs_write = matches!(sc, Scenario::UpgradeInPlace | Scenario::DropAndReacquire) && rng.pct(upct);
            if !needs_write {
                sh.readers_in.fetch_sub(1, SeqCst);
                sh.lock.shared_release(core);
            } else if sc == Scenario::UpgradeInPlace {
                // The read part is over: stop counting this core as a reader before the upgrade.
                // (Counting it until after try_upgrade made a loser look like a reader to the
                // winner for a moment after its R[i] was already cleared: a false violation.)
                sh.readers_in.fetch_sub(1, SeqCst);
                let t0 = ticks();
                let won = sh.lock.try_upgrade(core, &mut hk);
                let t1 = ticks();
                if won {
                    st.up_win.push(t1 - t0);
                    st.to_write.push(t1 - t0);
                    sh.write_section(hold, false);
                    sh.lock.upgrade_release(core);
                } else {
                    st.up_lose.push(t1 - t0);
                    sh.lock.exclusive_acquire(core, &mut hk);
                    st.to_write.push(ticks() - t0);
                    spin_for(hold); // loser must redo the lookup
                    sh.write_section(hold, false);
                    sh.lock.exclusive_release(core);
                }
            } else {
                let t0 = ticks();
                sh.readers_in.fetch_sub(1, SeqCst);
                sh.lock.shared_release(core);
                sh.lock.exclusive_acquire(core, &mut hk);
                st.to_write.push(ticks() - t0);
                spin_for(hold); // redo the lookup, same as an upgrade loser
                sh.write_section(hold, false);
                sh.lock.exclusive_release(core);
            }
        }
        st.ops += 1;
        spin_for(think);
    }
    st.spins = hk.0;
    st
}

fn timer_overhead() -> u64 {
    let mut v: Vec<u64> = (0..10_001).map(|_| { let a = ticks(); ticks() - a }).collect();
    v.sort_unstable();
    v[v.len() / 2]
}

static OVERHEAD: AtomicU64 = AtomicU64::new(0);

fn pctl(v: &mut [u64], p: f64, ns: f64) -> String {
    if v.is_empty() { return "-".into(); }
    v.sort_unstable();
    let raw = v[((v.len() - 1) as f64 * p).round() as usize];
    let x = raw.saturating_sub(OVERHEAD.load(Relaxed)) as f64 * ns;
    if x >= 10_000.0 { format!("{:.1}us", x / 1000.0) } else { format!("{:.0}ns", x) }
}

fn main() {
    let ncpu = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(SLOTS);
    let default_threads: Vec<usize> = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64].into_iter().filter(|&t| t <= ncpu).collect();
    let threads: Vec<usize> = std::env::var("SEL_THREADS").ok()
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).filter(|&t: &usize| t >= 1 && t <= SLOTS).collect())
        .unwrap_or(default_threads);
    let dur = Duration::from_millis(env("SEL_DURATION_MS", 1000));
    let ns = calibrate();
    OVERHEAD.store(timer_overhead(), Relaxed);
    let hold = (env::<f64>("SEL_HOLD_NS", 100.0) / ns) as u64;
    let think = (env::<f64>("SEL_THINK_NS", 200.0) / ns) as u64;
    let wpct: u32 = env("SEL_WRITE_PCT", 10);
    let upct: u32 = env("SEL_UPGRADE_PCT", 10);

    println!("Timer overhead {:.1} ns is subtracted from every sample.", OVERHEAD.load(Relaxed) as f64 * ns);
    println!("CPUs: {ncpu}  timer: {:.3} ns/tick  hold: {} ns  think: {} ns  write%: {wpct}  upgrade%: {upct}  run: {:?} each",
        ns, (hold as f64 * ns) as u64, (think as f64 * ns) as u64, dur);

    for sc in [Scenario::Read, Scenario::Write, Scenario::Mixed, Scenario::UpgradeInPlace, Scenario::DropAndReacquire] {
        println!("\n== {} ==", sc.name());
        match sc {
            Scenario::UpgradeInPlace | Scenario::DropAndReacquire => println!(
                "{:>4} | {:>9} | {:>24} | {:>24} | {:>7} | {:>18} | {:>8} | {}",
                "thr", "Mops/s", "reader acquire p50/p99/p99.9", "time to write p50/p99/p99.9",
                "win %", "try_upgrade win/lose p50", "spins/op", "violations"),
            _ => println!(
                "{:>4} | {:>9} | {:>24} | {:>24} | {:>8} | {}",
                "thr", "Mops/s", "reader acquire p50/p99/p99.9", "writer acquire p50/p99/p99.9", "spins/op", "violations"),
        }
        for &t in &threads {
            let sh = Arc::new(Shared {
                lock: SeLockV2::new(()), stop: AtomicBool::new(false),
                readers_in: AtomicUsize::new(0), writers_in: AtomicUsize::new(0), violations: AtomicU64::new(0),
            });
            let bar = Arc::new(Barrier::new(t + 1));
            let hs: Vec<_> = (0..t).map(|c| {
                let (sh, bar) = (sh.clone(), bar.clone());
                std::thread::spawn(move || { pin(c % ncpu); bar.wait(); worker(&sh, c, sc, hold, think, wpct, upct) })
            }).collect();
            bar.wait();
            std::thread::sleep(dur);
            sh.stop.store(true, Relaxed);
            let mut all = Stats::default();
            for h in hs {
                let s = h.join().unwrap();
                all.r_acq.extend(s.r_acq); all.w_acq.extend(s.w_acq);
                all.up_win.extend(s.up_win); all.up_lose.extend(s.up_lose); all.to_write.extend(s.to_write);
                all.ops += s.ops; all.spins += s.spins;
            }
            let mops = all.ops as f64 / dur.as_micros() as f64;
            let r = format!("{} / {} / {}", pctl(&mut all.r_acq, 0.5, ns), pctl(&mut all.r_acq, 0.99, ns), pctl(&mut all.r_acq, 0.999, ns));
            let spins = all.spins as f64 / all.ops.max(1) as f64;
            let viol = sh.violations.load(Relaxed);
            match sc {
                Scenario::UpgradeInPlace | Scenario::DropAndReacquire => {
                    let tw = format!("{} / {} / {}", pctl(&mut all.to_write, 0.5, ns), pctl(&mut all.to_write, 0.99, ns), pctl(&mut all.to_write, 0.999, ns));
                    let (nw, nl) = (all.up_win.len(), all.up_lose.len());
                    let win = if nw + nl > 0 { format!("{:.0}", 100.0 * nw as f64 / (nw + nl) as f64) } else { "-".into() };
                    let wl = if sc == Scenario::UpgradeInPlace {
                        format!("{} / {}", pctl(&mut all.up_win, 0.5, ns), pctl(&mut all.up_lose, 0.5, ns))
                    } else { "-".into() };
                    println!("{:>4} | {:>9.2} | {:>24} | {:>24} | {:>7} | {:>18} | {:>8.2} | {}", t, mops, r, tw, win, wl, spins, viol);
                }
                _ => {
                    let w = format!("{} / {} / {}", pctl(&mut all.w_acq, 0.5, ns), pctl(&mut all.w_acq, 0.99, ns), pctl(&mut all.w_acq, 0.999, ns));
                    println!("{:>4} | {:>9.2} | {:>24} | {:>24} | {:>8.2} | {}", t, mops, r, w, spins, viol);
                }
            }
        }
    }
    println!("\nHow to read the upgrade results: compare 'time to write' between the two upgrade tables.");
    println!("If in-place is not faster than drop + exclusive at your thread counts, or its spins/op and");
    println!("reader latency are higher, the in-place upgrade path is a bottleneck rather than a shortcut.");
}
