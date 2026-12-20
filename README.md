# SE_Lock v2

`#![no_std]` implementation and evaluation of the **Version 2** per-processor Shared-Exclusive
(SE) lock for multicore **seL4** on Armv8 (Raspberry Pi 4B / Cortex-A72) and QEMU.

V2 uses one reader flag `R[i]` per core, two separate global flags `W` (head writer) and `U`
(in-place upgrader), and a FIFO CLH queue for writers.

## Repository Structure

- `src/sync/atomic.rs`: conditional `core::sync::atomic` / `loom::sync::atomic` primitives and `dekker_fence()` (`SeqCst` / `DMB ISH`), the diagram's "+ fence".
- `src/sync/cache.rs`: 64-byte L1 cache-line alignment wrapper (`CachePadded<T>`).
- `src/sync/kernel_env.rs`: zero-cost `SpinWaitHook` trait for servicing Inter-Processor Interrupts (IPIs) in every spin.
- `src/se_lock/queue.rs`: cache-isolated FIFO CLH queue ("spin on predecessor", "hand off") with the "successor waiting?" check.
- `src/se_lock/mod.rs`: `SeLockV2<T, N>` shared state (`R[0..N-1]`, `W`, `U`, queue) and the state machine.
- `src/se_lock/shared.rs`: Enter, Set `R[i]=1` + fence, Read, Back off (spin, retry).
- `src/se_lock/upgrade.rs`: `W = 0`; win `U`; keep `R[i]=1`; Wait (`U=1`); Write upgrade; lost upgrade → Queued.
- `src/se_lock/exclusive.rs`: Head `W=1` + fence, wait `U = 0`, Scan, release by hand-off (keep `W=1`) or `W=0`.
- `src/wasm.rs`: single-step WebAssembly simulator with replay scripts (racy `W` check, starvation, redo lookup).
- `tests/model_check.rs`: exhaustive state-space model checker (safety, FIFO, deadlock, starvation).
- `tests/loom_concurrency.rs`: Loom C11 weak-memory tests (properties kept and `flaw_*` counterexamples).
- `tests/miri_checks.rs`: Miri UB, Stacked Borrows and 40-core alignment audit.
- `tests/stress.rs`: real-thread stress, upgrader/writer overlap check, seL4 IPI-servicing check.
- `examples/scaling_sim.rs`: 1-to-64 core L1D footprint, O(1) read / O(N) scan latency, contention.
- `examples/acquire_latency.rs`: acquire latency percentiles, in-place upgrade vs drop-and-reacquire.
- `examples/fairness.rs`: reader starvation, writer wait, Jain's fairness index, upgrade win spread.
- `web/`: React + Vite visualizer for the wasm simulator.

## Verification & Benchmark Commands

```bash
# 1. Build the #![no_std] library and run unit + integration tests
cargo check && cargo test --release

# 2. Exhaustive model checker (prints counterexample traces)
cargo test --release --test model_check -- --nocapture --test-threads=1

# 3. Loom weak-memory tests (flaw_* tests are expected to panic)
RUSTFLAGS="--cfg loom" cargo test --release --test loom_concurrency -- --test-threads=1

# 4. Miri memory-safety and alignment audit (the ignored test is an expected data race)
cargo +nightly miri test --test miri_checks
MIRIFLAGS="-Zmiri-many-seeds=0..32" cargo +nightly miri test --test miri_checks -- --ignored

# 5. Real-thread stress, seL4 IPI check and the long upgrader/writer run
cargo test --release --test stress -- --nocapture --include-ignored

# 6. Benchmarks
cargo run --release --example scaling_sim
cargo run --release --example acquire_latency
cargo run --release --example fairness

# 7. Bare-metal (seL4 kernel) build check
rustup target add aarch64-unknown-none
cargo build --release --lib --target aarch64-unknown-none

# 8. Web visualizer
rustup target add wasm32-unknown-unknown
wasm-pack build --target web --out-dir web/src/pkg -- --features wasm
cd web && npm install && npm run dev
```

## Summary of Results

| Check | Result |
|---|---|
| Mutual exclusion of writers and in-place upgraders (model, Loom, real threads) | holds |
| In-place snapshot unchanged (model) | holds |
| Deadlock / livelock (model) | none |
| Reader/writer and upgrader/writer hand-over on C11 (Loom) | **data races** (F1) |
| Reader vs in-place upgrader on C11 (Loom) | **data race** (F2) |
| Reader vs writer hand-off chain (model, `fairness`) | **reader starves** (F3) |
| Upgrades vs queued writers (model) | **overtake** (F4) |
| `R[]`, `W`, `U` on one cache line | **false sharing** (F5) |
| IPI servicing in all five wait loops | yes |
