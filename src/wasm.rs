//! WebAssembly single-stepping simulation harness wrapping `SeLockV2`.
//!
//! Every state of the V2 diagram is one micro-step here, so a single-threaded browser UI can
//! step cores one at a time and replay the counterexamples found by `tests/model_check.rs`.
//! Each step performs the same flag access as `src/se_lock` on the real lock object; nothing
//! blocks (the queue is entered with `enqueue` and polled with `predecessor_released`).
//!
//! The simulator is sequentially consistent, so it shows the V2 **logic** behaviour (the racy
//! `W` check, the starvation chain). The weak-memory flaws need Loom (`tests/loom_concurrency.rs`).

use crate::{
    se_lock::SeLockV2,
    sync::atomic::{dekker_fence, COHERENT},
};
use serde::Serialize;
use wasm_bindgen::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum CorePc {
    Idle,
    // Reader path
    SetR,
    CheckWU,
    BackOffClear,
    BackOffSpin,
    Read,
    ReadHeld,
    ReleaseR,
    // In-place upgrade path
    UpCheckW,
    UpWinU,
    UpWait { peer: usize },
    UpWrite,
    UpClearU,
    UpClearR,
    UpLost,
    // Writer path
    Queued,
    SpinPred,
    HeadSetW,
    HeadWaitU,
    Scan { peer: usize },
    RedoWrite,
    RelCheck,
    RelClearW,
    RelLeave,
    RelHandOff,
}

/// The diagram's own wording for each state.
fn label(pc: CorePc) -> String {
    match pc {
        CorePc::Idle => "Idle (R[i]=0)".into(),
        CorePc::SetR => "Enter: Set R[i]=1 + fence".into(),
        CorePc::CheckWU => "check W & U = 0".into(),
        CorePc::BackOffClear => "W or U = 1: clear R[i]=0".into(),
        CorePc::BackOffSpin => "Back off: spin until W & U = 0, retry".into(),
        CorePc::Read => "Read (about to read)".into(),
        CorePc::ReadHeld => "Read (value read)".into(),
        CorePc::ReleaseR => "clear R[i] -> Idle".into(),
        CorePc::UpCheckW => "upgrade: check W = 0".into(),
        CorePc::UpWinU => "upgrade: win U (exchange), keep R[i]=1".into(),
        CorePc::UpWait { peer } => format!("Wait (U=1): all other R[x]=0 (x={peer})"),
        CorePc::UpWrite => "Write upgrade".into(),
        CorePc::UpClearU => "clear U".into(),
        CorePc::UpClearR => "release: clear R[i]".into(),
        CorePc::UpLost => "lost U or W=1: clear R[i]".into(),
        CorePc::Queued => "Queued: join CLH queue".into(),
        CorePc::SpinPred => "Queued: spin on predecessor".into(),
        CorePc::HeadSetW => "Head: W=1 + fence".into(),
        CorePc::HeadWaitU => "Head: wait U = 0".into(),
        CorePc::Scan { peer } => format!("Scan: all R[x]=0 (x={peer})"),
        CorePc::RedoWrite => "redo lookup; write".into(),
        CorePc::RelCheck => "release: successor waiting?".into(),
        CorePc::RelClearW => "queue empty: W=0".into(),
        CorePc::RelLeave => "leave queue".into(),
        CorePc::RelHandOff => "successor waiting: keep W=1, hand off".into(),
    }
}

#[derive(Clone, Serialize)]
pub struct CoreSnapshot {
    pub id: usize,
    pub pc: CorePc,
    pub pc_label: String,
    pub reader_slot: bool,
    pub observed_epoch: Option<u64>,
    pub in_cs: bool,
    pub is_writing: bool,
    pub stale_capability: bool,
    pub spins: u32,
}

#[derive(Clone, Serialize)]
pub struct SimSnapshot {
    pub num_cores: usize,
    pub step_count: u64,
    pub w_flag: bool,
    pub u_flag: bool,
    pub data_epoch: u64,
    pub u_flag_bounces: u32,
    pub cache_scans: u32,
    pub handoffs_keeping_w: u32,
    pub backoff_spins: u32,
    pub race_detected: bool,
    pub stale_detected: bool,
    pub violation_reason: Option<String>,
    pub last_event: String,
    pub cores: Vec<CoreSnapshot>,
}

/// One action of a replay script.
#[derive(Clone, Copy, Serialize, Debug)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Action {
    Dispatch { core: usize, intent: &'static str },
    Upgrade { core: usize },
    Step { core: usize },
}

#[derive(Clone, Serialize)]
pub struct Script {
    pub id: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub actions: Vec<Action>,
}

struct CoreContext {
    pc: CorePc,
    observed_epoch: Option<u64>,
    stale_capability: bool,
    spins: u32,
}

impl CoreContext {
    fn new() -> Self {
        Self { pc: CorePc::Idle, observed_epoch: None, stale_capability: false, spins: 0 }
    }
}

struct InnerSim<const N: usize> {
    lock: SeLockV2<u64, N>,
    cores: [CoreContext; N],
    step_count: u64,
    u_flag_bounces: u32,
    cache_scans: u32,
    handoffs_keeping_w: u32,
    backoff_spins: u32,
    last_event: String,
}

impl<const N: usize> InnerSim<N> {
    fn new() -> Self {
        Self {
            lock: SeLockV2::new(1),
            cores: core::array::from_fn(|_| CoreContext::new()),
            step_count: 0,
            u_flag_bounces: 0,
            cache_scans: 0,
            handoffs_keeping_w: 0,
            backoff_spins: 0,
            last_event: format!("Initialized {N}-core SeLockV2 (epoch = 1)"),
        }
    }

    fn epoch(&self) -> u64 {
        // Single-threaded simulator: no concurrent access to the cell.
        unsafe { self.lock.write_unchecked(|v| *v) }
    }

    fn dispatch(&mut self, core: usize, intent: &str) {
        if core >= N {
            return;
        }
        if self.cores[core].pc != CorePc::Idle {
            self.last_event = format!("Core {core} is busy ({}); step it first", label(self.cores[core].pc));
            return;
        }
        self.cores[core].stale_capability = false;
        self.cores[core].pc = match intent {
            "read" => CorePc::SetR,
            "write" => CorePc::Queued,
            _ => CorePc::Idle,
        };
        self.last_event = format!("Core {core} queued intent: {intent}");
    }

    fn request_upgrade(&mut self, core: usize) {
        if core >= N {
            return;
        }
        if matches!(self.cores[core].pc, CorePc::Read | CorePc::ReadHeld) {
            self.cores[core].pc = CorePc::UpCheckW;
            self.last_event = format!("Core {core} starts the in-place upgrade from Read");
        } else {
            self.last_event = format!("Core {core} must be in Read to upgrade");
        }
    }

    fn next_peer(core: usize, from: usize) -> usize {
        if from == core {
            from + 1
        } else {
            from
        }
    }

    fn step_core(&mut self, core: usize) {
        if core >= N {
            return;
        }
        self.step_count += 1;
        let pc = self.cores[core].pc;
        let l = &self.lock;
        let ev: String;
        let mut next = pc;

        match pc {
            CorePc::Idle => ev = format!("Core {core}: Idle (no-op)"),
            // ---------------- reader ----------------
            CorePc::SetR => {
                l.readers[core].store(true, COHERENT);
                dekker_fence();
                next = CorePc::CheckWU;
                ev = format!("Core {core}: R[{core}] = 1 + fence (DMB ISH)");
            }
            CorePc::CheckWU => {
                let (w, u) = (l.w_flag.load(COHERENT), l.u_flag.load(COHERENT));
                if !w && !u {
                    next = CorePc::Read;
                    ev = format!("Core {core}: W & U = 0 -> Read");
                } else {
                    next = CorePc::BackOffClear;
                    ev = format!("Core {core}: W={} U={} -> back off", w as u8, u as u8);
                }
            }
            CorePc::BackOffClear => {
                l.readers[core].store(false, COHERENT);
                next = CorePc::BackOffSpin;
                ev = format!("Core {core}: clear R[{core}] = 0 -> Back off");
            }
            CorePc::BackOffSpin => {
                if l.w_flag.load(COHERENT) || l.u_flag.load(COHERENT) {
                    self.cores[core].spins += 1;
                    self.backoff_spins += 1;
                    ev = format!("Core {core}: Back off, spinning (W or U still 1)");
                } else {
                    next = CorePc::SetR;
                    ev = format!("Core {core}: W & U = 0 -> retry from Idle");
                }
            }
            CorePc::Read => {
                let e = unsafe { l.read_unchecked(core, |v| *v) };
                self.cores[core].observed_epoch = Some(e);
                next = CorePc::ReadHeld;
                ev = format!("Core {core}: read capability epoch = {e}");
            }
            CorePc::ReadHeld => {
                next = CorePc::ReleaseR;
                ev = format!("Core {core}: done reading");
            }
            CorePc::ReleaseR => {
                l.shared_release(core);
                next = CorePc::Idle;
                ev = format!("Core {core}: clear R[{core}] -> Idle");
            }
            // ---------------- in-place upgrade ----------------
            CorePc::UpCheckW => {
                if l.w_flag.load(COHERENT) {
                    next = CorePc::UpLost;
                    ev = format!("Core {core}: W = 1 -> upgrade lost");
                } else {
                    next = CorePc::UpWinU;
                    ev = format!("Core {core}: W = 0 (checked, not held: a writer can still set it)");
                }
            }
            CorePc::UpWinU => {
                self.u_flag_bounces += 1;
                if !l.u_flag.swap(true, COHERENT) {
                    next = CorePc::UpWait { peer: Self::next_peer(core, 0) };
                    ev = format!("Core {core}: won U (exchange), keeps R[{core}] = 1");
                } else {
                    next = CorePc::UpLost;
                    ev = format!("Core {core}: lost U");
                }
            }
            CorePc::UpWait { peer } => {
                if peer >= N {
                    next = CorePc::UpWrite;
                    ev = format!("Core {core}: all other R[x] = 0 -> Write upgrade");
                } else {
                    self.cache_scans += 1;
                    if l.readers[peer].load(COHERENT) {
                        self.cores[core].spins += 1;
                        next = CorePc::UpWait { peer: Self::next_peer(core, 0) };
                        ev = format!("Core {core}: R[{peer}] = 1, wait and re-scan");
                    } else {
                        let p = Self::next_peer(core, peer + 1);
                        next = if p >= N { CorePc::UpWrite } else { CorePc::UpWait { peer: p } };
                        ev = format!("Core {core}: R[{peer}] = 0");
                    }
                }
            }
            CorePc::UpWrite => {
                let now = self.epoch();
                if self.cores[core].observed_epoch.is_some_and(|seen| seen != now) {
                    self.cores[core].stale_capability = true;
                }
                let e = unsafe {
                    l.write_unchecked(|v| {
                        *v += 1;
                        *v
                    })
                };
                next = CorePc::UpClearU;
                ev = if self.cores[core].stale_capability {
                    format!("Core {core}: IN-PLACE UPGRADE ON CHANGED DATA (read {:?}, found {now}) -> wrote {e}", self.cores[core].observed_epoch)
                } else {
                    format!("Core {core}: in-place write -> epoch {e}")
                };
                self.cores[core].observed_epoch = Some(e);
            }
            CorePc::UpClearU => {
                l.u_flag.store(false, COHERENT);
                next = CorePc::UpClearR;
                ev = format!("Core {core}: clear U");
            }
            CorePc::UpClearR => {
                l.readers[core].store(false, COHERENT);
                next = CorePc::Idle;
                ev = format!("Core {core}: release, clear R[{core}] -> Idle");
            }
            CorePc::UpLost => {
                l.readers[core].store(false, COHERENT);
                next = CorePc::Queued;
                ev = format!("Core {core}: clear R[{core}] -> Queued (must redo lookup)");
            }
            // ---------------- writer ----------------
            CorePc::Queued => {
                l.writer_queue.enqueue(core);
                next = CorePc::SpinPred;
                ev = format!("Core {core}: joined the CLH queue");
            }
            CorePc::SpinPred => {
                if l.writer_queue.predecessor_released(core) {
                    next = CorePc::HeadSetW;
                    ev = format!("Core {core}: handed off -> Head");
                } else {
                    self.cores[core].spins += 1;
                    ev = format!("Core {core}: spinning on predecessor");
                }
            }
            CorePc::HeadSetW => {
                l.w_flag.store(true, COHERENT);
                dekker_fence();
                next = CorePc::HeadWaitU;
                ev = format!("Core {core}: W = 1 + fence (DMB ISH)");
            }
            CorePc::HeadWaitU => {
                if l.u_flag.load(COHERENT) {
                    self.cores[core].spins += 1;
                    ev = format!("Core {core}: waiting for U = 0");
                } else {
                    next = CorePc::Scan { peer: 0 };
                    ev = format!("Core {core}: U = 0 -> Scan");
                }
            }
            CorePc::Scan { peer } => {
                self.cache_scans += 1;
                if l.readers[peer].load(COHERENT) {
                    self.cores[core].spins += 1;
                    next = CorePc::Scan { peer: 0 };
                    ev = format!("Core {core}: R[{peer}] = 1, wait and re-scan");
                } else if peer + 1 < N {
                    next = CorePc::Scan { peer: peer + 1 };
                    ev = format!("Core {core}: R[{peer}] = 0");
                } else {
                    next = CorePc::RedoWrite;
                    ev = format!("Core {core}: all R[x] = 0 -> redo lookup; write");
                }
            }
            CorePc::RedoWrite => {
                let now = self.epoch();
                let before = self.cores[core].observed_epoch;
                let e = unsafe {
                    l.write_unchecked(|v| {
                        *v += 1;
                        *v
                    })
                };
                next = CorePc::RelCheck;
                ev = match before {
                    Some(b) if b != now => format!("Core {core}: redo lookup: data changed {b} -> {now} (lost upgrade); wrote {e}"),
                    _ => format!("Core {core}: lookup epoch {now}; wrote {e}"),
                };
                self.cores[core].observed_epoch = Some(e);
            }
            CorePc::RelCheck => {
                if l.writer_queue.has_successor(core) {
                    next = CorePc::RelHandOff;
                    ev = format!("Core {core}: successor waiting -> keep W = 1");
                } else {
                    next = CorePc::RelClearW;
                    ev = format!("Core {core}: queue empty");
                }
            }
            CorePc::RelClearW => {
                l.w_flag.store(false, COHERENT);
                next = CorePc::RelLeave;
                ev = format!("Core {core}: W = 0");
            }
            CorePc::RelLeave => {
                l.writer_queue.release(core);
                next = CorePc::Idle;
                ev = format!("Core {core}: left the queue -> Idle");
            }
            CorePc::RelHandOff => {
                l.writer_queue.release(core);
                self.handoffs_keeping_w += 1;
                next = CorePc::Idle;
                ev = format!("Core {core}: handed off with W still 1 -> Idle");
            }
        }
        self.cores[core].pc = next;
        if next == CorePc::Idle && matches!(pc, CorePc::ReleaseR | CorePc::UpClearR | CorePc::RelLeave | CorePc::RelHandOff) {
            self.cores[core].observed_epoch = None;
        }
        self.last_event = ev;
    }

    fn snapshot(&self) -> SimSnapshot {
        let mut readers = 0usize;
        let mut writers = 0usize;
        let mut stale_detected = false;
        let cores: Vec<CoreSnapshot> = (0..N)
            .map(|i| {
                let pc = self.cores[i].pc;
                let is_reading = matches!(pc, CorePc::Read | CorePc::ReadHeld);
                let is_writing = matches!(pc, CorePc::UpWrite | CorePc::UpClearU | CorePc::RedoWrite | CorePc::RelCheck);
                readers += is_reading as usize;
                writers += is_writing as usize;
                stale_detected |= self.cores[i].stale_capability;
                CoreSnapshot {
                    id: i,
                    pc,
                    pc_label: label(pc),
                    reader_slot: self.lock.is_reader_active(i),
                    observed_epoch: self.cores[i].observed_epoch,
                    in_cs: is_reading || is_writing,
                    is_writing,
                    stale_capability: self.cores[i].stale_capability,
                    spins: self.cores[i].spins,
                }
            })
            .collect();
        let race_detected = writers > 1 || (writers > 0 && readers > 0);
        let violation_reason = if race_detected {
            Some(format!(
                "MUTUAL EXCLUSION VIOLATION: {writers} exclusive holder(s) and {readers} reader(s) inside at once"
            ))
        } else if stale_detected {
            Some("IN-PLACE UPGRADE VIOLATION: the upgrader wrote over data that changed after its Read".into())
        } else {
            None
        };
        SimSnapshot {
            num_cores: N,
            step_count: self.step_count,
            w_flag: self.lock.is_writer_active(),
            u_flag: self.lock.is_upgrade_active(),
            data_epoch: self.epoch(),
            u_flag_bounces: self.u_flag_bounces,
            cache_scans: self.cache_scans,
            handoffs_keeping_w: self.handoffs_keeping_w,
            backoff_spins: self.backoff_spins,
            race_detected,
            stale_detected,
            violation_reason,
            last_event: self.last_event.clone(),
            cores,
        }
    }

    #[cfg(test)]
    fn apply(&mut self, a: Action) {
        match a {
            Action::Dispatch { core, intent } => self.dispatch(core, intent),
            Action::Upgrade { core } => self.request_upgrade(core),
            Action::Step { core } => self.step_core(core),
        }
    }
}

fn steps(core: usize, n: usize) -> impl Iterator<Item = Action> {
    core::iter::repeat_n(Action::Step { core }, n)
}

/// Replay scripts. Each one is checked by the host tests at the bottom of this file.
pub fn scripts() -> Vec<Script> {
    use Action::*;
    let mut racy = vec![Dispatch { core: 0, intent: "read" }];
    racy.extend(steps(0, 3)); // Set R + fence, check W & U, read
    racy.push(Upgrade { core: 0 });
    racy.extend(steps(0, 1)); // upgrade: check W = 0 (W is still 0)
    racy.push(Dispatch { core: 1, intent: "write" });
    racy.extend(steps(1, 4)); // queue, head, W = 1 + fence, U = 0 -> Scan
    racy.extend(steps(0, 1)); // core 0 wins U anyway, keeping R[0] = 1
    racy.extend(steps(1, 3)); // the writer's scan finds R[0] = 1 and waits
    racy.extend(steps(0, 6)); // core 0: other R[x] = 0 -> write upgrade, clear U, clear R[0]
    racy.extend(steps(1, 5)); // the writer's scan passes: redo lookup; write

    let mut starve = vec![Dispatch { core: 1, intent: "write" }];
    starve.extend(steps(1, 8)); // core 1 becomes head and enters
    starve.push(Dispatch { core: 2, intent: "write" });
    starve.extend(steps(2, 2)); // core 2 queues behind core 1
    starve.push(Dispatch { core: 0, intent: "read" });
    starve.extend(steps(0, 4)); // reader: W = 1 -> back off, spin
    starve.extend(steps(1, 3)); // core 1 writes, sees a successor, hands off with W = 1
    starve.extend(steps(0, 1)); // reader still spins
    starve.push(Dispatch { core: 1, intent: "write" });
    starve.extend(steps(1, 2)); // core 1 queues again behind core 2
    starve.extend(steps(2, 8)); // core 2: head, W = 1, scan, write
    starve.extend(steps(2, 3)); // core 2 sees core 1 waiting: hands off with W = 1
    starve.extend(steps(0, 1)); // reader still spins
    starve.extend(steps(1, 8)); // ... and so on: W never returns to 0

    let mut redo = vec![Dispatch { core: 0, intent: "read" }, Dispatch { core: 1, intent: "read" }];
    redo.extend(steps(0, 3));
    redo.extend(steps(1, 3));
    redo.push(Upgrade { core: 0 });
    redo.push(Upgrade { core: 1 });
    redo.extend(steps(0, 2)); // core 0: W = 0, wins U, keeps R[0] = 1
    redo.extend(steps(1, 3)); // core 1: W = 0, loses U, clears R[1]
    redo.extend(steps(0, 6)); // core 0: waits, writes in place, clears U, clears R[0]
    redo.extend(steps(1, 9)); // core 1: queue, head, scan, redo lookup (sees the new epoch)

    vec![
        Script {
            id: "racy",
            title: "Racy W check, made harmless by keep R[i]=1",
            description: "The upgrader checks W = 0, then a writer becomes head and passes U = 0 before the upgrader wins U. Because the upgrader keeps R[0] = 1, the writer's scan waits for it: no overlap, the writer goes second.",
            actions: racy,
        },
        Script {
            id: "starve",
            title: "Flaw: reader starved by a hand-off chain",
            description: "Two writers keep handing off with W = 1, so the backed-off reader never sees W = 0 (no fairness rule).",
            actions: starve,
        },
        Script {
            id: "redo",
            title: "Designed path: lost upgrade must redo lookup",
            description: "Both cores read epoch 1 and upgrade. Core 1 loses, queues, and finds epoch 2: the diagram's 'redo lookup' step is required.",
            actions: redo,
        },
    ]
}

enum SimMode {
    Cores4(InnerSim<4>),
    Cores40(InnerSim<40>),
}

/// Exported WebAssembly handle supporting 4-core (Raspberry Pi 4B) and 40-core topologies.
#[wasm_bindgen]
pub struct WasmLockSim {
    mode: SimMode,
}

#[wasm_bindgen]
impl WasmLockSim {
    #[wasm_bindgen(constructor)]
    pub fn new(num_cores: usize) -> Self {
        let mode = if num_cores >= 40 { SimMode::Cores40(InnerSim::<40>::new()) } else { SimMode::Cores4(InnerSim::<4>::new()) };
        Self { mode }
    }

    pub fn reset(&mut self, num_cores: usize) {
        *self = Self::new(num_cores);
    }

    pub fn dispatch(&mut self, core: usize, intent: &str) {
        match &mut self.mode {
            SimMode::Cores4(s) => s.dispatch(core, intent),
            SimMode::Cores40(s) => s.dispatch(core, intent),
        }
    }

    pub fn request_upgrade(&mut self, core: usize) {
        match &mut self.mode {
            SimMode::Cores4(s) => s.request_upgrade(core),
            SimMode::Cores40(s) => s.request_upgrade(core),
        }
    }

    pub fn step_core(&mut self, core: usize) {
        match &mut self.mode {
            SimMode::Cores4(s) => s.step_core(core),
            SimMode::Cores40(s) => s.step_core(core),
        }
    }

    pub fn snapshot(&self) -> Result<JsValue, JsValue> {
        let snap = match &self.mode {
            SimMode::Cores4(s) => s.snapshot(),
            SimMode::Cores40(s) => s.snapshot(),
        };
        serde_wasm_bindgen::to_value(&snap).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// The replay scripts, for the UI's counterexample buttons.
    pub fn scripts() -> Result<JsValue, JsValue> {
        serde_wasm_bindgen::to_value(&scripts()).map_err(|e| JsValue::from_str(&e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn play(id: &str) -> InnerSim<4> {
        let s = scripts().into_iter().find(|s| s.id == id).unwrap();
        let mut sim = InnerSim::<4>::new();
        for a in s.actions {
            sim.apply(a);
        }
        sim
    }

    #[test]
    fn racy_check_script_never_overlaps_and_the_writer_waits() {
        let s = scripts().into_iter().find(|s| s.id == "racy").unwrap();
        let mut sim = InnerSim::<4>::new();
        for a in s.actions {
            sim.apply(a);
            assert!(!sim.snapshot().race_detected, "overlap after {a:?}: {}", sim.last_event);
        }
        assert!(sim.cores[1].spins >= 2, "the writer waited on R[0]");
        assert_eq!(sim.cores[0].pc, CorePc::Idle);
        assert_eq!(sim.cores[1].pc, CorePc::RelCheck, "the writer wrote after the upgrader");
        assert_eq!(sim.snapshot().data_epoch, 3);
    }

    #[test]
    fn starvation_script_keeps_the_reader_out_with_w_always_set() {
        let sim = play("starve");
        let snap = sim.snapshot();
        assert_eq!(sim.cores[0].pc, CorePc::BackOffSpin, "the reader is still backed off");
        assert_eq!(snap.handoffs_keeping_w, 2);
        assert!(snap.w_flag);
        assert!(snap.backoff_spins >= 3);
        assert!(!snap.race_detected);
    }

    #[test]
    fn redo_script_shows_the_lost_upgrade_sees_new_data() {
        let sim = play("redo");
        let snap = sim.snapshot();
        assert!(!snap.race_detected && !snap.stale_detected);
        assert_eq!(sim.cores[0].pc, CorePc::Idle);
        assert_eq!(sim.cores[1].pc, CorePc::RelCheck);
        assert!(snap.last_event.contains("data changed 1 -> 2"), "{}", snap.last_event);
        assert_eq!(snap.data_epoch, 3);
    }
}
