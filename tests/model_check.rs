//! Exhaustive state-space model checker for the V2 protocol (sequentially consistent).
//!
//! Run with:
//! `cargo test --release --test model_check -- --nocapture`
//!
//! Each step of the model is one atomic access of `src/se_lock`, with the same step names
//! (Enter, S_CheckW, ..., RelNode). Every interleaving of 2–4 cores is explored. Fences are
//! no-ops here because the model is sequentially consistent: this checker finds **protocol
//! logic** flaws, and `tests/loom_concurrency.rs` finds the **weak-memory** flaws.
//!
//! Checked in every reachable state:
//!
//! * **P1** at most one core is inside an exclusive section (writer or in-place upgrader);
//! * **P2** no core is in Read while another is inside an exclusive section;
//! * **P3** an in-place upgrade sees the same data its Read saw (nobody wrote in between);
//! * **P4** writers enter in the order they joined the queue (FIFO);
//! * **P5** no deadlock or livelock: from every reachable state, all cores can still finish;
//! * **P6** (fairness) no core can be starved: there is no fair infinite run in which the
//!   core keeps trying but never gets in. Checked with looping competitors and an SCC search.
//!
//! Also reported (not a pass/fail property): an in-place upgrade **overtaking** a writer that
//! was already waiting in the queue when the upgrader won `U`.
//!
//! The `Variant` switch runs the same model with one rule changed: the earlier "keep R[i]=0"
//! reading (to show why keeping the flag matters) and seeded bugs (to show the checker works).

use std::collections::HashMap;

const MAXT: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Op {
    Read,
    Upgrade,
    Write,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Pc {
    // reader path (Read and Upgrade ops)
    Enter,
    SCheckW,
    SCheckU,
    SClear,
    BSpinW,
    BSpinU,
    InRead,
    RelR,
    // in-place upgrade
    UpCheckW,
    UpSwapU,
    UpClearR,
    UpScan,
    UpCs,
    UpClearU,
    UpRelR,
    Lost,
    // writer path (Write op, and lost upgrades)
    Q1,
    Q2,
    Q3,
    H1,
    H2,
    Scan,
    WCs,
    RelCheck,
    RelW,
    RelNode,
    Done,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Variant {
    /// Exactly as drawn (the upgrade winner keeps `R[i] = 1` until release).
    AsDrawn,
    /// Counterfactual: the upgrade winner clears `R[i]` when it wins `U` ("keep R[i]=0",
    /// an earlier misreading of the diagram). Shows why keeping the flag matters.
    UpgraderDropsR,
    /// Counterfactual: the winner drops `R[i]` as above, but "W = 0; win U" is one atomic step.
    AtomicCheckDropsR,
    /// Seeded bug: the reader does not check `W` (checker sanity).
    BugReaderSkipsW,
    /// Seeded bug: the head writer does not scan the reader flags (checker sanity).
    BugWriterSkipsScan,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Th {
    pc: Pc,
    op: u8,
    j: u8,
    my: u8,
    pred: u8,
    dirty: bool,
    queued_before_u: bool,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct State {
    r: [bool; MAXT],
    w: bool,
    u: bool,
    tail: u8,
    locked: [bool; MAXT + 1],
    th: [Th; MAXT],
    waitq: [u8; MAXT],
    waitq_len: u8,
}

struct Program {
    ops: Vec<Op>,
    cyclic: bool,
}

struct Model {
    progs: Vec<Program>,
    n: usize,
    variant: Variant,
}

#[derive(Default, Debug)]
struct Findings {
    p1: Option<String>,
    p2: Option<String>,
    p3: Option<String>,
    p4: Option<String>,
    overtakes: usize,
}

impl Model {
    fn new(progs: Vec<Program>, variant: Variant) -> Self {
        let n = progs.len();
        assert!((1..=MAXT).contains(&n));
        Model { progs, n, variant }
    }

    fn init(&self) -> State {
        let dummy = self.n as u8;
        let mut th = [Th {
            pc: Pc::Done,
            op: 0,
            j: 0,
            my: 0,
            pred: dummy,
            dirty: false,
            queued_before_u: false,
        }; MAXT];
        for (i, t) in th.iter_mut().enumerate().take(self.n) {
            t.my = i as u8;
            t.pc = self.start_pc(i, 0);
        }
        State {
            r: [false; MAXT],
            w: false,
            u: false,
            tail: dummy,
            locked: [false; MAXT + 1],
            th,
            waitq: [0; MAXT],
            waitq_len: 0,
        }
    }

    fn start_pc(&self, i: usize, op: usize) -> Pc {
        match self.progs[i].ops.get(op) {
            None => Pc::Done,
            Some(Op::Read) | Some(Op::Upgrade) => Pc::Enter,
            Some(Op::Write) => Pc::Q1,
        }
    }

    fn next_op(&self, s: &mut State, i: usize) {
        let p = &self.progs[i];
        let mut op = s.th[i].op as usize + 1;
        if p.cyclic && op >= p.ops.len() {
            op = 0;
        }
        s.th[i].op = op as u8;
        s.th[i].pc = self.start_pc(i, op);
        s.th[i].j = 0;
    }

    fn cur_op(&self, s: &State, i: usize) -> Op {
        self.progs[i].ops[s.th[i].op as usize]
    }

    fn in_snapshot(pc: Pc) -> bool {
        matches!(pc, Pc::InRead | Pc::UpCheckW | Pc::UpSwapU | Pc::UpClearR | Pc::UpScan)
    }

    fn in_exclusive(pc: Pc) -> bool {
        matches!(pc, Pc::WCs | Pc::UpCs)
    }

    /// A write happens: every other core holding a Read snapshot now holds stale data.
    fn mark_dirty(&self, s: &mut State, writer: usize) {
        for k in 0..self.n {
            if k != writer && Self::in_snapshot(s.th[k].pc) {
                s.th[k].dirty = true;
            }
        }
    }

    /// One atomic step of core `i`. Returns the new state and any property messages.
    fn step(&self, s: &State, i: usize, f: &mut Vec<(u8, String)>) -> State {
        let mut s = s.clone();
        let n = self.n;
        let t = s.th[i];
        let v = self.variant;
        match t.pc {
            Pc::Done => unreachable!(),
            // ---------------- reader: Enter / Back off / Read ----------------
            Pc::Enter => {
                s.r[i] = true; // Set R[i] = 1 (+ fence: no-op under SC)
                s.th[i].pc = if v == Variant::BugReaderSkipsW { Pc::SCheckU } else { Pc::SCheckW };
            }
            Pc::SCheckW => s.th[i].pc = if s.w { Pc::SClear } else { Pc::SCheckU },
            Pc::SCheckU => {
                if s.u {
                    s.th[i].pc = Pc::SClear;
                } else {
                    s.th[i].pc = Pc::InRead;
                    s.th[i].dirty = false; // the snapshot is taken now
                }
            }
            Pc::SClear => {
                s.r[i] = false;
                s.th[i].pc = Pc::BSpinW;
            }
            Pc::BSpinW => s.th[i].pc = if s.w { Pc::BSpinW } else { Pc::BSpinU },
            Pc::BSpinU => s.th[i].pc = if s.u { Pc::BSpinW } else { Pc::Enter },
            Pc::InRead => {
                s.th[i].pc = match self.cur_op(&s, i) {
                    Op::Read => Pc::RelR,
                    _ => {
                        if v == Variant::AtomicCheckDropsR {
                            Pc::UpSwapU
                        } else {
                            Pc::UpCheckW
                        }
                    }
                };
            }
            Pc::RelR => {
                s.r[i] = false;
                self.next_op(&mut s, i);
            }
            // ---------------- in-place upgrade ----------------
            Pc::UpCheckW => s.th[i].pc = if s.w { Pc::Lost } else { Pc::UpSwapU },
            Pc::UpSwapU => {
                let win = if v == Variant::AtomicCheckDropsR { !s.w && !s.u } else { !s.u };
                if win {
                    s.u = true;
                    s.th[i].queued_before_u = s.waitq_len > 0;
                    // keep R[i] = 1 (as drawn); the counterfactual clears it first
                    let drops = matches!(v, Variant::UpgraderDropsR | Variant::AtomicCheckDropsR);
                    s.th[i].pc = if drops { Pc::UpClearR } else { Pc::UpScan };
                    s.th[i].j = 0;
                } else {
                    s.th[i].pc = Pc::Lost;
                }
            }
            Pc::UpClearR => {
                s.r[i] = false; // counterfactual only: the winner drops its flag
                s.th[i].pc = Pc::UpScan;
                s.th[i].j = 0;
            }
            Pc::UpScan => {
                let j = t.j as usize;
                if j == i {
                    s.th[i].j += 1;
                } else if j >= n {
                    s.th[i].pc = Pc::UpCs;
                    if s.th[i].dirty {
                        f.push((3, format!("core {i} upgraded in place after another core wrote")));
                    }
                    if s.th[i].queued_before_u {
                        f.push((9, String::new()));
                    }
                    self.mark_dirty(&mut s, i);
                } else if s.r[j] {
                    s.th[i].j = 0; // a reader is in: re-scan from the start
                } else {
                    s.th[i].j += 1;
                }
            }
            Pc::UpCs => {
                self.mark_dirty(&mut s, i);
                s.th[i].pc = Pc::UpClearU;
            }
            Pc::UpClearU => {
                s.u = false;
                s.th[i].pc = Pc::UpRelR;
            }
            Pc::UpRelR => {
                s.r[i] = false;
                self.next_op(&mut s, i);
            }
            Pc::Lost => {
                s.r[i] = false;
                s.th[i].pc = Pc::Q1;
            }
            // ---------------- writer: queue, head, scan, release ----------------
            Pc::Q1 => {
                s.locked[t.my as usize] = true;
                s.th[i].pc = Pc::Q2;
            }
            Pc::Q2 => {
                s.th[i].pred = s.tail;
                s.tail = t.my;
                s.waitq[s.waitq_len as usize] = i as u8;
                s.waitq_len += 1;
                s.th[i].pc = Pc::Q3;
            }
            Pc::Q3 => s.th[i].pc = if s.locked[t.pred as usize] { Pc::Q3 } else { Pc::H1 },
            Pc::H1 => {
                s.w = true; // Head: W = 1 (+ fence)
                s.th[i].pc = Pc::H2;
            }
            Pc::H2 => {
                if !s.u {
                    s.th[i].pc = if v == Variant::BugWriterSkipsScan { Pc::WCs } else { Pc::Scan };
                    s.th[i].j = 0;
                    if s.th[i].pc == Pc::WCs {
                        self.enter_wcs(&mut s, i, f);
                    }
                }
            }
            Pc::Scan => {
                let j = t.j as usize;
                if j >= n {
                    s.th[i].pc = Pc::WCs;
                    self.enter_wcs(&mut s, i, f);
                } else if s.r[j] {
                    s.th[i].j = 0;
                } else {
                    s.th[i].j += 1;
                }
            }
            Pc::WCs => {
                self.mark_dirty(&mut s, i);
                s.th[i].pc = Pc::RelCheck;
            }
            Pc::RelCheck => {
                // queue empty -> W = 0, leave; successor waiting -> keep W = 1, hand off
                s.th[i].pc = if s.tail == t.my { Pc::RelW } else { Pc::RelNode };
            }
            Pc::RelW => {
                s.w = false;
                s.th[i].pc = Pc::RelNode;
            }
            Pc::RelNode => {
                s.locked[t.my as usize] = false;
                s.th[i].my = t.pred; // CLH: recycle the predecessor's node
                self.next_op(&mut s, i);
            }
        }
        s
    }

    fn enter_wcs(&self, s: &mut State, i: usize, f: &mut Vec<(u8, String)>) {
        // FIFO: the entering writer must be the oldest one still waiting.
        let pos = (0..s.waitq_len as usize).find(|&k| s.waitq[k] == i as u8);
        if let Some(p) = pos {
            if p != 0 {
                f.push((4, format!("core {i} entered before core {} that queued first", s.waitq[0])));
            }
            for k in p..s.waitq_len as usize - 1 {
                s.waitq[k] = s.waitq[k + 1];
            }
            s.waitq_len -= 1;
            s.waitq[s.waitq_len as usize] = 0;
        }
        self.mark_dirty(s, i);
    }

    fn check_state(&self, s: &State, f: &mut Vec<(u8, String)>) {
        let excl: Vec<usize> = (0..self.n).filter(|&k| Self::in_exclusive(s.th[k].pc)).collect();
        if excl.len() > 1 {
            f.push((1, format!("cores {excl:?} are inside exclusive sections together")));
        }
        if let Some(&x) = excl.first() {
            for k in 0..self.n {
                if s.th[k].pc == Pc::InRead {
                    f.push((2, format!("core {k} is in Read while core {x} is in {:?}", s.th[x].pc)));
                }
            }
        }
    }

    fn all_done(&self, s: &State) -> bool {
        (0..self.n).all(|k| s.th[k].pc == Pc::Done)
    }
}

/// Explored graph: states, edges (from, to, core) and parent links for traces.
struct Graph {
    states: Vec<State>,
    edges: Vec<(u32, u32, u8)>,
    parent: Vec<(u32, u8)>,
    findings: Findings,
}

fn explore(m: &Model) -> Graph {
    let init = m.init();
    let mut index: HashMap<State, u32> = HashMap::new();
    let mut g = Graph { states: vec![init.clone()], edges: Vec::new(), parent: vec![(u32::MAX, 0)], findings: Findings::default() };
    index.insert(init, 0);
    let mut next = 0usize;
    let mut f = Vec::new();
    while next < g.states.len() {
        let s = g.states[next].clone();
        f.clear();
        m.check_state(&s, &mut f);
        record(&mut g, next as u32, &f);
        for i in 0..m.n {
            if s.th[i].pc == Pc::Done {
                continue;
            }
            f.clear();
            let t = m.step(&s, i, &mut f);
            let id = match index.get(&t) {
                Some(&id) => id,
                None => {
                    let id = g.states.len() as u32;
                    index.insert(t.clone(), id);
                    g.states.push(t);
                    g.parent.push((next as u32, i as u8));
                    id
                }
            };
            g.edges.push((next as u32, id, i as u8));
            record(&mut g, id, &f);
        }
        next += 1;
    }
    g
}

fn record(g: &mut Graph, at: u32, f: &[(u8, String)]) {
    for (code, msg) in f {
        if *code == 9 {
            g.findings.overtakes += 1;
            continue;
        }
        let empty = match code {
            1 => g.findings.p1.is_none(),
            2 => g.findings.p2.is_none(),
            3 => g.findings.p3.is_none(),
            4 => g.findings.p4.is_none(),
            _ => unreachable!(),
        };
        if empty {
            let text = Some(format!("{msg}\n{}", trace(g, at)));
            match code {
                1 => g.findings.p1 = text,
                2 => g.findings.p2 = text,
                3 => g.findings.p3 = text,
                _ => g.findings.p4 = text,
            }
        }
    }
}

fn trace(g: &Graph, mut at: u32) -> String {
    let mut steps = Vec::new();
    while g.parent[at as usize].0 != u32::MAX {
        let (p, core) = g.parent[at as usize];
        steps.push(format!("core {core}: {:?}", g.states[p as usize].th[core as usize].pc));
        at = p;
    }
    steps.reverse();
    format!("    trace ({} steps): {}", steps.len(), steps.join(" -> "))
}

/// P5: every reachable state can still reach a state where all cores are done.
fn stuck_states(m: &Model, g: &Graph) -> usize {
    let n = g.states.len();
    let mut rev: Vec<Vec<u32>> = vec![Vec::new(); n];
    for &(a, b, _) in &g.edges {
        rev[b as usize].push(a);
    }
    let mut ok = vec![false; n];
    let mut stack: Vec<u32> = (0..n as u32).filter(|&k| m.all_done(&g.states[k as usize])).collect();
    for &k in &stack {
        ok[k as usize] = true;
    }
    while let Some(k) = stack.pop() {
        for &p in &rev[k as usize] {
            if !ok[p as usize] {
                ok[p as usize] = true;
                stack.push(p);
            }
        }
    }
    ok.iter().filter(|&&x| !x).count()
}

/// P6: is there a fair infinite run in which `victim` never reaches a state in `goal`?
///
/// Every core is enabled in every state (spinning is a step), so a cycle in which every
/// unfinished core takes at least one step is weakly fair. We look for a strongly connected
/// component of the graph restricted to non-goal states that contains a step of every core.
fn starvation(m: &Model, g: &Graph, victim: usize, goal: &dyn Fn(Pc) -> bool) -> Option<usize> {
    let n = g.states.len();
    let allowed = |k: u32| !goal(g.states[k as usize].th[victim].pc);
    let mut adj: Vec<Vec<(u32, u8)>> = vec![Vec::new(); n];
    for &(a, b, c) in &g.edges {
        if allowed(a) && allowed(b) {
            adj[a as usize].push((b, c));
        }
    }
    // iterative Tarjan
    let mut idx = vec![u32::MAX; n];
    let mut low = vec![0u32; n];
    let mut on = vec![false; n];
    let mut st: Vec<u32> = Vec::new();
    let mut comp = vec![u32::MAX; n];
    let mut counter = 0u32;
    let mut ncomp = 0u32;
    for root in 0..n as u32 {
        if idx[root as usize] != u32::MAX || !allowed(root) {
            continue;
        }
        let mut call: Vec<(u32, usize)> = vec![(root, 0)];
        idx[root as usize] = counter;
        low[root as usize] = counter;
        counter += 1;
        st.push(root);
        on[root as usize] = true;
        while let Some(&mut (v, ref mut e)) = call.last_mut() {
            if *e < adj[v as usize].len() {
                let (w, _) = adj[v as usize][*e];
                *e += 1;
                if idx[w as usize] == u32::MAX {
                    idx[w as usize] = counter;
                    low[w as usize] = counter;
                    counter += 1;
                    st.push(w);
                    on[w as usize] = true;
                    call.push((w, 0));
                } else if on[w as usize] {
                    low[v as usize] = low[v as usize].min(idx[w as usize]);
                }
            } else {
                call.pop();
                if let Some(&(p, _)) = call.last() {
                    low[p as usize] = low[p as usize].min(low[v as usize]);
                }
                if low[v as usize] == idx[v as usize] {
                    loop {
                        let w = st.pop().unwrap();
                        on[w as usize] = false;
                        comp[w as usize] = ncomp;
                        if w == v {
                            break;
                        }
                    }
                    ncomp += 1;
                }
            }
        }
    }
    // a component is fair if it holds an internal step of every unfinished core
    let mut movers: HashMap<u32, (u8, usize)> = HashMap::new();
    for a in 0..n {
        for &(b, c) in &adj[a] {
            if comp[a] == comp[b as usize] && comp[a] != u32::MAX {
                let e = movers.entry(comp[a]).or_insert((0, 0));
                e.0 |= 1 << c;
                e.1 += 1;
            }
        }
    }
    let cyclic_cores: u8 = (0..m.n).fold(0, |acc, k| acc | (1 << k));
    movers.values().filter(|(mask, _)| *mask == cyclic_cores).map(|&(_, size)| size).max()
}

fn prog(ops: &[Op]) -> Program {
    Program { ops: ops.to_vec(), cyclic: false }
}

fn looping(ops: &[Op]) -> Program {
    Program { ops: ops.to_vec(), cyclic: true }
}

struct Report {
    states: usize,
    stuck: usize,
    f: Findings,
}

fn run(name: &str, progs: Vec<Program>, variant: Variant) -> Report {
    let m = Model::new(progs, variant);
    let g = explore(&m);
    let stuck = stuck_states(&m, &g);
    let r = Report { states: g.states.len(), stuck, f: g.findings };
    let tick = |x: &Option<String>| if x.is_some() { "FAIL" } else { "ok" };
    println!(
        "{name:<44} {:<18} states {:>9} | P1 {:<4} P2 {:<4} P3 {:<4} P4 {:<4} P5 {:<4} | overtakes {}",
        format!("{variant:?}"),
        r.states,
        tick(&r.f.p1),
        tick(&r.f.p2),
        tick(&r.f.p3),
        tick(&r.f.p4),
        if stuck == 0 { "ok" } else { "FAIL" },
        r.f.overtakes
    );
    for (p, x) in [("P1", &r.f.p1), ("P2", &r.f.p2), ("P3", &r.f.p3), ("P4", &r.f.p4)] {
        if let Some(msg) = x {
            println!("  {p}: {msg}");
        }
    }
    r
}

fn safe(r: &Report) -> bool {
    r.f.p1.is_none() && r.f.p2.is_none() && r.f.p3.is_none() && r.f.p4.is_none() && r.stuck == 0
}

use Op::*;
use Variant::*;

// ------------------------------ scenarios that pass ------------------------------

#[test]
fn readers_and_writers_without_upgrades_are_safe() {
    assert!(safe(&run("reader + writer", vec![prog(&[Read]), prog(&[Write])], AsDrawn)));
    assert!(safe(&run("2 readers + writer", vec![prog(&[Read]), prog(&[Read]), prog(&[Write])], AsDrawn)));
    assert!(safe(&run("reader + 2 writers", vec![prog(&[Read]), prog(&[Write]), prog(&[Write])], AsDrawn)));
    assert!(safe(&run("2 cores x (read, write)", vec![prog(&[Read, Write]), prog(&[Write, Read])], AsDrawn)));
}

#[test]
fn writers_are_mutually_exclusive_and_fifo() {
    assert!(safe(&run("2 writers", vec![prog(&[Write]), prog(&[Write])], AsDrawn)));
    assert!(safe(&run("3 writers", vec![prog(&[Write]), prog(&[Write]), prog(&[Write])], AsDrawn)));
    assert!(safe(&run("2 writers x 2 ops", vec![prog(&[Write, Write]), prog(&[Write, Write])], AsDrawn)));
}

#[test]
fn upgraders_without_writers_are_safe() {
    assert!(safe(&run("2 upgraders", vec![prog(&[Upgrade]), prog(&[Upgrade])], AsDrawn)));
    assert!(safe(&run("upgrader + reader", vec![prog(&[Upgrade]), prog(&[Read])], AsDrawn)));
    assert!(safe(&run("2 upgraders + reader", vec![prog(&[Upgrade]), prog(&[Upgrade]), prog(&[Read])], AsDrawn)));
    assert!(safe(&run("3 upgraders", vec![prog(&[Upgrade]), prog(&[Upgrade]), prog(&[Upgrade])], AsDrawn)));
}

/// The upgrade checks "W = 0" and wins `U` in two steps, so a writer can become head and pass
/// "U = 0" in between. Because the winner keeps `R[i] = 1`, that writer then waits in its scan:
/// upgrader and writer are never inside together, and the in-place snapshot is never changed.
#[test]
fn upgrades_and_writers_are_safe_under_sc() {
    for (name, progs) in [
        ("upgrader + writer", vec![prog(&[Upgrade]), prog(&[Write])]),
        ("upgrader + reader + writer", vec![prog(&[Upgrade]), prog(&[Read]), prog(&[Write])]),
        ("2 upgraders + writer", vec![prog(&[Upgrade]), prog(&[Upgrade]), prog(&[Write])]),
        ("upgrader + 2 writers", vec![prog(&[Upgrade]), prog(&[Write]), prog(&[Write])]),
        ("upgrade,read + write,upgrade", vec![prog(&[Upgrade, Read]), prog(&[Write, Upgrade])]),
        ("read,upgrade + upgrade + write", vec![prog(&[Read, Upgrade]), prog(&[Upgrade]), prog(&[Write])]),
        ("4 cores: upgrade, upgrade, read, write", vec![prog(&[Upgrade]), prog(&[Upgrade]), prog(&[Read]), prog(&[Write])]),
    ] {
        assert!(safe(&run(name, progs, AsDrawn)), "{name} must be safe as drawn");
    }
}

/// Why "keep R[i] = 1" matters: with the flag dropped on winning `U`, the racy "W = 0" check
/// lets a head writer that passed "U = 0" find every slot clear and enter with the upgrader
/// (P1), and write over the upgrader's snapshot (P3). Also with three upgraders and no writer,
/// because an upgrade loser becomes a writer.
#[test]
fn counterfactual_dropping_the_flag_breaks_mutual_exclusion() {
    let r = run("upgrader + writer", vec![prog(&[Upgrade]), prog(&[Write])], UpgraderDropsR);
    assert!(r.f.p1.is_some() && r.f.p3.is_some());
    let r = run("3 upgraders", vec![prog(&[Upgrade]), prog(&[Upgrade]), prog(&[Upgrade])], UpgraderDropsR);
    assert!(r.f.p1.is_some());
    // With the flag dropped, making "check W, win U" one atomic step would also fix it.
    let r = run("upgrader + writer", vec![prog(&[Upgrade]), prog(&[Write])], AtomicCheckDropsR);
    assert!(safe(&r));
}

// ------------------------------ V2 flaws (expected to fail) ------------------------------

/// Fairness flaw F3: a chain of writers keeps `W = 1` across hand-offs ("keep W=1, hand off"),
/// so a reader can wait forever while every core keeps running (no fairness rule).
#[test]
fn flaw_reader_starved_by_writer_hand_off_chain() {
    let m = Model::new(vec![looping(&[Read]), looping(&[Write]), looping(&[Write])], AsDrawn);
    let g = explore(&m);
    let s = starvation(&m, &g, 0, &|pc| pc == Pc::InRead);
    println!("reader vs 2 looping writers: {} states, starvation cycle: {:?}", g.states.len(), s);
    assert!(s.is_some(), "expected the reader to be starvable");

    let m = Model::new(vec![looping(&[Upgrade]), looping(&[Write]), looping(&[Write])], AsDrawn);
    let g = explore(&m);
    let s = starvation(&m, &g, 0, &|pc| matches!(pc, Pc::InRead | Pc::UpCs | Pc::WCs));
    println!("upgrader vs 2 looping writers: {} states, starvation cycle: {:?}", g.states.len(), s);
    assert!(s.is_some(), "expected the upgrader to be starvable");
}

/// Upgrades may overtake a writer already in the queue (only `W` is checked, and a queued
/// writer sets `W` only once it is head).
#[test]
fn flaw_upgrade_overtakes_queued_writer() {
    let r = run("upgrader + 2 writers", vec![prog(&[Upgrade]), prog(&[Write]), prog(&[Write])], AsDrawn);
    assert!(r.f.overtakes > 0, "expected an upgrade to overtake a queued writer");
}

// ------------------------------ properties that hold ------------------------------

/// Readers and upgraders cannot starve a writer: once head, it sets `W` and new readers back off.
#[test]
fn writer_is_not_starved_by_readers_or_upgraders() {
    let m = Model::new(vec![looping(&[Write]), looping(&[Read]), looping(&[Read])], AsDrawn);
    let g = explore(&m);
    let s = starvation(&m, &g, 0, &|pc| pc == Pc::WCs);
    println!("writer vs 2 looping readers: {} states, starvation cycle: {:?}", g.states.len(), s);
    assert!(s.is_none());

    let m = Model::new(vec![looping(&[Write]), looping(&[Upgrade]), looping(&[Upgrade])], AsDrawn);
    let g = explore(&m);
    let s = starvation(&m, &g, 0, &|pc| pc == Pc::WCs);
    println!("writer vs 2 looping upgraders: {} states, starvation cycle: {:?}", g.states.len(), s);
    assert!(s.is_none());
}

/// Writers are served FIFO, so one writer cannot starve another.
#[test]
fn writer_is_not_starved_by_writers() {
    let m = Model::new(vec![looping(&[Write]), looping(&[Write]), looping(&[Write])], AsDrawn);
    let g = explore(&m);
    let s = starvation(&m, &g, 0, &|pc| pc == Pc::WCs);
    println!("writer vs 2 looping writers: {} states, starvation cycle: {:?}", g.states.len(), s);
    assert!(s.is_none());
}

/// No deadlock or livelock in mixed workloads (P5), even where P1 fails.
#[test]
fn no_deadlock_in_mixed_workloads() {
    for (name, progs) in [
        ("upgrade,read + write,upgrade", vec![prog(&[Upgrade, Read]), prog(&[Write, Upgrade])]),
        ("read,upgrade + upgrade + write", vec![prog(&[Read, Upgrade]), prog(&[Upgrade]), prog(&[Write])]),
        ("4 cores: upgrade, upgrade, read, write", vec![prog(&[Upgrade]), prog(&[Upgrade]), prog(&[Read]), prog(&[Write])]),
    ] {
        let r = run(name, progs, AsDrawn);
        assert_eq!(r.stuck, 0, "{name}: deadlock or livelock");
    }
}

// ------------------------------ checker sanity (seeded bugs) ------------------------------

#[test]
fn checker_finds_seeded_bugs() {
    let r = run("reader + writer", vec![prog(&[Read]), prog(&[Write])], BugReaderSkipsW);
    assert!(r.f.p2.is_some(), "reader without W check must overlap a writer");
    let r = run("reader + writer", vec![prog(&[Read]), prog(&[Write])], BugWriterSkipsScan);
    assert!(r.f.p2.is_some(), "writer without scan must overlap a reader");
}
