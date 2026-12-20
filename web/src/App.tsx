import { useEffect, useRef, useState } from 'react';
import init, { WasmLockSim } from './pkg/se_lock_v2';

interface CoreSnapshot {
  id: number;
  pc_label: string;
  reader_slot: boolean;
  observed_epoch: number | null;
  in_cs: boolean;
  is_writing: boolean;
  stale_capability: boolean;
  spins: number;
}

interface SimSnapshot {
  num_cores: number;
  step_count: number;
  w_flag: boolean;
  u_flag: boolean;
  data_epoch: number;
  u_flag_bounces: number;
  cache_scans: number;
  handoffs_keeping_w: number;
  backoff_spins: number;
  race_detected: boolean;
  stale_detected: boolean;
  violation_reason: string | null;
  last_event: string;
  cores: CoreSnapshot[];
}

type ReplayAction =
  | { type: 'dispatch'; core: number; intent: 'read' | 'write' }
  | { type: 'upgrade'; core: number }
  | { type: 'step'; core: number };

interface Script {
  id: string;
  title: string;
  description: string;
  actions: ReplayAction[];
}

const SCRIPT_STYLE: Record<string, string> = {
  racy: 'bg-cyan-500/15 border-cyan-500/50 text-cyan-300 hover:bg-cyan-500/25',
  starve: 'bg-amber-500/15 border-amber-500/50 text-amber-300 hover:bg-amber-500/25',
  redo: 'bg-emerald-500/15 border-emerald-500/50 text-emerald-300 hover:bg-emerald-500/25',
};

export default function App() {
  const simRef = useRef<WasmLockSim | null>(null);
  const timerRef = useRef<number | null>(null);

  const [ready, setReady] = useState(false);
  const [coreCount, setCoreCount] = useState<4 | 40>(4);
  const [snap, setSnap] = useState<SimSnapshot | null>(null);
  const [scripts, setScripts] = useState<Script[]>([]);
  const [replay, setReplay] = useState<Script | null>(null);

  const syncSnapshot = () => {
    if (simRef.current) {
      setSnap(simRef.current.snapshot() as SimSnapshot);
    }
  };

  useEffect(() => {
    init().then(() => {
      simRef.current = new WasmLockSim(4);
      setScripts(WasmLockSim.scripts() as Script[]);
      setReady(true);
      syncSnapshot();
    });
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
    };
  }, []);

  const stopReplay = () => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    setReplay(null);
  };

  const handleReset = (cores: 4 | 40) => {
    stopReplay();
    setCoreCount(cores);
    if (simRef.current) {
      simRef.current.reset(cores);
      syncSnapshot();
    }
  };

  const runAction = (action: ReplayAction) => {
    const sim = simRef.current;
    if (!sim) return;
    if (action.type === 'dispatch') {
      sim.dispatch(action.core, action.intent);
    } else if (action.type === 'upgrade') {
      sim.request_upgrade(action.core);
    } else {
      sim.step_core(action.core);
    }
    syncSnapshot();
  };

  const playScript = (script: Script) => {
    handleReset(4);
    setReplay(script);
    let idx = 0;
    timerRef.current = window.setInterval(() => {
      if (idx >= script.actions.length) {
        if (timerRef.current) window.clearInterval(timerRef.current);
        timerRef.current = null;
        return;
      }
      runAction(script.actions[idx]);
      idx += 1;
    }, 320);
  };

  if (!ready || !snap) {
    return (
      <div className="min-h-screen flex items-center justify-center text-cyan-400">
        Initializing Rust WebAssembly SeLockV2 runtime...
      </div>
    );
  }

  // R[] is packed (1 byte per core) next to W and U; the CLH queue uses 64 B lines.
  const l1Bytes = 64 * (Math.ceil((snap.num_cores + 2) / 64) + 2 + 3 * snap.num_cores) + 64;
  const l1Pct = ((l1Bytes / 32768) * 100).toFixed(1);

  return (
    <div className="min-h-screen p-6 max-w-7xl mx-auto space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h1 className="text-xl font-bold text-cyan-400 tracking-tight">
            SE_Lock v2 :: Hand-Drawn V2 Design Visualizer
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Live <code className="text-cyan-300">SeLockV2&lt;u64, {snap.num_cores}&gt;</code> compiled to{' '}
            <code className="text-cyan-300">wasm32-unknown-unknown</code> • Footprint: about {l1Bytes} B ({l1Pct}% of
            32 KB L1D) • sequentially consistent stepping (weak-memory flaws: see Loom tests)
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {([4, 40] as const).map((n) => (
            <button
              key={n}
              onClick={() => handleReset(n)}
              className={`px-3 py-1.5 rounded text-xs font-semibold border ${
                coreCount === n
                  ? 'bg-cyan-500/20 border-cyan-400 text-cyan-300'
                  : 'border-slate-700 text-slate-400 hover:border-slate-500'
              }`}
            >
              {n === 4 ? '4 Cores (RPi 4B)' : '40 Cores (Many-Core L1D)'}
            </button>
          ))}
          <button
            onClick={() => handleReset(coreCount)}
            className="px-3 py-1.5 rounded text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700"
          >
            Reset
          </button>
        </div>
      </header>

      <section className="space-y-2 bg-slate-900/80 border border-slate-800 rounded-lg p-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-slate-400 uppercase tracking-wider mr-1">Replays:</span>
            {scripts.map((s) => (
              <button
                key={s.id}
                onClick={() => playScript(s)}
                className={`px-3 py-1.5 rounded text-xs font-semibold border ${SCRIPT_STYLE[s.id] ?? ''}`}
              >
                ▶ {s.title}
              </button>
            ))}
            {replay && (
              <button
                onClick={stopReplay}
                className="px-2.5 py-1 rounded text-xs bg-slate-800 text-slate-300 border border-slate-600"
              >
                Stop
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs">
            <span>
              Step: <strong className="text-cyan-300">{snap.step_count}</strong>
            </span>
            <span>
              Data Epoch: <strong className="text-emerald-400">{snap.data_epoch}</strong>
            </span>
            <span>
              U-Bounces: <strong className="text-amber-400">{snap.u_flag_bounces}</strong>
            </span>
            <span>
              R[] Scans: <strong className="text-cyan-300">{snap.cache_scans}</strong>
            </span>
            <span>
              Hand-offs keeping W=1: <strong className="text-rose-300">{snap.handoffs_keeping_w}</strong>
            </span>
            <span>
              Back-off spins: <strong className="text-amber-300">{snap.backoff_spins}</strong>
            </span>
          </div>
        </div>
        {replay && <p className="text-xs text-slate-400">{replay.description}</p>}
      </section>

      {snap.violation_reason ? (
        <div className="p-4 rounded-lg bg-rose-950/80 border-2 border-rose-500 text-rose-200 text-sm font-bold animate-pulse">
          ⚠ {snap.violation_reason}
          <div className="text-xs font-normal mt-1 text-rose-300">{snap.last_event}</div>
        </div>
      ) : (
        <div className="p-3 rounded-lg bg-slate-900/60 border border-slate-800 text-xs text-cyan-300">
          <span className="text-slate-500 mr-2">[TRACE]</span>
          {snap.last_event}
        </div>
      )}

      <section className="space-y-3">
        <h2 className="text-xs uppercase tracking-wider text-slate-400">
          Shared State: packed R[0..N-1], W, U (as drawn) and the CLH writer queue
        </h2>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <div
            className={`p-3 rounded-lg border transition-colors ${
              snap.w_flag ? 'bg-rose-500/20 border-rose-400 text-rose-200' : 'bg-slate-900 border-slate-800 text-slate-400'
            }`}
          >
            <div className="text-[10px] uppercase text-slate-400">Same line as R[]</div>
            <div className="text-sm font-bold mt-0.5">W (head writer)</div>
            <div className="text-xs mt-1">{snap.w_flag ? '1 (WRITER HEAD)' : '0'}</div>
          </div>

          <div
            className={`p-3 rounded-lg border transition-colors ${
              snap.u_flag ? 'bg-amber-500/20 border-amber-400 text-amber-200' : 'bg-slate-900 border-slate-800 text-slate-400'
            }`}
          >
            <div className="text-[10px] uppercase text-slate-400">Same line as R[]</div>
            <div className="text-sm font-bold mt-0.5">U (upgrader)</div>
            <div className="text-xs mt-1">{snap.u_flag ? '1 (UPGRADE WON)' : '0'}</div>
          </div>

          <div className="p-3 rounded-lg border bg-slate-900 border-slate-800 text-slate-300">
            <div className="text-[10px] uppercase text-slate-400">CLH Writer Queue</div>
            <div className="text-sm font-bold mt-0.5">FIFO, spin on predecessor</div>
            <div className="text-xs mt-1 text-cyan-400">{3 * snap.num_cores + 2} × 64B lines</div>
          </div>

          <div className="p-3 rounded-lg border bg-slate-900 border-emerald-500/40 text-emerald-300">
            <div className="text-[10px] uppercase text-slate-400">Protected Kernel State</div>
            <div className="text-sm font-bold mt-0.5">UnsafeCell&lt;u64&gt;</div>
            <div className="text-xs mt-1">Capability Epoch = {snap.data_epoch}</div>
          </div>
        </div>

        <div className="grid grid-cols-4 sm:grid-cols-8 lg:grid-cols-10 gap-2 pt-1">
          {snap.cores.map((c) => (
            <div
              key={c.id}
              className={`p-2 rounded border text-center transition-all ${
                c.reader_slot
                  ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200 shadow-[0_0_12px_rgba(6,182,212,0.25)]'
                  : 'bg-slate-900/70 border-slate-800 text-slate-500'
              }`}
            >
              <div className="text-[10px]">R[{c.id}]</div>
              <div className="text-xs font-bold">{c.reader_slot ? '1' : '0'}</div>
            </div>
          ))}
        </div>
      </section>

      <section className="space-y-3">
        <h2 className="text-xs uppercase tracking-wider text-slate-400">
          Per-Core V2 State Machines &amp; Critical Section Occupancy
        </h2>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {snap.cores.slice(0, coreCount === 4 ? 4 : 8).map((c) => (
            <div
              key={c.id}
              className={`p-3.5 rounded-lg border flex flex-col justify-between gap-3 ${
                c.in_cs
                  ? c.is_writing
                    ? 'bg-rose-950/30 border-rose-500/70'
                    : 'bg-cyan-950/30 border-cyan-500/70'
                  : 'bg-slate-900/90 border-slate-800'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="px-2 py-0.5 rounded bg-slate-800 text-cyan-400 text-xs font-bold">Core {c.id}</span>
                  <span className="text-xs font-semibold text-slate-200">{c.pc_label}</span>
                </div>
                <div className="flex items-center gap-2 text-[11px]">
                  {c.in_cs && (
                    <span
                      className={`px-2 py-0.5 rounded font-bold ${
                        c.is_writing ? 'bg-rose-500 text-white' : 'bg-cyan-500 text-slate-950'
                      }`}
                    >
                      {c.is_writing ? 'IN CS (WRITE)' : 'IN CS (READ)'}
                    </span>
                  )}
                  {c.stale_capability && (
                    <span className="px-2 py-0.5 rounded font-bold bg-amber-500 text-slate-950">STALE</span>
                  )}
                  <span className="text-slate-400">
                    Epoch: <strong className="text-slate-200">{c.observed_epoch ?? '—'}</strong>
                  </span>
                  <span className="text-slate-500">spins {c.spins}</span>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  onClick={() => runAction({ type: 'dispatch', core: c.id, intent: 'read' })}
                  className="px-2.5 py-1 rounded text-xs bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-300 border border-cyan-500/40"
                >
                  Enter (read)
                </button>
                <button
                  onClick={() => runAction({ type: 'upgrade', core: c.id })}
                  className="px-2.5 py-1 rounded text-xs bg-amber-500/15 hover:bg-amber-500/25 text-amber-300 border border-amber-500/40"
                >
                  Upgrade
                </button>
                <button
                  onClick={() => runAction({ type: 'dispatch', core: c.id, intent: 'write' })}
                  className="px-2.5 py-1 rounded text-xs bg-rose-500/15 hover:bg-rose-500/25 text-rose-300 border border-rose-500/40"
                >
                  Queue Write
                </button>
                <button
                  onClick={() => runAction({ type: 'step', core: c.id })}
                  className="ml-auto px-3 py-1 rounded text-xs font-bold bg-emerald-500 hover:bg-emerald-400 text-slate-950"
                >
                  Step Core {c.id} →
                </button>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
