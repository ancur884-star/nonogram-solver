// Nonogram solver v5: DnC/RRR first (Elser's divide-and-concur; per-line
// min-cost placement DP + Douglas-Rachford iteration), then the v4 exact
// solver (DP line solving to a fixpoint, full probing, DFS, and a
// MiniSat-style CDCL SAT fallback for unsolved mediums) for the puzzles
// RRR misses. Bigs (max side >= 60) get two RRR attempts
// (beta 0.8/4000 iters seed 0, beta 0.7/2000 iters seed 1); smalls/mediums
// get one RRR attempt (beta 0.8/2000 iters) then the exact fallback.
// Deterministic: fixed iteration/work budgets, fixed-seed init, no wall
// clock, no randomness, no clock reads.
// Unsolved puzzles still write a valid-format grid (unknowns as '.').
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// Solve one line exactly: cells (0/1/2) against block lengths `clue`.
// Writes forced values into `out`. False on contradiction.
function solveLine(line, clue, out, sc) {
  const L = line.length, k = clue.length;
  const fwd = sc.fwd, bwd = sc.bwd, pe = sc.pe, pf = sc.pf;
  for (let i = 0; i < L; i++) {
    pe[i + 1] = pe[i] + (line[i] === EMPTY ? 1 : 0);
    pf[i + 1] = pf[i] + (line[i] === FILLED ? 1 : 0);
  }
  const W1 = L + 1;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  const W2 = L + 2;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let i = 0; i <= L; i++) fwd[i] = pf[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && pe[i] - pe[s] === 0) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const pfL = pf[L];
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = pfL - pf[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && pe[e] - pe[i] === 0) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = sc.canEmpty;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { canEmpty[c] = 0; continue; }
    let ce = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { ce = 1; break; }
    }
    canEmpty[c] = ce;
  }
  const fillMark = sc.fillMark;
  fillMark.fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (pe[s + len] - pe[s] !== 0) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0, e = canEmpty[c] === 1;
    if (line[c] === EMPTY && f) return false;
    if (line[c] === FILLED && !f) return false;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

function makeScratch(W, H) {
  const maxL = Math.max(W, H), maxK = Math.ceil(maxL / 2) + 1;
  return {
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    pe: new Int32Array(maxL + 1), pf: new Int32Array(maxL + 1),
    canEmpty: new Uint8Array(maxL), fillMark: new Int32Array(maxL + 1),
    rowBuf: new Int8Array(W), rowOut: new Int8Array(W),
    colBuf: new Int8Array(H), colOut: new Int8Array(H),
  };
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p, grid) {
  const { width: W, height: H, rows, cols } = p;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = new Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

// Line-solve the grid to a fixpoint, in place. work is a {n} counter of
// line solves; stops early when work.n exceeds budget.
function propagate(p, grid, sc, work, budget, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = p;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const { rowBuf, rowOut, colBuf, colOut } = sc;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work.n > budget) return 'stuck';
      if (!solveLine(rowBuf, rows[y], rowOut, sc)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work.n > budget) return 'stuck';
      if (!solveLine(colBuf, cols[x], colOut, sc)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function countUnknown(grid) {
  let n = 0;
  for (const c of grid) if (c === UNKNOWN) n++;
  return n;
}

// The undecided line (row or column) with the fewest unknown cells.
function mostConstrainedLine(p, grid) {
  const { width: W, height: H } = p;
  let best = null;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && (!best || n < best.count)) best = { first, count: n };
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && (!best || n < best.count)) best = { first, count: n };
  }
  return best;
}

function solvePuzzle(p, budget, cdclBudget) {
  const { width: W, height: H } = p;
  const sc = makeScratch(W, H);
  const work = { n: 0 };
  let aborted = false, solvedGrid = null;
  let bestGrid = null;

  function trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H); dr[(cell / W) | 0] = 1;
    const dc = new Uint8Array(W); dc[cell % W] = 1;
    const w = { n: 0 };
    const s = propagate(p, g, sc, w, budget - work.n, dr, dc);
    work.n += w.n;
    return { status: s, grid: g };
  }

  function probePhase(grid) {
    for (let pass = 0; pass < 10; pass++) {
      if (work.n > budget) { aborted = true; return 'aborted'; }
      let changed = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (work.n > budget) { aborted = true; return 'aborted'; }
        const a = trial(grid, cell, FILLED);
        if (a.status === 'solved') { solvedGrid = a.grid; return 'solved'; }
        const b = trial(grid, cell, EMPTY);
        if (b.status === 'solved') { solvedGrid = b.grid; return 'solved'; }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') { grid.set(b.grid); changed = true; continue; }
        if (b.status === 'contradiction') { grid.set(a.grid); changed = true; continue; }
        let agreed = 0;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            agreed++;
          }
        }
        if (agreed > 0) {
          const w = { n: 0 };
          const s = propagate(p, grid, sc, w, budget - work.n);
          work.n += w.n;
          if (s === 'solved') { solvedGrid = grid; return 'solved'; }
          if (s === 'contradiction') return 'contradiction';
          changed = true;
        }
      }
      if (!changed) return 'stuck';
    }
    return 'stuck';
  }

  function dfs(grid, depth) {
    if (solvedGrid || aborted) return;
    if (work.n > budget) { aborted = true; return; }
    const ps = probePhase(grid);
    if (ps === 'solved') return;
    if (ps === 'contradiction' || ps === 'aborted') return;
    const line = mostConstrainedLine(p, grid);
    if (!line) { solvedGrid = grid; return; }
    const cell = line.first;
    for (const v of [FILLED, EMPTY]) {
      if (solvedGrid || aborted) return;
      const t = trial(grid, cell, v);
      if (t.status === 'contradiction') continue;
      if (t.status === 'solved') { solvedGrid = t.grid; return; }
      if (work.n > budget) { aborted = true; return; }
      if (!bestGrid || countUnknown(t.grid) < countUnknown(bestGrid)) bestGrid = t.grid;
      dfs(t.grid, depth + 1);
    }
  }

  const grid0 = new Int8Array(W * H);
  const s0 = propagate(p, grid0, sc, work, budget);
  if (s0 === 'solved') return { solved: true, grid: grid0 };
  if (s0 === 'contradiction') return { solved: false, grid: grid0 };
  bestGrid = grid0;
  dfs(grid0, 0);
  if (solvedGrid) return { solved: true, grid: solvedGrid };
  // CDCL fallback for unsolved mediums (max side <= 50), at most
  // cdclBudget.maxCalls times per set, 12,000-conflict budget each.
  // Bigs are skipped: the CDCL is too slow there (minutes per puzzle).
  if (cdclBudget && Math.max(W, H) <= 50 && cdclBudget.calls < cdclBudget.maxCalls) {
    cdclBudget.calls++;
    const cnf = encodePuzzle(p);
    if (cnf) {
      const cr = solveCDCL(cnf.nvars, cnf.clauses, { maxConflicts: 12000 });
      if (cr.status === 'sat') {
        const grid = new Int8Array(W * H);
        for (let y = 0; y < H; y++)
          for (let x = 0; x < W; x++)
            grid[y * W + x] = cr.model[cnf.cellVar(y, x) - 1] === 1 ? FILLED : EMPTY;
        if (verify(p, grid)) return { solved: true, grid };
      }
    }
  }
  return { solved: false, grid: bestGrid };
}

// ---------- SAT fallback (CDCL) for unsolved mediums ----------
// Order+cover encoding (nonosolve's encoding 2). Cell (r,c) is variable
// r*W+c+1. Per line (length n, blocks c[0..k-1]):
//   Y[j][p]: "block j starts at or before p" (monotone, ordered)
//   cover v[j][i] <-> Y[j][i] & ~Y[j][i-c[j]]; cell x[i] <-> OR of covers.
// Returns {nvars, clauses, cellVar} or null if a line is infeasible.
function encodePuzzle(p) {
  const { width: W, height: H } = p;
  const N = W * H;
  const clauses = [];
  let nvars = N;
  const newVar = () => ++nvars;
  const cellVar = (r, c) => r * W + c + 1;

  function encodeLine(n, clue, xv) {
    const k = clue.length;
    if (k === 0) {
      for (let i = 0; i < n; i++) clauses.push([-xv[i]]);
      return true;
    }
    const lo = new Array(k), hi = new Array(k);
    let pos = 0;
    for (let j = 0; j < k; j++) { lo[j] = pos; pos += clue[j] + 1; }
    pos = n;
    for (let j = k - 1; j >= 0; j--) { hi[j] = pos - clue[j]; pos = hi[j] - 1; }
    for (let j = 0; j < k; j++) if (lo[j] > hi[j]) return false;
    const Y = [];
    for (let j = 0; j < k; j++) {
      Y[j] = new Array(n + 1).fill(0);
      for (let pp = lo[j]; pp < hi[j]; pp++) Y[j][pp] = newVar();
    }
    const TRUE = 1e9, FALSE = 0;
    const ylit = (j, pp) => {
      if (pp < lo[j]) return FALSE;
      if (pp >= hi[j]) return TRUE;
      return Y[j][pp];
    };
    const neg = (x) => (x === TRUE ? FALSE : x === FALSE ? TRUE : -x);
    const add = (cl) => {
      const out = [];
      for (const x of cl) {
        if (x === FALSE) continue;
        if (x === TRUE) return;
        out.push(x);
      }
      clauses.push(out);
    };
    for (let j = 0; j < k; j++)
      for (let pp = lo[j]; pp < hi[j]; pp++) add([neg(ylit(j, pp)), ylit(j, pp + 1)]);
    for (let j = 0; j + 1 < k; j++)
      for (let pp = lo[j + 1]; pp <= hi[j + 1]; pp++) add([neg(ylit(j + 1, pp)), ylit(j, pp - clue[j] - 1)]);
    const cov = Array.from({ length: n }, () => []);
    for (let j = 0; j < k; j++) {
      for (let i = lo[j]; i < hi[j] + clue[j]; i++) {
        const a = ylit(j, i), b = neg(ylit(j, i - clue[j]));
        const v = newVar();
        add([-v, a]);
        add([-v, b]);
        add([v, neg(a), neg(b)]);
        add([-v, xv[i]]);
        cov[i].push(v);
      }
    }
    for (let i = 0; i < n; i++) add([-xv[i], ...cov[i]]);
    return true;
  }

  const xv = new Array(Math.max(W, H)).fill(0);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) xv[c] = cellVar(r, c);
    if (!encodeLine(W, p.rows[r], xv)) return null;
  }
  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) xv[r] = cellVar(r, c);
    if (!encodeLine(H, p.cols[c], xv)) return null;
  }
  return { nvars, clauses, cellVar };
}

// Deterministic MiniSat-style CDCL SAT solver (pure JS, no randomness,
// no wall clock - all cutoffs are conflict counts, so two runs on the same
// input produce the same output). Literals (MiniSat style): var v is
// 0-based; lit = 2*v + s, s=0 positive (x_v), s=1 negative (~x_v).
// Input clauses are arrays of DIMACS ints (1-based var, sign by +/-).
// solveCDCL(nvars, dimacsClauses, opts) -> {status:'sat'|'unsat'|'unknown',
//   model?, conflicts, decisions, propagations}
function solveCDCL(nvars, dimacsClauses, opts = {}) {
  const maxConflicts = opts.maxConflicts ?? 100000;
  const clauses = [];
  const toLit = (d) => {
    const v = Math.abs(d) - 1;
    return 2 * v + (d < 0 ? 1 : 0);
  };
  for (const cl of dimacsClauses) {
    if (cl.length === 0) return { status: 'unsat', conflicts: 0, decisions: 0, propagations: 0 };
    const lits = new Int32Array(cl.map(toLit));
    clauses.push({ lits, learnt: false, lbd: 0, activity: 0 });
  }

  const assign = new Int8Array(nvars);
  const level = new Int32Array(nvars);
  const reason = new Int32Array(nvars).fill(-1);
  const phase = new Int8Array(nvars);
  const activity = new Float64Array(nvars);
  const seen = new Uint8Array(nvars);

  const litTrue = (p) => {
    const a = assign[p >> 1];
    return a !== 0 && ((a === 1) === ((p & 1) === 0));
  };
  const litFalse = (p) => {
    const a = assign[p >> 1];
    return a !== 0 && ((a === 1) === ((p & 1) === 1));
  };

  const watches = Array.from({ length: 2 * nvars }, () => []);
  for (let ci = 0; ci < clauses.length; ci++) {
    const lits = clauses[ci].lits;
    if (lits.length > 1) {
      watches[lits[0]].push(ci);
      watches[lits[1]].push(ci);
    }
  }

  const trail = [];
  const trailLim = [];
  let qhead = 0;
  let conflicts = 0, decisions = 0, propagations = 0, restarts = 0;
  let varInc = 1.0;
  const VAR_DECAY = 0.95;

  const heap = [];
  const heapPos = new Int32Array(nvars).fill(-1);
  const inHeap = new Uint8Array(nvars);
  const heapGreater = (a, b) => {
    if (activity[a] !== activity[b]) return activity[a] > activity[b];
    return a < b;
  };
  function heapSwap(i, j) {
    const t = heap[i]; heap[i] = heap[j]; heap[j] = t;
    heapPos[heap[i]] = i; heapPos[heap[j]] = j;
  }
  function heapUp(i) {
    while (i > 0) {
      const par = (i - 1) >> 1;
      if (heapGreater(heap[i], heap[par])) { heapSwap(i, par); i = par; } else break;
    }
  }
  function heapDown(i) {
    for (;;) {
      const l = 2 * i + 1, r = l + 1;
      let m = i;
      if (l < heap.length && heapGreater(heap[l], heap[m])) m = l;
      if (r < heap.length && heapGreater(heap[r], heap[m])) m = r;
      if (m === i) break;
      heapSwap(i, m); i = m;
    }
  }
  function heapPush(v) {
    if (inHeap[v]) return;
    inHeap[v] = 1;
    heapPos[v] = heap.length;
    heap.push(v);
    heapUp(heap.length - 1);
  }
  function heapPop() {
    while (heap.length > 0) {
      const v = heap[0];
      const last = heap.pop();
      inHeap[v] = 0; heapPos[v] = -1;
      if (heap.length > 0) {
        heap[0] = last; heapPos[last] = 0;
        heapDown(0);
      }
      if (assign[v] === 0) return v;
    }
    return -1;
  }
  function heapUpdate(v) {
    if (inHeap[v]) heapUp(heapPos[v]);
  }
  for (let v = 0; v < nvars; v++) heapPush(v);

  function enqueue(p, rsn) {
    const v = p >> 1;
    if (assign[v] !== 0) return litTrue(p);
    assign[v] = (p & 1) === 0 ? 1 : -1;
    level[v] = trailLim.length;
    reason[v] = rsn;
    phase[v] = (p & 1) === 0 ? 1 : 0;
    trail.push(p);
    if (inHeap[v]) { inHeap[v] = 0; heapPos[v] = -1; }
    return true;
  }

  function propagate() {
    let confl = -1;
    while (qhead < trail.length) {
      const p = trail[qhead++];
      propagations++;
      const falseLit = p ^ 1;
      const ws = watches[falseLit];
      let i = 0, j = 0;
      while (i < ws.length) {
        const ci = ws[i];
        const cl = clauses[ci];
        const lits = cl.lits;
        if (lits[0] === falseLit) { lits[0] = lits[1]; lits[1] = falseLit; }
        if (litTrue(lits[0])) { ws[j++] = ci; i++; continue; }
        let found = -1;
        for (let k = 2; k < lits.length; k++) {
          if (!litFalse(lits[k])) { found = k; break; }
        }
        if (found !== -1) {
          lits[1] = lits[found];
          lits[found] = falseLit;
          watches[lits[1]].push(ci);
          i++;
          continue;
        }
        ws[j++] = ci;
        i++;
        if (litFalse(lits[0])) { confl = ci; break; }
        if (!enqueue(lits[0], ci)) { confl = ci; break; }
      }
      while (i < ws.length) ws[j++] = ws[i++];
      ws.length = j;
      if (confl !== -1) {
        qhead = trail.length;
        return confl;
      }
    }
    return -1;
  }

  function backtrack(toLevel) {
    while (trailLim.length > toLevel) {
      const start = trailLim.pop();
      for (let i = trail.length - 1; i >= start; i--) {
        const v = trail[i] >> 1;
        assign[v] = 0;
        level[v] = 0;
        reason[v] = -1;
        heapPush(v);
      }
      trail.length = start;
    }
    qhead = trail.length;
  }

  function bumpVar(v) {
    activity[v] += varInc;
    if (activity[v] > 1e100) {
      for (let i = 0; i < nvars; i++) activity[i] *= 1e-100;
      varInc *= 1e-100;
    }
    heapUpdate(v);
  }

  function analyze(confl) {
    const learnt = [];
    let idx = trail.length - 1;
    let p = -1;
    let pathC = 0;
    do {
      const cl = clauses[confl];
      const lits = cl.lits;
      for (let k = (p === -1 ? 0 : 1); k < lits.length; k++) {
        const q = lits[k];
        const v = q >> 1;
        if (assign[v] === 0) continue;
        if (!seen[v] && level[v] > 0) {
          bumpVar(v);
          seen[v] = 1;
          if (level[v] === trailLim.length) pathC++;
          else learnt.push(q);
        }
      }
      while (idx >= 0) {
        const q = trail[idx--];
        if (seen[q >> 1]) break;
      }
      p = trail[idx + 1];
      confl = reason[p >> 1];
      seen[p >> 1] = 0;
      pathC--;
    } while (pathC > 0);
    learnt.unshift(p ^ 1);
    for (const q of learnt) seen[q >> 1] = 0;
    const lbd = new Set(learnt.map((q) => level[q >> 1])).size;
    let backLevel = 0;
    if (learnt.length > 1) {
      let maxI = 1;
      for (let i = 2; i < learnt.length; i++) {
        if (level[learnt[i] >> 1] > level[learnt[maxI] >> 1]) maxI = i;
      }
      const tmp = learnt[1]; learnt[1] = learnt[maxI]; learnt[maxI] = tmp;
      backLevel = level[learnt[1] >> 1];
    }
    return { backLevel, learnt, lbd };
  }

  function luby(i) {
    let k = 1;
    while ((1 << k) - 1 < i) k++;
    if (i === (1 << k) - 1) return 1 << (k - 1);
    return luby(i - (1 << (k - 1)) + 1);
  }

  for (let ci = 0; ci < clauses.length; ci++) {
    const lits = clauses[ci].lits;
    if (lits.length === 1) {
      if (!enqueue(lits[0], -1)) return { status: 'unsat', conflicts: 0, decisions: 0, propagations: 0 };
    }
  }
  let confl = propagate();
  if (confl !== -1) return { status: 'unsat', conflicts: 0, decisions: 0, propagations };

  let nextRestart = 100;
  let restartIdx = 1;
  let reduceTimer = 0;

  while (true) {
    const v = heapPop();
    if (v === -1) {
      return { status: 'sat', model: assign.slice(), conflicts, decisions, propagations, restarts };
    }
    decisions++;
    trailLim.push(trail.length);
    enqueue(phase[v] ? 2 * v : 2 * v + 1, -1);
    for (;;) {
      confl = propagate();
      if (confl === -1) break;
      conflicts++;
      if (conflicts >= maxConflicts) {
        return { status: 'unknown', conflicts, decisions, propagations, restarts };
      }
      if (trailLim.length === 0) return { status: 'unsat', conflicts, decisions, propagations, restarts };
      const { backLevel, learnt, lbd } = analyze(confl);
      varInc /= VAR_DECAY;
      const lits = new Int32Array(learnt);
      const ci = clauses.length;
      clauses.push({ lits, learnt: true, lbd, activity: 0 });
      if (lits.length > 1) {
        watches[lits[0]].push(ci);
        watches[lits[1]].push(ci);
      }
      backtrack(backLevel);
      if (lits.length === 1) {
        if (!enqueue(lits[0], ci)) return { status: 'unsat', conflicts, decisions, propagations, restarts };
      } else {
        enqueue(lits[0], ci);
      }
      if (conflicts >= nextRestart) {
        restarts++;
        backtrack(0);
        nextRestart = conflicts + luby(restartIdx++) * 100;
        break;
      }
      if (++reduceTimer >= 2000) {
        reduceTimer = 0;
        const locked = new Set();
        for (let i = 0; i < trail.length; i++) {
          const r = reason[trail[i] >> 1];
          if (r >= 0 && clauses[r].learnt) locked.add(r);
        }
        const cands = [];
        for (let i = 0; i < clauses.length; i++) {
          if (clauses[i].learnt && !locked.has(i)) cands.push(i);
        }
        cands.sort((a, b) => clauses[b].lbd - clauses[a].lbd);
        const remove = new Set(cands.slice(0, cands.length >> 1));
        if (remove.size > 0) {
          for (const i of remove) clauses[i].deleted = true;
          for (let w = 0; w < watches.length; w++) {
            const ws = watches[w];
            let j = 0;
            for (let k = 0; k < ws.length; k++) if (!clauses[ws[k]].deleted) ws[j++] = ws[k];
            ws.length = j;
          }
        }
      }
    }
  }
}

// ---------- DnC / RRR solver (Elser's divide-and-concur) ----------
// Two real copies per cell (row view R, column view C). PA projects each
// line onto its nearest valid placement (min-cost placement DP); PB
// concurs (averages) the copies. Iteration is Douglas-Rachford / RRR.
// Deterministic: fixed iteration budget, fixed-seed xorshift init (a pure
// function of the puzzle), no wall clock, no randomness.
function puzzleHash(p) {
  let h = 0x811c9dc5;
  const mix = (v) => { h ^= v & 0xff; h = Math.imul(h, 0x01000193); h ^= (v >> 8) & 0xff; h = Math.imul(h, 0x01000193); };
  for (const c of p.rows) for (const v of c) mix(v + 1);
  mix(0x9e37);
  for (const c of p.cols) for (const v of c) mix(v + 1);
  return h >>> 0;
}

function xorshift32(seed) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13; s >>>= 0;
    s ^= s >> 17;
    s ^= s << 5; s >>>= 0;
    return (s >>> 0) / 4294967296;
  };
}

// Nearest valid placement of line values v (length n) under clue blocks.
// Minimizes sum (v_j - b_j)^2 = const + sum over filled cells (1 - 2 v_j).
// DP: G[k][i] = min delta-sum placing first k blocks in first i cells.
// Writes 0/1 into out. Returns false if no placement exists.
function projectLine(v, clue, G, PD, n, out) {
  const m = clue.length;
  const W = n + 1;
  for (let i = 0; i < n; i++) PD[i + 1] = PD[i] + (1 - 2 * v[i]);
  for (let i = 0; i <= n; i++) G[i] = 0;
  for (let k = 1; k <= m; k++) {
    const b = clue[k - 1];
    const base = k * W, prev = (k - 1) * W;
    G[base] = Infinity;
    for (let i = 1; i <= n; i++) {
      let best = G[base + i - 1];
      if (i >= b) {
        let pv;
        if (k === 1) pv = 0;
        else { const j = i - b - 1; pv = j >= 0 ? G[prev + j] : Infinity; }
        if (pv !== Infinity) {
          const cand = pv + (PD[i] - PD[i - b]);
          if (cand < best) best = cand;
        }
      }
      G[base + i] = best;
    }
  }
  if (m > 0 && G[m * W + n] === Infinity) return false;
  out.fill(0);
  let k = m, i = n;
  while (k > 0) {
    const base = k * W;
    if (i <= 0) return false;
    if (G[base + i] === G[base + i - 1]) { i--; continue; }
    const b = clue[k - 1];
    for (let j = i - b; j < i; j++) out[j] = 1;
    if (k === 1) break;
    i = i - b - 1;
    k--;
  }
  return true;
}

// Solve one puzzle with DnC/RRR. Returns {ok, grid, iters}; grid is a
// Float64Array of 0/1 (the agreed row projection) when ok.
function solveDnC(p, beta, maxIter, seedBase) {
  const { width: W, height: H, rows, cols } = p;
  const N = W * H;
  const xR = new Float64Array(N), xC = new Float64Array(N);
  const aR = new Float64Array(N), aC = new Float64Array(N);
  const seed = (puzzleHash(p) ^ (seedBase ?? 0x9e3779b9)) >>> 0;
  const rnd = xorshift32(seed);
  for (let i = 0; i < N; i++) { xR[i] = rnd(); xC[i] = rnd(); }
  const rowSc = rows.map((clue) => ({ clue, G: new Float64Array((clue.length + 1) * (W + 1)), PD: new Float64Array(W + 1) }));
  const colSc = cols.map((clue) => ({ clue, G: new Float64Array((clue.length + 1) * (H + 1)), PD: new Float64Array(H + 1) }));
  const vtmp = new Float64Array(Math.max(W, H));
  const otmp = new Float64Array(Math.max(W, H));
  let it = 0;
  for (; it < maxIter; it++) {
    for (let y = 0; y < H; y++) {
      projectLine(xR.subarray(y * W, (y + 1) * W), rows[y], rowSc[y].G, rowSc[y].PD, W, aR.subarray(y * W, (y + 1) * W));
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) vtmp[y] = xC[y * W + x];
      projectLine(vtmp.subarray(0, H), cols[x], colSc[x].G, colSc[x].PD, H, otmp);
      for (let y = 0; y < H; y++) aC[y * W + x] = otmp[y];
    }
    let agree = true;
    for (let i = 0; i < N; i++) if (aR[i] !== aC[i]) { agree = false; break; }
    if (agree) return { ok: true, grid: aR.slice(), iters: it + 1 };
    for (let i = 0; i < N; i++) {
      const yR = 2 * aR[i] - xR[i];
      const yC = 2 * aC[i] - xC[i];
      const avg = (yR + yC) * 0.5;
      xR[i] += beta * (avg - aR[i]);
      xC[i] += beta * (avg - aC[i]);
    }
  }
  return { ok: false, grid: null, iters: it };
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { width, height, rows: lines.slice(1, 1 + height).map(clue), cols: lines.slice(1 + height, 1 + height + width).map(clue) };
}

function budgetFor(p) {
  const m = Math.max(p.width, p.height);
  if (m <= 30) return 50000;
  if (m <= 50) return 400000;
  return 40000;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const cdclBudget = { calls: 0, maxCalls: 2 };
for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const big = Math.max(p.width, p.height) >= 60;
  let grid = null;
  const attempts = big ? [[0.8, 4000, 0], [0.7, 2000, 1]] : [[0.8, 2000, 0]];
  for (const [beta, maxIter, a] of attempts) {
    const r = solveDnC(p, beta, maxIter, 0x9e3779b9 + a * 0x1000193);
    if (r.ok && verify(p, r.grid)) {
      grid = new Int8Array(p.width * p.height);
      for (let i = 0; i < grid.length; i++) grid[i] = r.grid[i] === 1 ? FILLED : EMPTY;
      break;
    }
  }
  if (!grid && !big) {
    const ex = solvePuzzle(p, budgetFor(p), cdclBudget);
    grid = ex.grid;
  }
  if (!grid) grid = new Int8Array(p.width * p.height);
  const lines = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
