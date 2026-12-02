// Nonogram solver: exact DP line solving to a fixpoint, full probing
// (every unknown cell tried both ways; a contradiction forces the other
// value and adopts that trial's propagated grid; cells both trials agree
// on are set), and depth-first search branching on the most constrained
// line's first unknown cell. Deterministic: fixed work budgets counted in
// line solves, never the wall clock; no randomness, no clock reads.
// Budgets by puzzle size (max side): <=30: 50k, <=50: 400k, else 40k work.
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

function solvePuzzle(p, budget) {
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
  return { solved: false, grid: bestGrid };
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
for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const r = solvePuzzle(p, budgetFor(p));
  const lines = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += r.grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
