// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Own implementation, written from scratch for this competition:
//   - exact line solving by a forward/backward feasibility DP over each
//     line's block placements (every placement consistent with the known
//     cells is weighed; a cell is forced when all placements agree on it),
//   - propagation of forced cells across rows and columns to a fixed point,
//   - depth-first search over the remaining unknown cells, branching on
//     the most constrained line first, with line solving at every node.
//
// Deterministic: fixed branch order, no clock, no randomness, no network.
// The search is bounded by a counter of line solves (never by wall time),
// so two runs always write the same bytes. A puzzle that exhausts its
// work budget is answered with its partial grid (unknown cells empty),
// which is valid output worth 0 for that instance but never breaks the
// other instances.
//
// SPDX-License-Identifier: MIT

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'over';

/** Shared work accounting: every line solve costs one unit. */
interface Work {
  used: number;
  limit: number;
  /** Line solves spent when the current instance started. */
  instanceStart: number;
  /** Most line solves one instance may spend, so a hard puzzle cannot
   * starve the rest of the set. */
  perInstance: number;
}

/** True when either the set budget or this instance's budget is spent. */
function workOver(work: Work): boolean {
  return work.used > work.limit || work.used - work.instanceStart > work.perInstance;
}

/**
 * Scratch space for one line solve, reused across calls so the solver
 * allocates almost nothing while searching. Sized for the largest line
 * the competition can draw (70 cells) and its largest clue list.
 */
class LineWork {
  // pre[j * stride + i]: blocks 0..j-1 fit inside cells [0, i).
  // suf[j * stride + i]: blocks j..k-1 fit inside cells [i, L).
  pre: Uint8Array;
  suf: Uint8Array;
  emptyPref: Int32Array;
  fillPref: Int32Array;
  canFill: Uint8Array;
  canEmpty: Uint8Array;
  diff: Int32Array;
  line: Int8Array;
  out: Int8Array;

  constructor(maxLen: number, maxBlocks: number) {
    const stride = maxLen + 1;
    this.pre = new Uint8Array((maxBlocks + 1) * stride);
    this.suf = new Uint8Array((maxBlocks + 1) * stride);
    this.emptyPref = new Int32Array(maxLen + 1);
    this.fillPref = new Int32Array(maxLen + 1);
    this.canFill = new Uint8Array(maxLen);
    this.canEmpty = new Uint8Array(maxLen);
    this.diff = new Int32Array(maxLen + 1);
    this.line = new Int8Array(maxLen);
    this.out = new Int8Array(maxLen);
  }
}

/**
 * Solve one line exactly. `cells` holds the line's current values
 * (UNKNOWN / FILLED / EMPTY) and `clue` its block lengths. Writes every
 * cell all consistent placements agree on into `out` (other cells stay
 * UNKNOWN) and returns false when no placement fits at all.
 *
 * Feasibility tables:
 *   pre[j][i] -- the first j blocks fit in the prefix [0, i)
 *   suf[j][i] -- blocks j..k-1 fit in the suffix [i, L)
 * A cell may be empty when some split of the blocks leaves it out, and
 * may be filled when some block placement covers it. Both tables are
 * built from prefix counts of known EMPTY / FILLED cells, so every
 * "does this span hold a known cell of the wrong kind" test is O(1).
 */
function solveLine(
  cells: Int8Array,
  clue: Clue,
  out: Int8Array,
  w: LineWork,
): boolean {
  const L = cells.length;
  const k = clue.length;
  const stride = L + 1;
  const { pre, suf, emptyPref, fillPref, canFill, canEmpty, diff } = w;

  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
    fillPref[i + 1] = fillPref[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyPref[b] - emptyPref[a] === 0;
  const noFilled = (a: number, b: number): boolean => fillPref[b] - fillPref[a] === 0;

  // Prefix feasibility: no block placed yet fits a prefix with no FILLED.
  pre[0] = 1;
  for (let i = 1; i <= L; i++) pre[i] = pre[i - 1] && cells[i - 1] !== FILLED ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * stride;
    pre[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      // Cell i-1 left empty: first j blocks already fit before it.
      if (pre[base + i - 1] === 1 && cells[i - 1] !== FILLED) ok = 1;
      // Block j-1 ends exactly at i.
      const s = i - len;
      if (ok === 0 && s >= 0 && noEmpty(s, i)) {
        if (j === 1) {
          if (pre[s] === 1) ok = 1;
        } else if (s >= 1 && cells[s - 1] !== FILLED && pre[(j - 1) * stride + s - 1] === 1) {
          ok = 1;
        }
      }
      pre[base + i] = ok;
    }
  }
  if (pre[k * stride + L] !== 1) return false;

  // Suffix feasibility, built from the right.
  const kBase = k * stride;
  suf[kBase + L] = 1;
  for (let i = L - 1; i >= 0; i--) {
    suf[kBase + i] = suf[kBase + i + 1] === 1 && cells[i] !== FILLED ? 1 : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * stride;
    suf[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      // Cell i left empty: blocks j.. fit after it.
      if (cells[i] !== FILLED && suf[base + i + 1] === 1) ok = 1;
      // Block j starts exactly at i.
      const e = i + len;
      if (ok === 0 && e <= L && noEmpty(i, e)) {
        if (j === k - 1) {
          if (suf[kBase + e] === 1) ok = 1;
        } else if (e < L && cells[e] !== FILLED && suf[(j + 1) * stride + e + 1] === 1) {
          ok = 1;
        }
      }
      suf[base + i] = ok;
    }
  }

  // A cell may be empty when the blocks split around it -- and only
  // when it is not already known filled.
  for (let c = 0; c < L; c++) {
    let e = 0;
    if (cells[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (pre[j * stride + c] === 1 && suf[j * stride + c + 1] === 1) {
          e = 1;
          break;
        }
      }
    }
    canEmpty[c] = e;
  }

  // A cell may be filled when some block placement covers it. Mark each
  // valid placement's span in a difference array, then sweep it once.
  diff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const leftOk =
        j === 0
          ? pre[s] === 1
          : s >= 1 && cells[s - 1] !== FILLED && pre[j * stride + s - 1] === 1;
      if (!leftOk) continue;
      const e = s + len;
      const rightOk =
        j === k - 1
          ? suf[kBase + e] === 1
          : e < L && cells[e] !== FILLED && suf[(j + 1) * stride + e + 1] === 1;
      if (!rightOk) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    canFill[c] = run > 0 ? 1 : 0;
  }

  for (let c = 0; c < L; c++) {
    const f = canFill[c] === 1;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/** Does a finished grid satisfy every clue? Used as the final check. */
function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const blocksOf = (get: (i: number) => number, n: number, clue: Clue): boolean => {
    const got: number[] = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === FILLED) run++;
      else if (run > 0) {
        got.push(run);
        run = 0;
      }
    }
    if (run > 0) got.push(run);
    return got.length === clue.length && got.every((v, i) => v === clue[i]);
  };
  for (let y = 0; y < H; y++) {
    if (!blocksOf((x) => grid[y * W + x]!, W, p.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!blocksOf((y) => grid[y * W + x]!, H, p.cols[x]!)) return false;
  }
  return true;
}

/**
 * Propagate forced cells to a fixed point. `grid` is changed in place.
 * Rows and columns are re-solved only while they are dirty (a neighbour
 * changed), so a pass costs one line solve per touched line. The caller
 * supplies the initial dirty flags: all lines dirty for a fresh start,
 * or just one row and one column when a single cell was set (a trial).
 */
function propagate(
  p: Puzzle,
  grid: Int8Array,
  work: Work,
  lw: LineWork,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
): Status {
  const { width: W, height: H } = p;
  const rowCells = lw.line;
  const rowOut = lw.out;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (rowDirty[y] !== 1) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        const v = grid[y * W + x]!;
        rowCells[x] = v;
        if (v === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      work.used++;
      if (workOver(work)) return 'over';
      if (!solveLine(rowCells.subarray(0, W), p.rows[y]!, rowOut, lw)) {
        return 'contradiction';
      }
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowCells[x]) {
          grid[y * W + x] = rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (colDirty[x] !== 1) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x]!;
        rowCells[y] = v;
        if (v === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      work.used++;
      if (workOver(work)) return 'over';
      if (!solveLine(rowCells.subarray(0, H), p.cols[x]!, rowOut, lw)) {
        return 'contradiction';
      }
      for (let y = 0; y < H; y++) {
        if (rowOut[y] !== rowCells[y]) {
          grid[y * W + x] = rowOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(p, grid) ? 'solved' : 'contradiction';
}

/**
 * Single-cell probing on a grid already at a propagation fixed point.
 * Every unknown cell is tried filled and empty (each trial propagated
 * from just that cell's row and column); a value that contradicts is
 * ruled out, and cells both trials agree on are kept. Passes repeat
 * until one changes nothing. `grid` is changed in place.
 */
function probe(p: Puzzle, grid: Int8Array, work: Work, lw: LineWork): Status {
  const { width: W, height: H } = p;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  let passes = 0;
  for (let pass = true; pass; ) {
    pass = false;
    if (++passes > 4) break;
    let changed = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      const t1 = grid.slice();
      t1[cell] = FILLED;
      rowDirty.fill(0);
      colDirty.fill(0);
      rowDirty[y] = 1;
      colDirty[x] = 1;
      const s1 = propagate(p, t1, work, lw, rowDirty, colDirty);
      if (s1 === 'solved') {
        grid.set(t1);
        return 'solved';
      }
      if (s1 === 'over' || workOver(work)) return 'over';
      const t2 = grid.slice();
      t2[cell] = EMPTY;
      rowDirty.fill(0);
      colDirty.fill(0);
      rowDirty[y] = 1;
      colDirty[x] = 1;
      const s2 = propagate(p, t2, work, lw, rowDirty, colDirty);
      if (s2 === 'solved') {
        grid.set(t2);
        return 'solved';
      }
      if (s2 === 'over' || workOver(work)) return 'over';
      if (s1 === 'contradiction' && s2 === 'contradiction') return 'contradiction';
      if (s1 === 'contradiction') {
        grid.set(t2);
        changed = true;
      } else if (s2 === 'contradiction') {
        grid.set(t1);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && t1[i] !== UNKNOWN && t1[i] === t2[i]) {
            grid[i] = t1[i];
            changed = true;
          }
        }
      }
    }
    if (changed) {
      rowDirty.fill(1);
      colDirty.fill(1);
      const st = propagate(p, grid, work, lw, rowDirty, colDirty);
      if (st !== 'stuck') return st;
      pass = true;
    }
  }
  return 'stuck';
}

/**
 * The unknown cell to branch on: the first unknown cell of the row or
 * column with the fewest unknown cells. The most constrained line pins
 * the search down fastest; ties go to rows, then to the earliest cell,
 * so the order is fixed.
 */function branchCell(p: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

/**
 * Depth-first search for one solution. `grid` is changed in place and
 * holds the solution when this returns true. `depth` caps the guess
 * chain so a pathological puzzle cannot overflow the call stack.
 * Shallow nodes probe first: single-cell probing often settles what
 * plain propagation leaves, so the tree stays small.
 */
const PROBE_MAX_DEPTH = 2;

function search(
  p: Puzzle,
  grid: Int8Array,
  work: Work,
  lw: LineWork,
  depth: number,
): boolean {
  const { width: W, height: H } = p;
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  let status = propagate(p, grid, work, lw, rowDirty, colDirty);
  if (status === 'solved') return true;
  if (status !== 'stuck') return false;
  if (depth <= PROBE_MAX_DEPTH) {
    status = probe(p, grid, work, lw);
    if (status === 'solved') return true;
    if (status !== 'stuck') return false;
  }
  if (depth >= 2000) return false;
  const cell = branchCell(p, grid);
  if (cell < 0) return false;
  for (const value of [FILLED, EMPTY]) {
    const trial = grid.slice();
    trial[cell] = value;
    if (search(p, trial, work, lw, depth + 1)) {
      grid.set(trial);
      return true;
    }
    if (workOver(work)) return false;
  }
  return false;
}

/** Largest clue list of a puzzle, for sizing the scratch space. */
function maxBlocks(p: Puzzle): number {
  let m = 0;
  for (const c of p.rows) m = Math.max(m, c.length);
  for (const c of p.cols) m = Math.max(m, c.length);
  return m;
}

/** Solve one puzzle; returns the grid (unknown cells left as EMPTY). */
function solvePuzzle(p: Puzzle, work: Work): Int8Array {
  const grid = new Int8Array(p.width * p.height);
  const lw = new LineWork(Math.max(p.width, p.height), maxBlocks(p));
  work.instanceStart = work.used;
  if (p.width * p.height > 3000) {
    // Large, loosely constrained puzzles: propagation leaves almost every
    // cell undecided, and neither probing nor backtracking cracks them
    // within any sane budget (see PROGRESS.md). So spend almost nothing
    // here: propagate once, and only search when propagation nearly
    // finished the puzzle anyway, with a small budget.
    const rowDirty = new Uint8Array(p.height).fill(1);
    const colDirty = new Uint8Array(p.width).fill(1);
    const status = propagate(p, grid, work, lw, rowDirty, colDirty);
    if (status === 'solved') return grid;
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    if (unknown > 300) return grid;
    const saved = work.perInstance;
    work.perInstance = 50000;
    search(p, grid, work, lw, 0);
    work.perInstance = saved;
    return grid;
  }
  search(p, grid, work, lw, 0);
  return grid;
}

/** Read puzzle.txt: "<width> <height>", then row clues, then column clues. */
function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): Clue =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) {
      row += grid[y * p.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// One work budget for the whole set, counted in line solves: a single
// puzzle may not eat the set. Sized far above what the practice set
// needs (see PROGRESS.md); a puzzle that exceeds it is answered with
// its partial grid instead of timing the whole run out.
const work: Work = { used: 0, limit: 4000000, instanceStart: 0, perInstance: 600000 };

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle, work);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
