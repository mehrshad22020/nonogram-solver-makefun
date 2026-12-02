// Nonogram solver for make.fun's "Build the best nonogram solver" bounty.
//
// One program answers a whole set of instances in a single run: for each
// instance directory in the input dir it reads puzzle.txt ("<width> <height>",
// then one line of block lengths per row, then one per column; an empty line's
// clue is "0") and writes solution.txt, one line per row of '#' and '.'.
//
// Method: exact line analysis by dynamic programming. For every row and
// column we compute, over all placements of its blocks that respect the cells
// already decided, which cells can still be filled and which can still be
// empty; a cell that allows only one value is forced. Lines are re-analysed
// to a fixed point (propagation). The generator keeps only puzzles that line
// solving alone cannot finish, so on top of propagation the solver probes:
// it tentatively decides cells of the tightest lines each way, keeps what
// both ways agree on, and finally searches depth-first over single cells,
// backtracking on contradiction.
//
// Everything is budgeted by counted work (search nodes), never by the clock,
// so two executions of the same set write byte-identical output.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Counts in the line DP are capped: past this a line is "many placements".
const COUNT_CAP = 1_000_000;

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
  rowSums: number[]; // filled cells each row must hold in total
  colSums: number[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const clue = (s: string): number[] => {
    const t = s.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  for (let r = 0; r < height; r++) rowClues.push(clue(lines[1 + r]!));
  const colClues: number[][] = [];
  for (let c = 0; c < width; c++) colClues.push(clue(lines[1 + height + c]!));
  const sum = (cl: number[]): number => cl.reduce((a, b) => a + b, 0);
  return {
    width,
    height,
    rowClues,
    colClues,
    rowSums: rowClues.map(sum),
    colSums: colClues.map(sum),
  };
}

// The result of analysing one line against its current cell states.
interface LineInfo {
  consistent: boolean;
  // Number of placements of the line's blocks consistent with the cells,
  // capped at COUNT_CAP. 0 iff inconsistent.
  placements: number;
  // forced[i]: FILLED or EMPTY when cell i allows only that value in every
  // consistent placement, UNKNOWN when both remain possible. Meaningful only
  // for cells that are currently UNKNOWN.
  forced: Int8Array;
  // Placement tables, kept so the search can enumerate placements of this
  // exact line state without recomputing them.
  pref: Float64Array;
  suff: Float64Array;
  stride: number; // clues.length + 1
}

// Analyse one line: cells[0..n) are its current states, clues its blocks.
// Builds the forward/backward placement-count tables and derives, for every
// cell, whether it can be filled / can be empty in some consistent placement.
function analyseLine(cells: Int8Array, n: number, clues: number[]): LineInfo {
  const k = clues.length;
  const stride = k + 1;
  const forced = new Int8Array(n);
  // bad[i] = number of cells before i that can never be filled (state EMPTY);
  // a block fits on [s, s+len) iff bad[s+len] - bad[s] === 0.
  const bad = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) bad[i + 1] = bad[i]! + (cells[i] === EMPTY ? 1 : 0);
  const canEmpty = (i: number): boolean => cells[i] !== FILLED;
  const blockFits = (s: number, len: number): boolean => bad[s + len]! - bad[s]! === 0;

  // pref[i][j]: placements of the first j blocks inside cells [0, i), with i
  // a rest point (cell i-1 empty, or a block ending exactly at i, or i === 0).
  const pref = new Float64Array((n + 1) * stride);
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (canEmpty(i - 1)) v += pref[(i - 1) * stride + j]!;
      if (j > 0) {
        const len = clues[j - 1]!;
        if (i >= len && blockFits(i - len, len)) {
          if (i - len === 0) v += pref[j - 1]!;
          else if (canEmpty(i - len - 1)) v += pref[(i - len - 1) * stride + (j - 1)]!;
        }
      }
      pref[i * stride + j] = Math.min(v, COUNT_CAP);
    }
  }
  // suff[i][j]: placements of blocks j..k-1 inside cells [i, n), with i a
  // rest point (cell i-1 empty, or a block ending exactly at i, or i === 0).
  const suff = new Float64Array((n + 1) * stride);
  suff[n * stride + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let v = 0;
      if (canEmpty(i)) v += suff[(i + 1) * stride + j]!;
      if (j < k) {
        const len = clues[j]!;
        if (i + len <= n && blockFits(i, len)) {
          if (i + len === n) v += suff[n * stride + (j + 1)]!;
          else if (canEmpty(i + len)) v += suff[(i + len + 1) * stride + (j + 1)]!;
        }
      }
      suff[i * stride + j] = Math.min(v, COUNT_CAP);
    }
  }

  const placements = pref[n * stride + k]!;
  if (placements === 0) {
    return { consistent: false, placements: 0, forced, pref, suff, stride };
  }
  // prefixWays(s, j): ways to place blocks 0..j-1 before a block starting at
  // s (the cell s-1 is the separator, or s === 0).
  const prefixWays = (s: number, j: number): number =>
    s === 0 ? pref[j]! : canEmpty(s - 1) ? pref[(s - 1) * stride + j]! : 0;
  // suffixWays(e, j): ways to place blocks j..k-1 after a block ending at e
  // (the cell e is the separator, or e === n).
  const suffixWays = (e: number, j: number): number =>
    e === n ? suff[n * stride + j]! : canEmpty(e) ? suff[(e + 1) * stride + j]! : 0;

  // Which cells can be filled: mark the span of every feasible block
  // placement (block fits, and its prefix and suffix both complete) with a
  // difference array, then sweep. Far cheaper than testing every block
  // against every cell it might cover.
  const diff = new Int32Array(n + 1);
  for (let j = 0; j < k; j++) {
    const len = clues[j]!;
    for (let s = 0; s + len <= n; s++) {
      if (blockFits(s, len) && prefixWays(s, j) > 0 && suffixWays(s + len, j + 1) > 0) {
        diff[s] = diff[s]! + 1;
        diff[s + len] = diff[s + len]! - 1;
      }
    }
  }
  const fillableArr = new Uint8Array(n);
  let cover = 0;
  for (let x = 0; x < n; x++) {
    cover += diff[x]!;
    fillableArr[x] = cover > 0 ? 1 : 0;
  }

  for (let x = 0; x < n; x++) {
    // Can cell x be empty? It is the separator between some j blocks before
    // it and the rest after it.
    let emptiable = false;
    if (canEmpty(x)) {
      for (let j = 0; j <= k; j++) {
        if (pref[x * stride + j]! > 0 && suff[(x + 1) * stride + j]! > 0) {
          emptiable = true;
          break;
        }
      }
    }
    const fillable = fillableArr[x] === 1 && cells[x] !== EMPTY;
    if (!fillable && !emptiable) {
      return { consistent: false, placements: 0, forced, pref, suff, stride };
    }
    if (cells[x] === UNKNOWN) {
      if (!fillable) forced[x] = EMPTY;
      else if (!emptiable) forced[x] = FILLED;
    } else if (cells[x] === FILLED && !fillable) {
      return { consistent: false, placements: 0, forced, pref, suff, stride };
    } else if (cells[x] === EMPTY && !emptiable) {
      return { consistent: false, placements: 0, forced, pref, suff, stride };
    }
  }
  return { consistent: true, placements, forced, pref, suff, stride };
}

// ---------------------------------------------------------------------------
// Propagation: re-analyse lines until no line forces a new cell.
// Lines are encoded as one id: row r is r, column c is height + c.
// rowCounts/colCounts hold each line's placement count as last analysed;
// a line's count can only change when one of its own cells changes, and every
// change re-queues the line, so after propagate() the counts are exact.
// Returns 0 on contradiction, 1 when stuck with unknowns left, 2 when solved,
// 3 when the shared analysis budget ran out mid-pass (the grid then holds a
// consistent partial state; callers treat it as stuck).
// ---------------------------------------------------------------------------
function propagate(
  p: Puzzle,
  grid: Int8Array,
  rowCounts: Float64Array,
  colCounts: Float64Array,
  seeds: number[],
  budget: Budget,
): number {
  const { width: W, height: H } = p;
  const inQueue = new Uint8Array(H + W);
  const stack: number[] = [];
  for (const s of seeds) {
    if (!inQueue[s]) {
      inQueue[s] = 1;
      stack.push(s);
    }
  }
  const scratch = new Int8Array(Math.max(W, H));
  while (stack.length > 0) {
    const id = stack.pop()!;
    inQueue[id] = 0;
    const isRow = id < H;
    const idx = isRow ? id : id - H;
    const n = isRow ? W : H;
    const clues = isRow ? p.rowClues[idx]! : p.colClues[idx]!;
    for (let i = 0; i < n; i++) scratch[i] = isRow ? grid[idx * W + i]! : grid[i * W + idx]!;
    if (budget.analyses >= budget.analysisCap) return 3; // work budget spent
    budget.analyses++;
    const info = analyseLine(scratch, n, clues);
    if (!info.consistent) return 0;
    if (isRow) rowCounts[idx] = info.placements;
    else colCounts[idx] = info.placements;
    for (let i = 0; i < n; i++) {
      const f = info.forced[i]!;
      if (f === UNKNOWN) continue;
      const cell = isRow ? idx * W + i : i * W + idx;
      if (grid[cell] === UNKNOWN) {
        grid[cell] = f;
        const cross = isRow ? H + i : idx;
        if (!inQueue[cross]) {
          inQueue[cross] = 1;
          stack.push(cross);
        }
      } else if (grid[cell] !== f) {
        return 0;
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 1;
  return 2;
}

// ---------------------------------------------------------------------------
// Search: depth-first over single cells. The grid passed in is already at an
// inference fixed point, consistent and unsolved. On success the solved
// grid is copied back into the caller's arrays. Work budgets are shared by
// propagation, probing and search, and counted in line analyses, probes and
// nodes — never in wall-clock time.
// ---------------------------------------------------------------------------
interface Budget {
  nodes: number;
  cap: number;
  exhausted: boolean;
  probes: number;
  probeCap: number;
  analyses: number; // line analyses done: the global work meter
  analysisCap: number;
}

// ---------------------------------------------------------------------------
// Inference: propagation plus probing. Probing tentatively decides an
// unknown cell each way on a copy of the grid and propagates the copy. If
// one way contradicts, the other value is forced; if one way solves the
// puzzle, that solution is kept; and any cell both ways decide the same
// way is forced too (the merge step — on loose puzzles this, not the
// contradiction, is what makes progress). Probe candidates are the unknown
// cells of the tightest lines, a line's tightness being its slack: the
// unknown cells in it minus the filled cells it still has to place.
// All work is counted against deterministic budgets, never the clock.
// Returns 0 on contradiction, 1 when stuck, 2 when solved.
// ---------------------------------------------------------------------------
function infer(
  p: Puzzle,
  grid: Int8Array,
  rowCounts: Float64Array,
  colCounts: Float64Array,
  budget: Budget,
  seeds: number[],
): number {
  const { width: W, height: H } = p;
  let st = propagate(p, grid, rowCounts, colCounts, seeds, budget);
  if (st !== 1) return st === 3 ? 1 : st;
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  const rowF = new Int32Array(H);
  const colF = new Int32Array(W);
  for (;;) {
    if (budget.probes >= budget.probeCap || budget.analyses >= budget.analysisCap) return 1;
    // Line slacks from one scan of the grid.
    rowU.fill(0);
    colU.fill(0);
    rowF.fill(0);
    colF.fill(0);
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const v = grid[r * W + c]!;
        if (v === UNKNOWN) {
          rowU[r]!++;
          colU[c]!++;
        } else if (v === FILLED) {
          rowF[r]!++;
          colF[c]!++;
        }
      }
    }
    const slack = (isRow: boolean, i: number): number =>
      isRow
        ? rowU[i]! - (p.rowSums[i]! - rowF[i]!)
        : colU[i]! - (p.colSums[i]! - colF[i]!);
    const lines: { id: number; slack: number }[] = [];
    for (let r = 0; r < H; r++) if (rowU[r]! > 0) lines.push({ id: r, slack: slack(true, r) });
    for (let c = 0; c < W; c++) if (colU[c]! > 0) lines.push({ id: H + c, slack: slack(false, c) });
    lines.sort((a, b) => a.slack - b.slack || a.id - b.id);
    const cand: number[] = [];
    const seen = new Uint8Array(W * H);
    for (const { id } of lines.slice(0, 4)) {
      const isRow = id < H;
      const idx = isRow ? id : id - H;
      const n = isRow ? W : H;
      for (let i = 0; i < n; i++) {
        const cell = isRow ? idx * W + i : i * W + idx;
        if (grid[cell] === UNKNOWN && !seen[cell]) {
          seen[cell] = 1;
          cand.push(cell);
        }
      }
    }
    cand.sort(
      (a, b) =>
        slack(true, Math.floor(a / W)) +
          slack(false, a % W) -
          (slack(true, Math.floor(b / W)) + slack(false, b % W)) || a - b,
    );
    let progressed = false;
    for (const cell of cand) {
      if (grid[cell] !== UNKNOWN) continue;
      if (budget.probes >= budget.probeCap || budget.analyses >= budget.analysisCap) return 1;
      const r = Math.floor(cell / W);
      const c = cell % W;
      // Branch one way; keep the resulting grid for the merge step.
      budget.probes++;
      const gF = grid.slice();
      const rcF = rowCounts.slice();
      const ccF = colCounts.slice();
      gF[cell] = FILLED;
      const resF = propagate(p, gF, rcF, ccF, [r, H + c], budget);
      if (resF === 2) {
        grid.set(gF);
        rowCounts.set(rcF);
        colCounts.set(ccF);
        return 2;
      }
      if (resF === 3) return 1;
      if (resF === 0) {
        grid[cell] = EMPTY;
        st = propagate(p, grid, rowCounts, colCounts, [r, H + c], budget);
        if (st !== 1) return st === 3 ? 1 : st;
        progressed = true;
        break;
      }
      budget.probes++;
      const gE = grid.slice();
      const rcE = rowCounts.slice();
      const ccE = colCounts.slice();
      gE[cell] = EMPTY;
      const resE = propagate(p, gE, rcE, ccE, [r, H + c], budget);
      if (resE === 2) {
        grid.set(gE);
        rowCounts.set(rcE);
        colCounts.set(ccE);
        return 2;
      }
      if (resE === 3) return 1;
      if (resE === 0) {
        grid[cell] = FILLED;
        st = propagate(p, grid, rowCounts, colCounts, [r, H + c], budget);
        if (st !== 1) return st === 3 ? 1 : st;
        progressed = true;
        break;
      }
      // Merge: cells both branches decided the same way are forced.
      const seedsM: number[] = [];
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
          grid[i] = gF[i]!;
          seedsM.push(Math.floor(i / W), H + (i % W));
        }
      }
      if (seedsM.length > 0) {
        st = propagate(p, grid, rowCounts, colCounts, seedsM, budget);
        if (st !== 1) return st === 3 ? 1 : st;
        progressed = true;
        break;
      }
    }
    if (!progressed) return 1;
  }
}

function dfs(
  p: Puzzle,
  grid: Int8Array,
  rowCounts: Float64Array,
  colCounts: Float64Array,
  budget: Budget,
): boolean {
  const { width: W, height: H } = p;
  if (budget.analyses >= budget.analysisCap) {
    budget.exhausted = true;
    return false;
  }
  // Branch on the unknown cell whose row and column together hold the
  // fewest unknowns (the most decided neighbourhood); try first the value
  // the row's remaining filled quota makes more likely.
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  const rowF = new Int32Array(H);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const v = grid[r * W + c]!;
      if (v === UNKNOWN) {
        rowU[r]!++;
        colU[c]!++;
      } else if (v === FILLED) {
        rowF[r]!++;
      }
    }
  }
  let bestCell = -1;
  let bestScore = Infinity;
  let bestFirst = FILLED;
  for (let r = 0; r < H; r++) {
    const quota = p.rowSums[r]! - rowF[r]!; // filled cells the row still owes
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] !== UNKNOWN) continue;
      const score = rowU[r]! + colU[c]!;
      if (score < bestScore) {
        bestScore = score;
        bestCell = r * W + c;
        bestFirst = quota * 2 > rowU[r]! ? FILLED : EMPTY;
      }
    }
  }
  if (bestCell < 0) return false;
  const r = Math.floor(bestCell / W);
  const c = bestCell % W;
  const order = bestFirst === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    if (budget.nodes >= budget.cap) {
      budget.exhausted = true;
      return false;
    }
    budget.nodes++;
    const g2 = grid.slice();
    const rc2 = rowCounts.slice();
    const cc2 = colCounts.slice();
    g2[bestCell] = v;
    const st = infer(p, g2, rc2, cc2, budget, [r, H + c]);
    if (st === 2 || (st === 1 && dfs(p, g2, rc2, cc2, budget))) {
      grid.set(g2);
      rowCounts.set(rc2);
      colCounts.set(cc2);
      return true;
    }
    if (budget.exhausted) return false;
  }
  return false;
}

// Solve one puzzle. Returns the final grid; cells may remain UNKNOWN when the
// deterministic node budget runs out (they are written as '.'), which keeps
// the output format valid and byte-identical across executions.
function solvePuzzle(p: Puzzle): Int8Array {
  const { width: W, height: H } = p;
  const grid = new Int8Array(W * H);
  const rowCounts = new Float64Array(H).fill(COUNT_CAP);
  const colCounts = new Float64Array(W).fill(COUNT_CAP);
  const seeds: number[] = [];
  for (let i = 0; i < H + W; i++) seeds.push(i);
  // Budgets are counted in work (search nodes, probes) and grow with the
  // puzzle's area, so the whole set's worst case stays far inside the
  // shared wall budget while executions stay byte-identical.
  const budget: Budget = {
    nodes: 0,
    cap: 400 + (W * H) / 2,
    exhausted: false,
    probes: 0,
    probeCap: 300 + W * H,
    analyses: 0,
    analysisCap: 5000 + 3 * W * H,
  };
  const st = infer(p, grid, rowCounts, colCounts, budget, seeds);
  if (st !== 1) return grid;
  dfs(p, grid, rowCounts, colCounts, budget);
  return grid;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const p = parsePuzzle(text);
  const grid = solvePuzzle(p);
  const rows: string[] = [];
  for (let r = 0; r < p.height; r++) {
    let line = '';
    for (let c = 0; c < p.width; c++) line += grid[r * p.width + c] === FILLED ? '#' : '.';
    rows.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
