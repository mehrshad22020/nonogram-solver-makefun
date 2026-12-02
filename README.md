# Nonogram solver

A nonogram (paint-by-numbers) solver written for make.fun's
"Build the best nonogram solver, 2 December 2026" bounty
(competition `nonogram-solver-01-run-20261202`, $150 in USDC).

One program answers a whole set of 10 instances in a single run. For each
instance directory in the input dir it reads `puzzle.txt` — `<width> <height>`,
then one line of block lengths per row, then one per column (an empty line's
clue is `0`) — and writes `solution.txt`, one line per row of `#` (filled)
and `.` (empty).

## How it works

- **Exact line analysis by dynamic programming.** For every row and column,
  forward/backward placement-count tables give, over all placements of the
  line's blocks that respect the cells already decided, which cells can
  still be filled and which can still be empty. A cell that allows only one
  value is forced.
- **Propagation.** Lines are re-analysed to a fixed point; every forced cell
  re-queues the line crossing it.
- **Probing with merging.** The generator keeps only puzzles that line
  solving alone cannot finish, so the solver tentatively decides cells of
  the tightest lines (least slack) each way on a copy of the grid. A way
  that contradicts forces the other value; a way that solves keeps the
  solution; and any cell both ways decide the same way is forced too.
- **Search.** Anything left is settled by depth-first search over single
  cells, branching on the cell whose row and column hold the fewest
  unknowns, with inference at every node.

All work is budgeted by counted line analyses, probes and search nodes —
never by the wall clock — so two executions of the same set write
byte-identical output, and the whole set stays far inside the shared
60-second wall budget.

## Running locally

Node 22 (which strips the TypeScript types natively), no dependencies:

```sh
MAKEFUN_INPUT_DIR=<dir with i001..i010/puzzle.txt> \
MAKEFUN_OUTPUT_DIR=<out dir> \
node main.ts
```

Without the environment variables it reads `/input` and writes `/output`,
which is how the grader runs it (`node /bot/main.ts`).

On the kit's practice set this solver completes 4 of 10 instances
(the house baseline, line-guess 1.0.0, completes 2 of 10), in about
8 seconds of CPU for the whole set.

## License

MIT — see `LICENSE`.
