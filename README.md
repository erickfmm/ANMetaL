# ANMetaL - Another Numeric optimization and Metaheuristics Library

**A zero-dependency, plugin-driven TypeScript library for metaheuristic optimization, numeric algorithms, and gold standard benchmark / NP-hard problems. Compiles to a single browser-ready `.min.js` bundle and supports runtime plugin package discovery in Node.js.**

## Key Features

- **Zero runtime dependencies** — all math (RNG, Cholesky/Jacobi eigendecomposition, Lévy flights, statistical tests, crossover/mutation operators, local search) is native TypeScript/JS
- **Pure Plugin Architecture** — metaheuristics, optimization algorithms, and gold standard problems are self-contained plugin packages
- **Proactive Auto-Discovery (no manual facade registration)** — plugins are automatically discovered from `src/plugins/` at build time for browser bundles AND at runtime via `plugins.discoverFromDirectory()` in Node.js
- **Bilingual JSON Metadata (`meta.json` & `parameters.json`)** — every plugin declares structured metadata, Crossref-verified academic references, and typed parameter schemas (including `"select"` enum parameters with localized option labels) in **English (`en`)** and **Spanish (`es`)**
- **147 Built-in Plugins** — **58** metaheuristics (52 real + 6 categorical, including 9 `-with-leap` stagnation-restart variants), **11** scalar numeric optimizers (root-finding, ODE integration, quadrature), and **78** gold standard problems (52 nonlinear benchmarks with optional optimum shift/rotation + 26 NP-hard problems)
- **Evaluation-Budget Fairness & Benchmarking** — `maxEvaluations`, `evaluations` tracking, non-zero optimum `shift` / `rotationSeed` anti-origin-bias support, and a built-in reproducible benchmark harness (`scripts/benchmark.ts`) with Friedman & Wilcoxon rank statistics
- **Browser-ready UMD + ESM** — ships as `dist/anmetal.min.js` and `dist/anmetal.esm.js`

## Installation

```bash
npm install anmetal
```

### Browser (via `<script>`)

```html
<script src="dist/anmetal.min.js"></script>
<script>
  const ackley = ANMetaL.plugins.getGoldStandard("ackley").create({ dimensions: 10, shift: 0.2 });
  const result = ANMetaL.plugins.getMetaheuristic("lshade").run(ackley, {
    iterations: 200,
    population: 60,
    maxEvaluations: 5000,
    seed: 42,
  });
</script>
```

### ES Module

```typescript
import { plugins } from "anmetal";
```

## Quick Start

### Differential Evolution / CMA-ES / PSO on Continuous Benchmarks

```typescript
import { plugins } from "anmetal";

const problem = plugins.getGoldStandard("ackley").create({ dimensions: 10, shift: 0.2 });
const de = plugins.getMetaheuristic("de");

const { fitness, point, evaluations } = de.run(problem, {
  iterations: 200,
  population: 30,
  strategy: "current-to-best/1/bin",
  dither: true,
  seed: 42,
});
console.log(`Best fitness: ${fitness} after ${evaluations} evals`);
```

### Track Iterations with `runYielded()`

```typescript
for (const step of de.runYielded(problem, { iterations: 100, population: 30, seed: 42 })) {
  console.log(`Iteration ${step.iteration}: fitness=${step.bestFitness}, evals=${step.evaluations}`);
}
```

### Combinatorial & Permutation Optimization (TSP, N-Queens, Knapsack, Max-Cut)

```typescript
import { plugins } from "anmetal";

const tsp = plugins.getGoldStandard("tsp").create({ n: 20, seed: 0 });
const acs = plugins.getMetaheuristic("acs");
const tour = acs.run(tsp, { iterations: 60, population: 20, variant: "acs", seed: 42 });

const nqueens = plugins.getGoldStandard("nqueens").create({ n: 8 });
const gaPerm = plugins.getMetaheuristic("ga-permutation");
const board = gaPerm.run(nqueens, { iterations: 100, population: 50, crossover: "ox", seed: 42 });

const maxcut = plugins.getGoldStandard("maxcut").create({ n: 20, p: 0.3, seed: 0 });
const bpso = plugins.getMetaheuristic("bpso");
const cut = bpso.run(maxcut, { iterations: 50, population: 30, transfer: "vShape2", seed: 42 });
```

### Scalar Numeric Optimizers (Root-Finding, ODEs & Quadrature)

```typescript
import { plugins } from "anmetal";

const root = plugins.getOptimizer("brent").run({
  func: (x: number) => x * x - 2,
  a: 0,
  b: 2,
  tolerance: 1e-12,
});

const ode = plugins.getOptimizer("dopri5").run({
  dyTimesDxFunc: (_x: number, y: number) => y,
  xStart: 0,
  xEnd: 1,
  y0: 1,
  tolerance: 1e-8,
});

const integral = plugins.getOptimizer("simpson").run({
  func: (x: number) => Math.sin(x),
  a: 0,
  b: Math.PI,
  nPanels: 20,
});
```

### Inspecting Bilingual Metadata & Parameters (EN / ES)

```typescript
import { plugins } from "anmetal";

console.log(plugins.describe("de", "en"));
console.log(plugins.describe("de", "es"));

// Filter discovered plugins
const realMetaheuristics = plugins.listMetaheuristics({ domain: "real" });
const benchmarks2D = plugins.listGoldStandards({ domain: "real", dimensions: 2 });
```

### Runtime Proactive Discovery (Node.js)

Any folder containing `meta.json`, `parameters.json`, and an entry module (`index.mjs` / `index.js` / `package.json`) can be discovered proactively at runtime without modifying the main library:

```typescript
import { plugins } from "anmetal";

const loaded = await plugins.discoverFromDirectory("./my-custom-plugins");
```

### Benchmark Harness

```bash
npm run benchmark -- --plugins de,lshade,cmaes,gwo,random-search --problems sphere,ackley,rosenbrock --seeds 0,1,2,3,4 --dimensions 10 --maxEvaluations 3000 --out ./bench-out
```

Generates `results.csv` and `summary.md` with per-problem Median, IQR, IQM, and Friedman average ranks across seeds.

## Plugin Package Structure

Every plugin lives in its own package directory under `src/plugins/<category>/<plugin-id>/`:

```text
src/plugins/metaheuristics/de/
  meta.json        # id, version, category, domain, tags, references, localized name & description (en, es, ...)
  parameters.json  # typed parameter definitions (number, integer, boolean, string, select) with localized labels/descriptions
  index.ts         # executable plugin implementation
```

Adding a new plugin folder under `src/plugins/` is automatically discovered by `scripts/rollup-plugin-discover-plugins.mjs` at build time — no manual imports or facade registration required.

## Built-in Plugins (147 Total)

### Metaheuristics — 58 Plugins (`category: "metaheuristic"`)

- **Baseline (1):** `random-search`
- **Evolutionary & Differential Evolution (9):** `de`, `lshade`, `cmaes`, `es`, `one-plus-one-es`, `ga-real`, `memetic`, `bbo`, `scatter`
- **Estimation of Distribution (3):** `umda`, `emna`, `cem`
- **Swarm Intelligence (20):** `pso`, `pso-lbest`, `pso-cf`, `bbpso`, `qpso`, `clpso`, `gwo`, `woa`, `salp`, `sca`, `hho`, `tlbo`, `fpa`, `cso`, `afsa`, `abc`, `aco`, `bat`, `cuckoo`, `firefly`
- **Physics & Music-Inspired (4):** `blackhole`, `gsa`, `bbbc`, `harmony`
- **Trajectory & Direct Search (7):** `greedy`, `sa`, `hc`, `ils`, `tabu`, `nelder-mead`, `hooke-jeeves`
- **Real Stagnation-Restart Leap Variants (8):** `pso-with-leap`, `greedy-with-leap`, `de-with-leap`, `gwo-with-leap`, `woa-with-leap`, `cmaes-with-leap`, `sa-with-leap`, `umda-with-leap`
- **Categorical / Combinatorial (6):** `genetic`, `genetic-with-leap`, `ga-permutation`, `bpso`, `acs`, `sa-categorical`

### Single-Solution Numeric Optimizers — 11 Plugins (`category: "optimizer"`)

- **Root-Finding (5):** `newton`, `bisection`, `secant`, `brent`, `halley`
- **ODE Solvers (4):** `euler`, `heun`, `rk4`, `dopri5`
- **Numerical Quadrature (2):** `trapezoid`, `simpson`

### Gold Standard Problems — 78 Plugins (`category: "gold_standard"`)

- **1D Nonlinear (2):** `f1`, `f3`
- **2D Nonlinear (20):** `camelback`, `goldsteinprice`, `pshubert1`, `pshubert2`, `shubert`, `quartic-2d`, `branin`, `eggholder`, `holdertable`, `crossintray`, `dropwave`, `bohachevsky1`, `bohachevsky2`, `hump`, `threehumpcamel`, `beale`, `matyas`, `booth`, `levy13`, `schaffer2`
- **N-D Nonlinear (27):** `brown1`, `brown3`, `f10n`, `f15n`, `sphere`, `rosenbrock`, `griewank`, `rastrigrin`, `sumsquares`, `michalewicz`, `quartic`, `schwefel`, `penalty`, `ackley`, `levy`, `zakharov`, `alpine`, `dixonprice`, `styblinskitang`, `step`, `schwefel222`, `schwefel221`, `ellipsoid`, `sumdiffpowers`, `trid`, `powellsingular`, `perm`
- **Fixed-Dimension Multimodal Nonlinear (3):** `hartmann3d`, `hartmann6d`, `shekel`
- **NP-Hard Real-Encoded (10):** `partition-real`, `subset-real`, `tsp-real`, `qap-real`, `flowshop-real`, `binpacking-real`, `nqueens-real`, `partition-k-real`, `maxcut-real`, `labs-real`
- **NP-Hard Categorical / Combinatorial (16):** `knapsack-categorical`, `sudoku`, `sudoku-optimized`, `nqueens`, `tsp`, `qap`, `flowshop`, `graphcoloring`, `maxcut`, `maxsat`, `binpacking`, `setcover`, `labs`, `qknapsack`, `mknap`, `partition-k`

## Build & Test

```bash
npm run build      # Discover plugins + compile dist/anmetal.min.js + dist/anmetal.esm.js + dist/index.d.ts
npm test           # Build + run Vitest suite against compiled output
npm run benchmark  # Run reproducible benchmark harness
```

## License

MIT
