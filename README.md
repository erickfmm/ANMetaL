# ANMetaL - Another Numeric optimization and Metaheuristics Library

**A zero-dependency, plugin-driven TypeScript library for metaheuristic optimization, numeric algorithms, and gold standard benchmark / NP-hard problems. Compiles to a single browser-ready `.min.js` bundle and supports runtime plugin package discovery in Node.js.**

## Key Features

- **Zero runtime dependencies** — all math is native JS
- **Pure Plugin Architecture** — metaheuristics, optimization algorithms, and gold standard problems are self-contained plugin packages
- **Proactive Auto-Discovery (no manual facade registration)** — plugins are automatically discovered from `src/plugins/` at build time for browser bundles AND at runtime via `plugins.discoverFromDirectory()` in Node.js
- **Bilingual JSON Metadata (`meta.json` & `parameters.json`)** — every plugin declares structured metadata and parameter schemas with descriptions in **English (`en`)** and **Spanish (`es`)** at minimum
- **42 Built-in Plugins** — 14 metaheuristics, 2 single-solution numeric optimizers, and 26 gold standard problems (21 nonlinear benchmarks + 5 NP-hard problems)
- **Browser-ready UMD + ESM** — ships as `dist/anmetal.min.js` and `dist/anmetal.esm.js`

## Installation

```bash
npm install anmetal
```

### Browser (via `<script>`)

```html
<script src="dist/anmetal.min.js"></script>
<script>
  const goldstein = ANMetaL.plugins.getGoldStandard("goldsteinprice").create();
  const result = ANMetaL.plugins.getMetaheuristic("pso").run(goldstein, {
    iterations: 100,
    population: 30,
    seed: 42,
    omega: 0.5,
    phiP: 1,
    phiG: 1,
  });
</script>
```

### ES Module

```typescript
import { plugins } from "anmetal";
```

## Quick Start

### PSO on Goldstein-Price (Gold Standard Plugin)

```typescript
import { plugins } from "anmetal";

const problem = plugins.getGoldStandard("goldsteinprice").create();
const pso = plugins.getMetaheuristic("pso");

const { fitness, point } = pso.run(problem, {
  iterations: 100,
  population: 30,
  seed: 42,
  omega: 0.5,
  phiP: 1,
  phiG: 1,
});
console.log(`Best fitness: ${fitness}, point: ${point}`);
```

### Track Iterations with `runYielded()`

```typescript
for (const step of pso.runYielded(problem, { iterations: 100, population: 30, seed: 42 })) {
  console.log(`Iteration ${step.iteration}: fitness=${step.bestFitness}`);
}
```

### Genetic Algorithm on Knapsack

```typescript
import { plugins } from "anmetal";

const knapsack = plugins.getGoldStandard("knapsack-categorical").create({
  knapsackCapacity: 50,
  totalPossibleElements: 20,
  seed: 42,
  maxCost: 10,
  maxValue: 10,
});

const genetic = plugins.getMetaheuristic("genetic");
const { fitness, point } = genetic.run(knapsack, {
  iterations: 50,
  population: 20,
  elitistPercentage: 0.3,
  mutability: 0.1,
  fidelity: true,
  mutationInParents: true,
  seed: 42,
});
```

### Single-Solution Optimizer (Newton & Euler)

```typescript
import { plugins } from "anmetal";

const newton = plugins.getOptimizer("newton");
const root = newton.run({
  func: (x: number) => x * x - 4,
  derivativeFunc: (x: number) => 2 * x,
  xStart: 3,
  nIterations: 20,
});

const euler = plugins.getOptimizer("euler");
const approxE = euler.run({
  dyTimesDxFunc: (_x: number, y: number) => y,
  xStart: 0,
  xEnd: 1,
  y0: 1,
  nSteps: 1000,
});
```

### Inspecting Bilingual Metadata & Parameters (EN / ES)

```typescript
import { plugins } from "anmetal";

console.log(plugins.describe("pso", "en"));
console.log(plugins.describe("pso", "es"));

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

## Plugin Package Structure

Every plugin lives in its own package directory under `src/plugins/<category>/<plugin-id>/`:

```text
src/plugins/metaheuristics/pso/
  meta.json        # id, version, category, domain, localized name & description (en, es, ...)
  parameters.json  # parameter definitions with type, default, bounds, localized label & description (en, es, ...)
  index.ts         # executable plugin implementation
```

Adding a new plugin folder under `src/plugins/` is automatically discovered by `scripts/rollup-plugin-discover-plugins.mjs` at build time — no manual imports or facade registration required.

## Built-in Plugins

### Metaheuristics (`category: "metaheuristic"`)

- **Real / Continuous (`domain: "real"`):** `pso`, `pso-with-leap`, `greedy`, `greedy-with-leap`, `afsa`, `abc`, `aco`, `bat`, `blackhole`, `cuckoo`, `firefly`, `harmony`
- **Categorical / Discrete (`domain: "categorical"`):** `genetic`, `genetic-with-leap`

### Single-Solution Optimizers (`category: "optimizer"`)

- `euler`, `newton`

### Gold Standard Problems (`category: "gold_standard"`)

- **1D Nonlinear:** `f1`, `f3`
- **2D Nonlinear:** `camelback`, `goldsteinprice`, `pshubert1`, `pshubert2`, `shubert`, `quartic-2d`
- **N-D Nonlinear:** `brown1`, `brown3`, `f10n`, `f15n`, `sphere`, `rosenbrock`, `griewank`, `rastrigrin`, `sumsquares`, `michalewicz`, `quartic`, `schwefel`, `penalty`
- **NP-Hard Real:** `partition-real`, `subset-real`
- **NP-Hard Categorical:** `knapsack-categorical`, `sudoku`, `sudoku-optimized`

## Build & Test

```bash
npm run build    # Discover plugins + compile dist/anmetal.min.js + dist/anmetal.esm.js + dist/index.d.ts
npm test         # Build + run Vitest suite against compiled output
```

## License

MIT
