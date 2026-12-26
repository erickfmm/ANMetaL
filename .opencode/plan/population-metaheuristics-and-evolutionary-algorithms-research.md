# Research plan: population-based metaheuristics, evolutionary algorithms and related additions as ANMetaL plugins

- **Repository:** `/home/erickfmm/programas/ANMetaL`
- **Base commit:** `bf3169d` (branch `master`), library version `2.0.0`
- **Date of the research:** 2026-12-26
- **Audience:** the agent or developer that will implement the plugins; no prior knowledge of the field is assumed, everything needed is in this document or reachable from the cited DOIs
- **Language:** the document is in English. Identifiers, plugin ids, keys and file names are in English. Every `meta.json` / `parameters.json` draft carries **English (`en`) and Spanish (`es`) strings**, because the repository validators reject plugins without both.
- **Scope:** population-based metaheuristics, evolutionary algorithms, model-based (estimation-of-distribution) methods, single-solution (trajectory) methods that are useful as baselines and as building blocks, plus the "other things" that make them usable: new gold-standard problems, shared utilities, small core enhancements, testing infrastructure.
- **Out of scope (but mapped):** multi-objective and niching algorithms (they need a core extension), genetic programming (does not fit the vector contract).

---

## Table of contents

| Section | Content |
|---|---|
| [0](#0-tldr--what-to-do-first) | TL;DR — what to do first |
| [1](#1-repository-context-verified-facts) | Repository context (verified facts): contracts, conventions, pitfalls, what a new plugin touches |
| [2](#2-research-method-and-evidence-base) | Research method and evidence base (how the data in this document was produced) |
| [3](#3-taxonomy) | Taxonomy of population-based metaheuristics and evolutionary algorithms, mapped to ANMetaL subcategories |
| [4](#4-master-comprehensive-tables) | **Master comprehensive tables** — 115 candidate plugins and 11 track items: identity, origin, DOI, citations, update rule, parameters, bounds, cost, effort, dependencies, tier |
| [5](#5-conventions-and-shared-foundations) | Conventions and shared foundations to create before implementing algorithms |
| [6](#6-tier-1-implementation-cards) | **Tier 1 implementation cards** (14 plugins): pseudocode, parameters, `meta.json`, `parameters.json`, code skeleton, acceptance tests |
| [7](#7-tier-2-compact-cards) | Tier 2 compact cards (24 plugins) |
| [8](#8-other-things-to-add) | Other things to add: benchmark functions, NP-hard gold standards, core enhancements, multi-objective / niching tracks, hyper-heuristics and LLM-assisted design, testing and evaluation infrastructure |
| [9](#9-roadmap) | Roadmap: phases, order of work, version bumps |
| [10](#10-definition-of-done-for-every-new-plugin) | Definition of done for every new plugin |
| [11](#11-verified-reference-catalog) | Verified reference catalog (322 DOIs, Crossref + OpenAlex) |
| [12](#12-appendix) | Appendix: what is not recommended and why, controlled vocabularies, glossary, reproducibility of this research |

---

## 0. TL;DR — what to do first

1. **Create the shared foundations first (Section 5, "Phase 0").** Most of the new algorithms need the same six small utilities (boundary handlers, selection, real-coded crossover/mutation, permutation operators, Lévy flights, symmetric eigendecomposition). Writing them once removes ~40 % of the per-plugin effort and avoids twelve divergent private copies.
2. **Implement the 14 Tier 1 plugins (Section 6).** They fill the three biggest gaps of the library: the differential-evolution / evolution-strategy families (none today), real-coded and permutation genetic algorithms (today only a categorical GA exists), and the classic baseline methods (simulated annealing, ant colony system on permutations, random search). Four of them are among the most cited works in the whole field (DE 33.6k cites, CMA-ES 6.0k, SA 54.6k, GWO 23.0k, BPSO 4.4k — OpenAlex, December 2026).
3. **Add benchmarks that can expose algorithm weaknesses (Section 8.1–8.2).** The current 2D/N-D set has no shifted optimum, so every algorithm that converges to the centre of the box looks better than it is (Ma et al. 2023 measured this bias for 15 recent algorithms). Add Ackley, Levy, Zakharov, Styblinski–Tang, Dixon–Price, Alpine, Step, Schwefel 2.22/2.21, Ellipsoid and the 2D set (Branin, Eggholder, Holder table, Cross-in-tray, Drop-wave, Bohachevsky, Hump, Three-hump camel, Beale, Matyas, Booth, Levy N.13), plus a `shift` parameter for the generic benchmark helper.
4. **Add NP-hard gold standards that give the categorical/permutation algorithms something real to solve (Section 8.2).** N-Queens, TSP, QAP, graph colouring, Max-Cut, Max-SAT, bin packing, permutation flow-shop, LABS, k-way number partition, quadratic knapsack. Real-encoded ("random key") versions of the permutation problems let every real-domain algorithm solve them in the trajectory tab.
5. **Then Tier 2 (Section 7), and only then Tier 3.** The 2013–2024 "metaphor wave" algorithms (Harris Hawks, Aquila, Reptile Search, Parrot, …) are popular in citations but the independent benchmark evidence does not show an advantage over well-tuned DE/ES variants (Section 2.3). They are valuable for the visualiser and for teaching, not for raw performance.
6. **Prefer an evaluation budget over an iteration count when comparing algorithms.** Firefly evaluates O(N²) points per iteration while PSO evaluates N; an `maxEvaluations` parameter (Section 8.3) makes the comparison fair.

Expected result after Phases 1–3: **14 + 24 = 38 new metaheuristics (52 total), 28 new benchmark functions, 21 new NP-hard problems (13 categorical/permutation + 8 real-encoded), 11 shared utilities**, with every plugin carrying Crossref-verified references and bilingual metadata.

---

## 1. Repository context (verified facts)

Everything in this section was read from the source code at commit `bf3169d`. If anything here contradicts the code, the code wins.

### 1.1 What ANMetaL is

`anmetal` 2.0.0 — "Another Numeric optimization and Metaheuristics Library". Zero runtime dependencies, TypeScript, bundled by Rollup into `dist/anmetal.min.js` (UMD, global `ANMetaL`) and `dist/anmetal.esm.js`. Every algorithm, numeric method and benchmark problem is a **plugin package** discovered automatically:

- **Build time:** `scripts/rollup-plugin-discover-plugins.mjs` walks `src/plugins/**` looking for directories that contain `meta.json`, `parameters.json` and `index.ts`, validates them, and emits the virtual module `virtual:anmetal-plugins` consumed by `src/core/PluginManager.ts`.
- **Run time (Node):** `plugins.discoverFromDirectory(dir)` loads external packages (`meta.json` + `parameters.json` + `index.mjs|js|cjs|ts` or `package.json` `main`).

### 1.2 Plugin package layout and contract

```text
src/plugins/<category>/<plugin-id>/
  meta.json         # id, version, category, subcategory, domain, name{en,es}, shortName,
                    # description{en,es}, tags[], author?, references[]?, supportsYielded?, hasLeap?
  parameters.json   # { "parameters": [ { name, type, default?, min?, max?, step?, nullable?, required?,
                    #                            group: "common"|"algorithm"|"problem", label{en,es}, description{en,es} } ] }
  index.ts          # default export: { create(problem: NormalizedMetaheuristicProblem): { run(params), runYielded(params) } }
```

Metaheuristic contract (`src/core/types.ts`, `src/core/IMetaheuristic.ts`):

```ts
type RunResult  = { fitness: number; point: any[] };
type YieldResult = { iteration: number; bestFitness: number; bestBinPoint: any[]; points: any[][]; fitnesses: number[] };
interface MetaheuristicInstance { run(params?): RunResult; runYielded(params?): Generator<YieldResult>; }
interface MetaheuristicPluginImpl { create(problem: NormalizedMetaheuristicProblem): MetaheuristicInstance; }
interface NormalizedMetaheuristicProblem {
  minValue: number; maxValue: number;            // scalars: min(min)/max(max) of the problem limits
  limits?: PluginLimits; categorics?: (number|string)[][];
  ndims: number; toMax: boolean;
  objectiveFunction: (point: any[]) => number | false;   // false = invalid point
  repairFunction: (point: any[]) => any[]; preprocessFunction: (point: any[]) => any[];
}
```

Base class `IMetaheuristic` (misnomer: it is an abstract class): fields `_iterations`, `_population`, `_toMax`, `objectiveFunction`, `repairFunction`, `preprocessFunction`; helpers `findBestPoint(points)`, `findBestSolution(solutions)` (honour `_toMax`), static `cutModPoint(point, minX, maxX)` (wrap-around). Solution classes in `src/core/ISolution.ts`: `SolutionBasic { point, fitness, moveTo }`, `SolutionWithId { id }`, `SolutionParticle { velocity, bestPoint, bestFitness }`.

`assemblePlugin()` (`src/core/validation.ts`) wraps `create/run/runYielded` so that parameters pass through `resolveParameters(schema, params)`: every parameter absent from `params` gets its `default`; an explicit `null` is kept (the visualiser uses this for `itsStagnation: null`).

### 1.3 What exists today (14 metaheuristics)

| id | Family / subcategory | Domain | Algorithm parameters | Boundary handling | Frames for N iterations | Elitist? |
|---|---|---|---|---|---|---|
| `pso` | swarm-intelligence | real | omega=0.5, phiP=1, phiG=1 | wrap | N+2 (iteration 1, then 2…N+1, last repeated) | yes (historical best tracked) |
| `pso-with-leap` | swarm-intelligence | real | + stagnationVariation=0.2, itsStagnation=5 (nullable), leapPercentage=0.5 | wrap | N+2 | yes |
| `afsa` | swarm-intelligence | real | visualDistancePercentage, velocityPercentage, nPointsToChoose, crowdedPercentage, leap params | wrap | N+2 | yes |
| `abc` | swarm-intelligence | real | limit=20 | wrap | N (0…N−1) | yes |
| `aco` (continuous, discretised) | swarm-intelligence | real | evaporationRate=0.1, alpha=1, beta=2 | discretised grid | N (0…N−1) | yes |
| `bat` | swarm-intelligence | real | fmin=0, fmax=2, A=0.5, r0=0.5 | wrap | N (0…N−1) | yes |
| `firefly` | swarm-intelligence | real | alpha=0.5, beta0=1, gamma=1 | clamp | N+1 (1…N+1) | yes |
| `blackhole` | physics-inspired | real | none | wrap | N (0…N−1) | yes |
| `cuckoo` | nature-inspired | real | pa=0.25 (Lévy β=1.5, step 0.01, private `gammaLn`) | clamp | N (2…N+1) | yes |
| `greedy` | greedy | real | none | wrap | N+2 | yes |
| `greedy-with-leap` | greedy | real | leap params | wrap | N+2 | yes |
| `harmony` | music-inspired | real | hmcr=0.9, par=0.3, bw=0.2 | clamp | N+1 | yes |
| `genetic` | evolutionary | categorical | elitistPercentage=0.3, mutability=0.1, fidelity=true, mutationInParents=true | repair function | N+2 | yes |
| `genetic-with-leap` | evolutionary | categorical | + leap params | repair function | N+2 | yes |

Common parameters: `iterations` (default 100, min 1), `population` (30 or 50, min 2–4), `seed` (42 or 0), `verbose` (false; not declared by `pso`/`greedy`). Gold standards: 26 (1D: f1, f3 · 2D: camelback, goldsteinprice, pshubert1, pshubert2, shubert, quartic-2d · N-D: brown1, brown3, f10n, f15n, sphere, rosenbrock, griewank, rastrigrin, sumsquares, michalewicz, quartic, schwefel, penalty · NP-hard real: partition-real, subset-real · NP-hard categorical: knapsack-categorical, sudoku, sudoku-optimized). Optimizers: `euler`, `newton`.

### 1.4 Conventions, quirks and pitfalls found in the code

| # | Observation | Consequence for new plugins |
|---|---|---|
| 1 | Plugins pass parameters **positionally**: `instance.run(params.a as number, params.b as number, …)`. A re-ordered default list silently swaps arguments. | New plugins take an **options object** (`run({ iterations, population, seed, … })`). |
| 2 | `if (!fitness)` treats a legitimate fitness of `0` as "invalid" and calls `repairFunction` (`pso`, `greedy`, `genetic`, `afsa` `repairOrNot`, and `IMetaheuristic.isPointValid`). Harmless for identity repairs, but doubles the evaluations on sphere at the origin and breaks problems whose repair is expensive. | New code tests `fitness === false` (as `abc`, `cuckoo`, `firefly` already do). Add `evaluate(point)` to the base class. |
| 3 | Four different frame conventions (table above). | Use the **canonical frame contract** of Section 5.1 for every new plugin. The visualiser only uses `history.length`, so nothing breaks. |
| 4 | The "leap" variants (`pso-with-leap`, `genetic-with-leap`) copy the whole `runYielded` loop and add ~12 lines of stagnation logic. | Create the `withLeap()` helper (Section 5.4) and derive new `-with-leap` plugins from it. |
| 5 | `SeededRandom.nextInt(min, max)` and `nextFloat(min, max)` are **half-open `[min, max)`**. There is no Cauchy, exponential or Lévy sampler; `cuckoo` keeps `gammaLn` and `_levyFlight` private. | Document the half-open interval; add `nextCauchy`, `nextExponential`, `levyStep` in `src/utils`. |
| 6 | `normalizeProblemConfig` collapses per-dimension limits into two scalars; all real-domain algorithms search the cube `[minValue, maxValue]^n`. | Fine for every algorithm here. CMA-ES and DIRECT use the same scalars. |
| 7 | Tests hard-code counts: `tests/plugins.test.ts` expects 42 plugins, 14 metaheuristics, 2 optimizers, 26 gold standards, 39 plugins with references, 12 real-domain and 2 categorical metaheuristics, 4 `leap`-tagged algorithms, 6 2-D problems, 2 `nphard-real` problems. README repeats the counts. | Every plugin PR updates these numbers (checklist in Section 10). |
| 8 | The visualiser reads `listMetaheuristics({ domain })`, `listGoldStandards({ domain:'real', dimensions:2 })`, `listGoldStandards({ subcategory:'nphard-real' })` and `listGoldStandards({ domain:'categorical' })`. A `float` parameter with both `min` and `max` gets a slider; `integer` a number input; `boolean` a checkbox; `string` a plain text box (no select); `array`/`matrix` a JSON textarea; `function` read-only. | New real-domain algorithms appear automatically in tabs 1 and 2, categorical ones in tab 3, 2-D problems in tab 1, `nphard-real` in tab 2, categorical problems in tab 3. N-D nonlinear benchmarks are library-only today. |
| 9 | `dist/` is git-ignored and `npm test` rebuilds before running Vitest. | Always run `npm test` (not `vitest` alone) after adding plugins. |
| 10 | Existing plugin ids are short kebab-case (`pso-with-leap`, `knapsack-categorical`, `sudoku-optimized`); `shortName` is short and untranslated (`PSOWL`, `GeneticWL`, `GreedyWL`). | Keep the same style (Section 5.6). |

### 1.5 What adding one metaheuristic plugin touches

| File | Change |
|---|---|
| `src/plugins/metaheuristics/<id>/meta.json` | new (validated at build time and by `validatePluginMeta`) |
| `src/plugins/metaheuristics/<id>/parameters.json` | new (validated by `validateParametersSchema`) |
| `src/plugins/metaheuristics/<id>/index.ts` | new (default-export `MetaheuristicPluginImpl`) |
| `tests/plugins.test.ts` | counts: total, metaheuristics, real/categorical split, plugins with references, `leap` tag |
| `tests/<id>.test.ts` | new: determinism, frame contract, bounds, sanity threshold |
| `README.md` | headline counts ("42 Built-in Plugins — 14 metaheuristics …") and the "Built-in Plugins" lists |
| `package.json` | minor version bump (`2.1.0`, `2.2.0`, …) |
| `app.js` / `index.html` | nothing, unless the plugin introduces a new parameter type or problem tab |

---

## 2. Research method and evidence base

### 2.1 How the data was collected

| Step | Tool | Output in this document |
|---|---|---|
| 1. Literature discovery | arXiv API / search (surveys, critiques, LLM-assisted algorithm design), Crossref bibliographic search for every algorithm | candidate list of 115 algorithms + 11 track items |
| 2. DOI verification | Crossref REST API `works/{doi}` for **all 322 references** (title, authors, year, venue, volume, issue, pages) | Section 11 |
| 3. Retraction check | Crossref `filter=updates:{doi}` (retraction and expression-of-concern notices) for every DOI; the method was validated against the already-flagged `10.1007/s00521-018-3512-3` → returns `10.1007/s00521-024-10078-5` | Section 11 column "Update notices" (none of the selected references carries a retraction notice) |
| 4. Impact estimate | OpenAlex `cited_by_count` (December 2026) | "≈ cites" column of Table A |
| 5. Parameter verification | primary sources where reachable (CMA-ES tutorial arXiv:1604.00772; L-SHADE, JADE, CLPSO parameter settings), publisher pages via web search | parameter defaults in Sections 6–7 |
| 6. Code reading | every file under `src/`, `tests/`, `scripts/`, plus `app.js` | Section 1 |

> **Note on tools.** The `alphaxiv` MCP server failed its protocol handshake on every call during this session ("Version negotiation probe failed"), so alphaXiv could not be used. Its role was covered by the arXiv API and Crossref/OpenAlex. A first pass typed 168 DOIs from memory: **99 were correct, 38 do not exist and 30 resolve to a different paper** (a 41 % error rate; for example `10.1016/j.ins.2010.12.015` satisfies the repository's DOI regex but resolves to an unrelated paper instead of TLBO). This is why every DOI in this document was re-discovered by bibliographic search and re-verified: **do not type DOIs from memory when implementing.**

### 2.2 Inclusion criteria

An algorithm is included as a candidate when it satisfies at least two of: (a) it is population-based or a single-solution method that serves as a standard baseline / memetic component; (b) it works on real vectors in a box, or on categorical/permutation vectors, i.e. it fits the existing `IMetaheuristic` contract without a core change; (c) it has ≥ 250 citations or a clear historical role; (d) it can be implemented in ≤ 400 lines of dependency-free TypeScript; (e) it adds a mechanism that no existing plugin has (recombination of differences, covariance adaptation, estimation of distributions, selection + crossover, pheromones on a graph, annealing).

### 2.3 Evidence about what is worth implementing

The literature of the last decade is unusually clear on three points, and they drive the tiering of Section 4:

1. **No free lunch, but not "all algorithms are equal" either.** Wolpert & Macready (1997) `10.1109/4235.585893` shows that averaged over *all* possible problems no algorithm beats another. It says nothing about the structured problems we actually solve, where DE/ES/CMA-ES variants dominate benchmark competitions.
2. **Metaphors do not add search power.** Sörensen (2015) `10.1111/itor.12001` ("Metaheuristics—the metaphor exposed"), Lones (2020) `10.1007/s42979-019-0050-8` and Aranha et al. (2022) `10.1007/s11721-021-00202-9` ("Metaphor-based metaheuristics, a call for action: the elephant in the room") show that most "novel" nature-inspired algorithms are re-branded combinations of (a) moving towards the best individual, (b) moving towards the population centroid, (c) random perturbation — typically compared only against untuned basic versions of PSO/GA on unshifted benchmarks.
3. **Measured on fair benchmarks the newcomers lose.** Ma, Wu, Suganthan, Song & Luo (2023) `10.1016/j.swevo.2023.101248` (arXiv:2212.09479) tabulate 500+ metaheuristics and compare 11 of the most cited 2019–2020 algorithms with 4 strong DE/ES variants on CEC 2017: *except for EBCM, all ten new algorithms are inferior in convergence speed and global search ability*, and **all 15 show a search bias towards the centre of the search space** — shifting the optimum away from the centre degrades them (the DE/ES variants least). Practical consequences for ANMetaL: (i) add shifted benchmarks; (ii) treat GWO/WOA/HHO/Aquila-style algorithms as *visual and pedagogical* plugins, not as performance champions; (iii) make DE, L-SHADE, CMA-ES and ES first-class.
4. **Parameter adaptation beats hand-tuning.** The DE lineage jDE (2006) → JADE (2009) → SHADE (2013) → L-SHADE (2014) shows steady gains from self-adaptation of F and CR; Ronkkonen, Kukkonen & Price (2005) `10.1109/CEC.2005.1554725` and Mezura-Montes et al. (2006) `10.1145/1143997.1144086` quantify how sensitive classic DE is to F, CR, NP and the mutation strategy (hence the `strategy` parameter of the `de` plugin). Parameter control in general: Eiben, Hinterding & Michalewicz (1999) `10.1109/4235.771166`, Karafotias, Hoogendoorn & Eiben (2015) `10.1109/TEVC.2014.2308294`, Lobo, Lima & Michalewicz (2007) `10.1007/978-3-540-69432-8`.
5. **Methodology matters more than another algorithm.** Hooker (1995) `10.1007/BF02430364` ("Testing heuristics: we have it all wrong"), Johnson (2002) `10.1090/dimacs/059/11`, Eiben & Jelasity (2002) `10.1109/CEC.2002.1006991`, Bartz-Beielstein et al. (2010) `10.1007/978-3-642-02538-9`, García et al. (2009) `10.1007/s10732-008-9080-4` (non-parametric tests), Veček, Mernik & Črepinšek (2014) `10.1016/j.ins.2014.02.154` (chess rating). Section 8.6 turns these into a small benchmark harness.
6. **Model-based methods are the principled alternative to mutation.** EDAs (Mühlenbein & Paaß 1996 `10.1007/3-540-61723-X_982`/`_983`; Pelikan, Goldberg & Lobo 2002 `10.1023/A:1013500812258`; Larrañaga & Lozano 2002 `10.1007/978-1-4615-1539-5`), the cross-entropy method (Rubinstein 1997 `10.1016/S0377-2217(96)00385-2`) and CMA-ES (Hansen & Ostermeier 2001 `10.1162/106365601750190398`) all estimate a distribution of good solutions; they are under-represented in the library (none today).
7. **Single-solution methods are the standard companions.** SA (54.6k cites), tabu search, ILS and VNS are not only baselines but the local-search engines of memetic algorithms (Moscato & Cotta 2010 `10.1007/978-1-4419-1665-5_6`; Neri & Cotta 2012 `10.1016/j.swevo.2011.11.003`; Krasnogor & Smith 2005 `10.1109/TEVC.2005.850260`).
8. **Large-scale needs structure.** For n = 500 (the visualiser's trajectory tab uses `numDims: 500`, i.e. 502 dimensions) cooperative coevolution (Potter & De Jong 1994 `10.1007/3-540-58484-6_269`; Omidvar, Li, Mei & Yao 2014 `10.1109/TEVC.2013.2281543`), competitive swarm optimiser (Cheng & Jin 2015 `10.1109/TCYB.2014.2322602`) and the Omidvar, Li & Yao reviews (2022, `10.1109/TEVC.2021.3130838`, `10.1109/TEVC.2021.3130835`) are the references to read.
9. **New frontier: LLM-assisted algorithm design.** FunSearch (Romera-Paredes et al. 2024, `10.1038/s41586-023-06924-6`), LLaMEA (arXiv:2405.20132), ReEvo (arXiv:2402.01145), AlphaEvolve (arXiv:2506.13131) and the 2026 tutorial on LLM-based variation operators (arXiv:2609.31649) evolve *algorithms*, not solutions. They are offline design tools for this library (Section 8.5), not runtime plugins.

### 2.4 Tier definitions

| Tier | Meaning | Count in Table A |
|---|---|---|
| **1** | Implement first: canonical method or missing capability, high evidence, moderate effort | 14 |
| **2** | Implement second: well-established, useful, or needed as a component | 24 |
| **3** | Optional: completeness, teaching, visual appeal; lower expected performance gain | 75 |
| **M / N** | Multi-objective / niching tracks — require a core extension (Section 8.4) | 11 |
| **×** | Not recommended | 2 (GP, BOA) |

Effort: **S** ≤ 150 lines, **M** 150–350 lines, **L** > 350 lines or a new shared utility.

---

## 3. Taxonomy

The classification follows Blum & Roli (2003) `10.1145/937503.937505` (single-solution vs. population-based; population-based split into evolutionary computation and swarm intelligence, later extended with physics-, human- and bio-inspired families) and Boussaïd, Lepagnot & Siarry (2013) `10.1016/j.ins.2013.02.041`. The right column is the **`subcategory` value** to use in `meta.json`. Values in **bold** exist today; the rest are proposed additions (free-form strings in the schema, validated only as non-empty).

```text
Metaheuristics
├─ Trajectory / single-solution methods  ................. "trajectory"
│   ├─ Simulated annealing family: SA, parallel tempering, ASA, threshold accepting
│   ├─ Tabu search, ILS, VNS, GRASP, guided local search, hill climbing, (1+1)-ES
│   └─ Derivative-free direct search: Nelder–Mead, Hooke–Jeeves, pattern search, DIRECT, MADS
├─ Population-based
│   ├─ Evolutionary computation ........................... "evolutionary"
│   │   ├─ Genetic algorithms: real-coded, permutation, CHC, adaptive, island, cellular (GP: ×)
│   │   ├─ Differential evolution: DE, jDE, JADE, SHADE, L-SHADE, SaDE, EPSDE, CoDE, MDE_pBX
│   │   ├─ Evolution strategies: (μ/μW, λ)-ES, CMA-ES, (1+1)-ES, xNES
│   │   ├─ Evolutionary programming: FEP
│   │   └─ Biogeography-based optimization, SOMA
│   ├─ Estimation-of-distribution / model-based ........... "estimation-of-distribution"
│   │   └─ UMDA, EMNA, CEM, cGA, PBIL (BOA: ×)
│   ├─ Swarm intelligence ................................. **"swarm-intelligence"**
│   │   ├─ PSO family: lbest, constriction, bare-bones, QPSO, CLPSO, FIPS, BPSO, CPSO
│   │   ├─ Ant-based: ACS / AS / MMAS on permutations (continuous "aco" exists)
│   │   ├─ Pack/herd metaphors: GWO, WOA, salp, HHO, dragonfly, GOA, sparrow, CSO, krill, FSS, bees
│   │   └─ Glowworm (niching track)
│   ├─ Physics-inspired ................................... **"physics-inspired"**
│   │   └─ GSA, BBBC, water cycle, charged system search, electromagnetism, central force, equilibrium, snow ablation
│   ├─ Nature-inspired (non-swarm) ......................... **"nature-inspired"**
│   │   └─ FPA, BFOA, ALO, MFO, MPA, BOA, slime mould, SOS, IWO, IWD, seagull, hyena, elephant, penguin,
│   │      Aquila, vultures, reptile, gorilla, porcupine, parrot, social spiders, free search
│   ├─ Human-based / socio-inspired ........................ "human-based"
│   │   └─ TLBO, Jaya, ICA, BSO, political optimizer, HBO, cultural algorithm, northern goshawk
│   ├─ Immune-inspired ..................................... "immune-inspired"
│   │   └─ CLONALG, opt-aiNet (niching track)
│   ├─ Math-based (no metaphor) ............................ "math-based"
│   │   └─ SCA, spiral optimization
│   ├─ Music-inspired ..................................... **"music-inspired"** (harmony search exists)
│   ├─ Greedy .............................................. **"greedy"** (greedy population search exists)
│   └─ Baseline ............................................ "baseline"
│       └─ random search
├─ Hybrid / memetic ........................................ "memetic"
│   └─ memetic GA, scatter search, shuffled frog leaping, cooperative coevolution
└─ Tracks requiring a core extension
    ├─ Multi-objective: NSGA-II, MOEA/D, MOPSO, SPEA2, SMS-EMOA, NSGA-III, DEMO
    └─ Niching / multimodal: niche PSO, crowding DE, glowworm, opt-aiNet
```

Domain mapping: every algorithm marked `real` in Table A uses `domain: "real"` and works on `[minValue, maxValue]^n`; `categorical (binary)` algorithms require every dimension to have exactly two categories (`knapsack-categorical`, Max-Cut, Max-SAT, LABS); `categorical (permutation)` algorithms require all dimensions to share one category set whose size equals `ndims` (TSP, QAP, flow-shop, N-Queens with the row encoding). Section 5.5 proposes the optional `representation` hint that lets a plugin detect this without guessing.

---
## 4. Master comprehensive tables

Three tables list **every candidate** with all the data needed to decide and to implement:

- **Table A — identity and evidence:** proposed plugin id, algorithm, subcategory (Section 3), domain, year of first publication, the citable origin (first author, DOI; when the original venue has no DOI — e.g. Deb & Agrawal's SBX in *Complex Systems*, Goldberg & Lingle's PMX, Baluja's PBIL — the closest DOI-bearing reference is shown and the original is cited in the card), approximate citation count, tier and kind.
- **Table B — what to implement:** the core update rule in one line (enough to recognise the algorithm; full pseudocode in Sections 6–7), parameters with defaults and `[min–max, step]`, boundary handling (Section 5.3), minimum population, cost per iteration, effort, shared utilities it depends on (Section 5.7) and implementation notes.
- **Table C — tracks:** multi-objective and niching algorithms that need the core extension of Section 8.4.

Row ranges of Table A by family: 1–9 differential evolution · 10–14 evolution strategies / CMA-ES / evolutionary programming · 15–21 genetic algorithms · 22–27 estimation-of-distribution and model-based · 28–37 PSO family · 38–96 swarm, nature-, physics- and human-inspired (in rough order of relevance), immune, memetic, ant colony system · 97–113 trajectory and direct-search methods · 114–115 hybrid.

**Footnotes.** ¹ `≈ cites` = OpenAlex `cited_by_count` on 2026-12-26; it measures popularity, not quality (see Section 2.3). ² Tier **1** = implement first, 2 = second, 3 = optional, × = not recommended. ³ Kind: **P** population-based, **MB** model-based population, **T** trajectory (the `population` parameter is the number of independent restarts/chains), **H** hybrid/memetic. "× width" means "multiplied by `maxValue − minValue`". Evals = objective-function evaluations per iteration (N = population, n = dimensions).

#### Table A — Identity, origin and evidence

| # | Plugin id | Algorithm | Subcategory | Domain | Year | Origin (first author, DOI) | ≈ cites¹ | Tier² | Kind³ |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `de` | Differential Evolution (multi-strategy) | evolutionary | real | 1997 | Storn 1997, `10.1023/A:1008202821328` | 33589 | **1** | P |
| 2 | `lshade` | L-SHADE (success-history adaptive DE + linear population reduction) | evolutionary | real | 2014 | Tanabe 2014, `10.1109/CEC.2014.6900380` | 2362 | **1** | P |
| 3 | `jde` | Self-Adapting DE (jDE) | evolutionary | real | 2006 | Brest 2006, `10.1109/TEVC.2006.872133` | 3363 | 3 | P |
| 4 | `jade` | JADE (adaptive DE with optional external archive) | evolutionary | real | 2009 | Zhang 2009, `10.1109/TEVC.2009.2014613` | 4110 | 3 | P |
| 5 | `shade` | SHADE (success-history adaptive DE) | evolutionary | real | 2013 | Tanabe 2013, `10.1109/CEC.2013.6557555` | 1961 | 3 | P |
| 6 | `sade` | SaDE (strategy adaptation DE) | evolutionary | real | 2009 | Qin 2009, `10.1109/TEVC.2008.927706` | 3904 | 3 | P |
| 7 | `epsde` | EPSDE (ensemble of parameters and strategies) | evolutionary | real | 2011 | Mallipeddi 2011, `10.1016/j.asoc.2010.04.024` | 1447 | 3 | P |
| 8 | `code` | CoDE (composite trial vector generation) | evolutionary | real | 2011 | Wang 2011, `10.1109/TEVC.2010.2087271` | 1524 | 3 | P |
| 9 | `mdepbx` | MDE_pBX (adaptive DE with p-best crossover) | evolutionary | real | 2012 | Islam 2012, `10.1109/TSMCB.2011.2167966` | 642 | 3 | P |
| 10 | `cmaes` | Covariance Matrix Adaptation Evolution Strategy | evolutionary | real | 2001 | Hansen 2001, `10.1162/106365601750190398` | 6045 | **1** | P |
| 11 | `es` | Evolution Strategy (μ/μ_W, λ) with individual step sizes | evolutionary | real | 1993 | Bäck 1993, `10.1162/evco.1993.1.1.1` | 2561 | **1** | P |
| 12 | `one-plus-one-es` | (1+1)-ES with the 1/5 success rule | trajectory | real | 1973 | Beyer 2002, `10.1023/A:1015059928466` | 3590 | 2 | T |
| 13 | `fep` | Fast Evolutionary Programming | evolutionary | real | 1999 | Yao 1999, `10.1109/4235.771163` | 4194 | 3 | P |
| 14 | `nes-xnes` | Natural Evolution Strategy (xNES) | evolutionary | real | 2010 | Glasmachers 2010, `10.1145/1830483.1830557` | 277 | 3 | MB |
| 15 | `ga-real` | Real-coded Genetic Algorithm (SBX / BLX + polynomial mutation) | evolutionary | real | 1993 | Eshelman 1993, `10.1016/B978-0-08-094832-4.50018-0` | 1935 | **1** | P |
| 16 | `ga-permutation` | Permutation Genetic Algorithm (OX / PMX + swap / inversion) | evolutionary | categorical (permutation) | 1985 | Larrañaga 1999, `10.1023/A:1006529012972` | 1061 | **1** | P |
| 17 | `chc` | CHC adaptive search (real-coded) | evolutionary | real | 1991 | Eshelman 1991, `10.1016/B978-0-08-050684-5.50020-3` | 1130 | 3 | P |
| 18 | `aga` | Adaptive probabilities of crossover and mutation (AGA) | evolutionary | real | 1994 | Srinivas 1994, `10.1109/21.286385` | 2805 | 3 | P |
| 19 | `island-ga` | Island-model GA | evolutionary | real | 2000 | Cantú-Paz 2000, `10.1007/978-1-4615-4369-5` | 827 | 3 | P |
| 20 | `cellular-ga` | Cellular GA (structured population) | evolutionary | real | 2008 | Alba 2008, `10.1007/978-0-387-77610-1` | 196 | 3 | P |
| 21 | `gp` | Genetic Programming | evolutionary | trees (not vectors) | 1992 | Koza 1994, `10.1007/BF00175355` | 2258 | × | P |
| 22 | `umda` | Univariate Marginal Distribution Algorithm (Gaussian UMDA) | estimation-of-distribution | real | 1996 | Mühlenbein 1996, `10.1007/3-540-61723-X_983` | 56 | **1** | MB |
| 23 | `emna` | Estimation of Multivariate Normal Algorithm (EMNA_global) | estimation-of-distribution | real | 2002 | Larrañaga 2002, `10.1007/978-1-4615-1539-5` | 1114 | 2 | MB |
| 24 | `cem` | Cross-Entropy Method | estimation-of-distribution | real | 1997 | Rubinstein 1997, `10.1016/S0377-2217(96)00385-2` | 922 | 2 | MB |
| 25 | `cga` | Compact Genetic Algorithm | estimation-of-distribution | categorical (binary) | 1999 | Harik 1999, `10.1109/4235.797971` | 1025 | 3 | MB |
| 26 | `pbil` | Population-Based Incremental Learning | estimation-of-distribution | categorical (binary) | 1994 | Pelikan 2002, `10.1023/A:1013500812258` | 692 | 3 | MB |
| 27 | `boa` | Bayesian Optimization Algorithm | estimation-of-distribution | categorical (binary) | 2000 | Pelikan 2000, `10.1162/106365600750078808` | 315 | × | MB |
| 28 | `pso-lbest` | Local-best PSO (population topologies) | swarm-intelligence | real | 2002 | Kennedy 2002, `10.1109/CEC.2002.1004493` | 1699 | **1** | P |
| 29 | `pso-cf` | Constriction-factor PSO (Clerc–Kennedy) | swarm-intelligence | real | 2002 | Clerc 2002, `10.1109/4235.985692` | 10011 | 2 | P |
| 30 | `bbpso` | Bare-bones PSO | swarm-intelligence | real | 2003 | Kennedy 2003, `10.1109/SIS.2003.1202251` | 804 | 2 | P |
| 31 | `qpso` | Quantum-behaved PSO | swarm-intelligence | real | 2004 | Sun 2004, `10.1109/CEC.2004.1330875` | 1547 | 2 | P |
| 32 | `clpso` | Comprehensive Learning PSO | swarm-intelligence | real | 2006 | Liang 2006, `10.1109/TEVC.2005.857610` | 3943 | 2 | P |
| 33 | `apso` | Adaptive PSO (evolution-state estimation) | swarm-intelligence | real | 2009 | Zhan 2009, `10.1109/TSMCB.2009.2015956` | 2252 | 3 | P |
| 34 | `fips` | Fully Informed Particle Swarm | swarm-intelligence | real | 2004 | Mendes 2004, `10.1109/TEVC.2004.826074` | 1848 | 3 | P |
| 35 | `fdr-pso` | Fitness-Distance-Ratio based PSO | swarm-intelligence | real | 2003 | Peram 2003, `10.1109/SIS.2003.1202264` | 537 | 3 | P |
| 36 | `bpso` | Binary PSO | swarm-intelligence | categorical (binary) | 1997 | Kennedy 1997, `10.1109/ICSMC.1997.637339` | 4439 | **1** | P |
| 37 | `cpso` | Cooperative (co-evolving) PSO | swarm-intelligence | real | 2004 | vandenBergh 2004, `10.1109/TEVC.2004.826069` | 2237 | 3 | P |
| 38 | `gwo` | Grey Wolf Optimizer | swarm-intelligence | real | 2014 | Mirjalili 2014, `10.1016/j.advengsoft.2013.12.007` | 22964 | **1** | P |
| 39 | `woa` | Whale Optimization Algorithm | swarm-intelligence | real | 2016 | Mirjalili 2016, `10.1016/j.advengsoft.2016.01.008` | 16465 | **1** | P |
| 40 | `salp` | Salp Swarm Algorithm | swarm-intelligence | real | 2017 | Mirjalili 2017, `10.1016/j.advengsoft.2017.07.002` | 5480 | 2 | P |
| 41 | `sca` | Sine Cosine Algorithm | math-based | real | 2016 | Mirjalili 2016, `10.1016/j.knosys.2015.12.022` | 6225 | 2 | P |
| 42 | `hho` | Harris Hawks Optimization | swarm-intelligence | real | 2019 | Heidari 2019, `10.1016/j.future.2019.02.028` | 7122 | 2 | P |
| 43 | `tlbo` | Teaching–Learning-Based Optimization | human-based | real | 2011 | Rao 2011, `10.1016/j.cad.2010.12.015` | 5702 | 2 | P |
| 44 | `jaya` | Jaya algorithm | human-based | real | 2016 | Rao 2016, `10.5267/j.ijiec.2015.8.004` | 2528 | 3 | P |
| 45 | `fpa` | Flower Pollination Algorithm | nature-inspired | real | 2012 | Yang 2012, `10.1007/978-3-642-32894-7_27` | 2599 | 2 | P |
| 46 | `gsa` | Gravitational Search Algorithm | physics-inspired | real | 2009 | Rashedi 2009, `10.1016/j.ins.2009.03.004` | 8079 | 2 | P |
| 47 | `bbbc` | Big Bang–Big Crunch | physics-inspired | real | 2006 | Erol 2006, `10.1016/j.advengsoft.2005.04.005` | 1741 | 2 | P |
| 48 | `bbo` | Biogeography-Based Optimization | evolutionary | real | 2008 | Simon 2008, `10.1109/TEVC.2008.919004` | 4592 | 2 | P |
| 49 | `cso` | Competitive Swarm Optimizer | swarm-intelligence | real | 2015 | Cheng 2015, `10.1109/TCYB.2014.2322602` | 1120 | 2 | P |
| 50 | `bfo` | Bacterial Foraging Optimization Algorithm | nature-inspired | real | 2002 | Passino 2002, `10.1109/MCS.2002.1004010` | 3356 | 3 | P |
| 51 | `alo` | Ant Lion Optimizer | nature-inspired | real | 2015 | Mirjalili 2015, `10.1016/j.advengsoft.2015.01.010` | 3628 | 3 | P |
| 52 | `mfo` | Moth-Flame Optimization | nature-inspired | real | 2015 | Mirjalili 2015, `10.1016/j.knosys.2015.07.006` | 4960 | 3 | P |
| 53 | `dragonfly` | Dragonfly Algorithm | swarm-intelligence | real | 2016 | Mirjalili 2016, `10.1007/s00521-015-1920-1` | 3011 | 3 | P |
| 54 | `goa` | Grasshopper Optimisation Algorithm | swarm-intelligence | real | 2017 | Saremi 2017, `10.1016/j.advengsoft.2017.01.004` | 2968 | 3 | P |
| 55 | `mvo` | Multi-Verse Optimizer | physics-inspired | real | 2016 | Mirjalili 2016, `10.1007/s00521-015-1870-7` | 3185 | 3 | P |
| 56 | `mpa` | Marine Predators Algorithm | nature-inspired | real | 2020 | Faramarzi 2020, `10.1016/j.eswa.2020.113377` | 2681 | 3 | P |
| 57 | `boa` | Butterfly Optimization Algorithm | nature-inspired | real | 2019 | Arora 2019, `10.1007/s00500-018-3102-4` | 1923 | 3 | P |
| 58 | `slime` | Slime Mould Algorithm | nature-inspired | real | 2020 | Li 2020, `10.1016/j.future.2020.03.055` | 3297 | 3 | P |
| 59 | `sparrow` | Sparrow Search Algorithm | swarm-intelligence | real | 2020 | Xue 2020, `10.1080/21642583.2019.1708830` | 4277 | 3 | P |
| 60 | `wca` | Water Cycle Algorithm | physics-inspired | real | 2012 | Eskandar 2012, `10.1016/j.compstruc.2012.07.010` | 1786 | 3 | P |
| 61 | `css` | Charged System Search | physics-inspired | real | 2010 | Kaveh 2010, `10.1007/s00707-009-0270-4` | 1470 | 3 | P |
| 62 | `em` | Electromagnetism-like Mechanism | physics-inspired | real | 2003 | Birbil 2003, `10.1023/A:1022452626305` | 836 | 3 | P |
| 63 | `cfo` | Central Force Optimization | physics-inspired | real | 2007 | Formato 2007, `10.2528/PIER07082403` | 585 | 3 | P |
| 64 | `eo` | Equilibrium Optimizer | physics-inspired | real | 2020 | Faramarzi 2020, `10.1016/j.knosys.2019.105190` | 2546 | 3 | P |
| 65 | `spiral` | Spiral Optimization | math-based | real | 2011 | Tamura 2011, `10.1109/ICSMC.2011.6083926` | 47 | 3 | P |
| 66 | `sos` | Symbiotic Organisms Search | nature-inspired | real | 2014 | Cheng 2014, `10.1016/j.compstruc.2014.03.007` | 1736 | 3 | P |
| 67 | `sfla` | Shuffled Frog Leaping Algorithm | memetic | real | 2006 | Eusuff 2006, `10.1080/03052150500384759` | 1275 | 3 | P |
| 68 | `kh` | Krill Herd | nature-inspired | real | 2012 | Gandomi 2012, `10.1016/j.cnsns.2012.05.010` | 2033 | 3 | P |
| 69 | `fss` | Fish School Search | swarm-intelligence | real | 2008 | Filho 2008, `10.1109/ICSMC.2008.4811695` | 272 | 3 | P |
| 70 | `bees` | Bees Algorithm | swarm-intelligence | real | 2006 | Pham 2009, `10.1243/09544062JMES1494` | 279 | 3 | P |
| 71 | `ica` | Imperialist Competitive Algorithm | human-based | real | 2007 | Atashpaz-Gargari 2007, `10.1109/CEC.2007.4425083` | 2962 | 3 | P |
| 72 | `bso` | Brain Storm Optimization | human-based | real | 2011 | Shi 2011, `10.1007/978-3-642-21515-5_36` | 892 | 3 | P |
| 73 | `political` | Political Optimizer | human-based | real | 2020 | Askari 2020, `10.1016/j.knosys.2020.105709` | 676 | 3 | P |
| 74 | `hbo` | Heap-based Optimizer | human-based | real | 2020 | Askari 2020, `10.1016/j.eswa.2020.113702` | 399 | 3 | P |
| 75 | `iwo` | Invasive Weed Optimization | nature-inspired | real | 2006 | Mehrabian 2006, `10.1016/j.ecoinf.2006.07.003` | 1537 | 3 | P |
| 76 | `iwd` | Intelligent Water Drops | nature-inspired | real | 2008 | Shah‐Hosseini 2008, `10.1108/17563780810874717` | 195 | 3 | P |
| 77 | `freesearch` | Free Search | — | real | 2005 | Penev 2005, `10.1016/j.ins.2004.09.001` | 99 | 3 | P |
| 78 | `soma` | Self-Organizing Migrating Algorithm | evolutionary | real | 2004 | Zelinka 2016, `10.1007/978-3-319-28161-2_1` | 66 | 3 | P |
| 79 | `seagull` | Seagull Optimization Algorithm | nature-inspired | real | 2019 | Dhiman 2019, `10.1016/j.knosys.2018.11.024` | 1289 | 3 | P |
| 80 | `hyena` | Spotted Hyena Optimizer | nature-inspired | real | 2017 | Dhiman 2017, `10.1016/j.advengsoft.2017.05.014` | 1115 | 3 | P |
| 81 | `elephant` | Elephant Herding Optimization | nature-inspired | real | 2016 | Wang 2016, `10.1504/IJBIC.2016.081335` | 338 | 3 | P |
| 82 | `penguin` | Emperor Penguin Optimizer | nature-inspired | real | 2018 | Dhiman 2018, `10.1016/j.knosys.2018.06.001` | 751 | 3 | P |
| 83 | `aquila` | Aquila Optimizer | nature-inspired | real | 2021 | Abualigah 2021, `10.1016/j.cie.2021.107250` | 2476 | 3 | P |
| 84 | `vultures` | African Vultures Optimization Algorithm | nature-inspired | real | 2021 | Abdollahzadeh 2021, `10.1016/j.cie.2021.107408` | 1600 | 3 | P |
| 85 | `reptile` | Reptile Search Algorithm | nature-inspired | real | 2022 | Abualigah 2022, `10.1016/j.eswa.2021.116158` | 1633 | 3 | P |
| 86 | `gorilla` | Artificial Gorilla Troops Optimizer | nature-inspired | real | 2021 | Abdollahzadeh 2021, `10.1002/int.22535` | 1168 | 3 | P |
| 87 | `porcupine` | Crested Porcupine Optimizer | nature-inspired | real | 2024 | Abdel-Basset 2024, `10.1016/j.knosys.2023.111257` | 772 | 3 | P |
| 88 | `snowball` | Snow Ablation Optimizer | physics-inspired | real | 2023 | Deng 2023, `10.1016/j.eswa.2023.120069` | 534 | 3 | P |
| 89 | `parrot` | Parrot Optimizer | nature-inspired | real | 2024 | Lian 2024, `10.1016/j.compbiomed.2024.108064` | 555 | 3 | P |
| 90 | `goshawk` | Northern Goshawk Optimization | human-based | real | 2022 | Dehghani 2022, `10.1038/s41598-022-14225-7` | 308 | 3 | P |
| 91 | `social-spider` | Social Spider Optimization | nature-inspired | real | 2013 | Cuevas 2013, `10.1016/j.eswa.2013.05.041` | 632 | 3 | P |
| 92 | `spider` | Social Spider Algorithm | nature-inspired | real | 2015 | Yu 2015, `10.1016/j.asoc.2015.02.014` | 469 | 3 | P |
| 93 | `clonal` | CLONALG (Clonal Selection Algorithm) | immune-inspired | real | 2002 | de Castro 2002, `10.1109/TEVC.2002.1011539` | 2438 | 3 | P |
| 94 | `cultural` | Cultural Algorithm | human-based | real | 1994 | — | — | 3 | P |
| 95 | `coev` | Cooperative Coevolution with random grouping | evolutionary | real | 1994 | Potter 1994, `10.1007/3-540-58484-6_269` | 1726 | 3 | H |
| 96 | `acs` | Ant Colony System (permutation problems) | swarm-intelligence | categorical (permutation) | 1997 | Dorigo 1997, `10.1109/4235.585892` | 9145 | **1** | P |
| 97 | `sa` | Simulated Annealing (multi-chain, adaptive T0) | trajectory | real | 1983 | Kirkpatrick 1983, `10.1126/science.220.4598.671` | 54627 | **1** | T |
| 98 | `sa-categorical` | Simulated Annealing for categorical domains | trajectory | categorical | 1983 | Kirkpatrick 1983, `10.1126/science.220.4598.671` | 54627 | 2 | T |
| 99 | `pta` | Parallel Tempering (replica exchange) | trajectory | real | 1986 | Swendsen 1986, `10.1103/PhysRevLett.57.2607` | 2555 | 3 | T |
| 100 | `asa` | Adaptive Simulated Annealing (very fast simulated reannealing) | trajectory | real | 1989 | Ingber 1989, `10.1016/0895-7177(89)90202-1` | 1504 | 3 | T |
| 101 | `ta` | Threshold Accepting | trajectory | real | 1990 | Dueck 1990, `10.1016/0021-9991(90)90201-B` | 1482 | 3 | T |
| 102 | `tabu` | Tabu Search for continuous functions | trajectory | real | 1986 | Glover 1986, `10.1016/0305-0548(86)90048-1` | 5783 | 2 | T |
| 103 | `ils` | Iterated Local Search | trajectory | real | 2003 | Lourenço 2003, `10.1007/0-306-48056-5_11` | 747 | 2 | T |
| 104 | `hc` | Stochastic hill climbing with random restarts | trajectory | real | 1958 | — | — | 2 | T |
| 105 | `vns` | Variable Neighborhood Search | trajectory | real | 1997 | Mladenović 1997, `10.1016/S0305-0548(97)00031-2` | 5392 | 3 | T |
| 106 | `grasp` | GRASP (greedy randomized adaptive search procedure) | trajectory | categorical / real | 1995 | Feo 1995, `10.1007/BF01096763` | 3431 | 3 | T |
| 107 | `gls` | Guided Local Search | trajectory | real | 1999 | Voudouris 1999, `10.1016/S0377-2217(98)00099-X` | 546 | 3 | T |
| 108 | `nelder-mead` | Nelder–Mead simplex | trajectory | real | 1965 | Nelder 1965, `10.1093/comjnl/7.4.308` | 35125 | 2 | T |
| 109 | `hooke-jeeves` | Hooke–Jeeves pattern search | trajectory | real | 1961 | Hooke 1961, `10.1145/321062.321069` | 5141 | 2 | T |
| 110 | `pattern-search` | Bound-constrained pattern search (Lewis–Torczon) | trajectory | real | 1999 | Lewis 1999, `10.1137/S1052623496300507` | 582 | 3 | T |
| 111 | `direct` | DIRECT (Lipschitz partitioning) | trajectory | real | 1993 | Jones 1993, `10.1007/BF00941892` | 2448 | 3 | T |
| 112 | `mads` | Mesh Adaptive Direct Search | trajectory | real | 2006 | Audet 2006, `10.1137/040603371` | 1573 | 3 | T |
| 113 | `random-search` | Random search (blind) | baseline | real | 1958 | Brooks 1958, `10.1287/opre.6.2.244` | 414 | **1** | P |
| 114 | `memetic` | Memetic GA (ga-real + Hooke–Jeeves local search) | memetic | real | 2012 | Neri 2012, `10.1016/j.swevo.2011.11.003` | 817 | 2 | H |
| 115 | `scatter` | Scatter Search (real-coded) | memetic | real | 2003 | Laguna 2003, `10.1007/978-1-4615-0337-8` | 350 | 2 | H |

#### Table B — What to implement: update rule, parameters, bounds, cost and dependencies

| Plugin id | Core update to implement | Parameters (defaults; [min–max, step]) | Boundary handling | Min pop. | Cost per iteration | Effort | Shared utilities | Notes |
|---|---|---|---|---|---|---|---|---|
| `de` | mutant v = x_r1 + F·(x_r2 − x_r3) (also best/1, current-to-best/1, rand/2, best/2); binomial crossover with j_rand; greedy 1-to-1 replacement of the parent | strategy=rand/1/bin · F=0.5 [0–2, .01] · CR=0.9 [0–1, .01] · dither=false | WRAP or MIDPOINT | 4 | N evals; O(N·n) | M | — | Anchor of the whole DE family (33k+ citations). Use NP ≈ 5–10·n, CR 0.1–0.3 for separable, 0.9 for rotated/multimodal |
| `lshade` | current-to-pbest/1 with external archive; F_i ~ Cauchy(M_F, 0.1), CR_i ~ N(M_CR, 0.1); H = 6 memories updated with Lehmer / arithmetic means of successful values; NP decreases linearly to N_min | H=6 [2–20, 1] · pBestRate=0.11 [.05–.5, .01] · archiveRate=1.4 [0–3, .1] · nMin=4 [2–10, 1] | MIDPOINT ((bound + parent)/2) | 5 | N evals; O(N·n) | L | — | Best-performing lineage on CEC 2014/2017 single-objective benchmarks; `population` = NP_init (≈18·n in the authors' code) |
| `jde` | DE/rand/1/bin where each individual carries its own F and CR, re-drawn with probability τ1 = τ2 = 0.1 from [0.1, 0.9] and [0, 1] | F=0.5 · CR=0.9 · tau1=0.1 · tau2=0.1 (auto-adapted) | MIDPOINT | 4 | N evals; O(N·n) | S | — | Historically important; superseded by SHADE/L-SHADE ideas. Implement only for completeness |
| `jade` | current-to-pbest/1 with archive; μ_F, μ_CR adapted with c = 0.1 from successful F (Lehmer mean) and CR (mean) values | p=0.05 · c=0.1 · archive=NP | MIDPOINT | 4 | N evals; O(N·n) | M | — | Precursor of SHADE/L-SHADE |
| `shade` | JADE with a memory of H = 6 (M_F, M_CR) pairs sampled per individual | H=6 · p=0.11 · archive=NP | MIDPOINT | 4 | N evals; O(N·n) | M | — | L-SHADE without population reduction; skip if L-SHADE exists |
| `sade` | pool of 4 mutation strategies with probabilities learned over a learning period LP; self-adaptive F, CR | LP=50 | MIDPOINT | 4 | N evals; O(N·n) | M | — | Complexity not justified by benchmark gains |
| `epsde` | ensemble of three (F, CR, strategy) combinations, self-adapted per individual | as in paper | MIDPOINT | 4 | N evals; O(N·n) | M | — |  |
| `code` | random pick of rand/1, rand/2 or current-to-rand/1 with (F, CR) ∈ {(1, .1), (1, .9), (.8, .2)} | none | MIDPOINT | 4 | N evals; O(N·n) | S | — | Simplest 'modern' DE variant |
| `mdepbx` | current-to-best/1 with F ~ Cauchy(0.5, 0.3) per generation; p-best crossover with adaptive CR per individual | as in paper | MIDPOINT | 4 | N evals; O(N·n) | M | — |  |
| `cmaes` | λ = 4 + ⌊3 ln n⌋ offspring ~ N(m, σ²C); recombine the μ = ⌊λ/2⌋ best with log weights; cumulation paths p_σ, p_c; rank-one + rank-μ covariance update; cumulative step-size control | sigma=0.5 (× domain width) [0.01–1, .01] · mu=0 (auto) [0–λ, 1] · covariance=auto|full|diagonal · boundaryHandling=penalty|clamp | PENALTY f(x_repaired) + α‖x − x_repaired‖² | auto (λ) | λ evals; O(λ·n²) + O(n³) eigendecomposition (amortised) | L | linalg.ts | Strongest principled method for non-separable ill-conditioned problems; use diagonal covariance when n > 50 |
| `es` | μ best parents recombined (intermediate) into one child; σ'_j = σ_j·exp(τ0·N(0,1) + τ1·N_j(0,1)), x'_j = x_j + σ'_j·N_j(0,1); comma or plus selection | mu=5 [1–λ, 1] · sigma=0.1 (× width) [1e-3–1, .01] · selection=comma|plus | REFLECT | 4 | λ evals; O(λ·n) | M | — | Classic self-adaptation (Rechenberg, Schwefel, Bäck). τ0 = 1/√(2n), τ1 = 1/√(2√n) |
| `one-plus-one-es` | x' = x + σ·N(0, I); accept if better; every `window` trials compare the success rate with 0.2 and multiply/divide σ by 1.5 | sigma=0.1 (× width) · successTarget=0.2 · window=n (≥5) · factor=1.5 | REFLECT | — | 1 eval; O(n) | S | — | Simplest self-adaptive method; excellent pedagogical baseline |
| `fep` | one Cauchy-mutated offspring per parent; q-fold pairwise tournament selection; (μ+λ) survivor selection; σ self-adaptation | q=10 · sigma0 | CLAMP | 4 | λ evals; O(q·λ) | M | — | Source of the 23-function test suite used by the repo |
| `nes-xnes` | update a Gaussian search distribution along the natural gradient of expected fitness (exponential parameterisation) | population=λ (auto) | PENALTY / none | auto | λ evals; O(λ·n² + n³) | L | linalg.ts | Research-grade; interesting for black-box gradients |
| `ga-real` | tournament selection → crossover (SBX η_c, BLX-α, uniform or arithmetic) → polynomial mutation (η_m, p_m = 1/n) → generational replacement with elitism | crossover=sbx|blxAlpha|uniform|arithmetic · crossoverRate=0.9 [.5–1, .01] · etaC=20 [2–100, 1] · alpha=0.5 · mutationRate=0 (0 = 1/n) [0–1, .01] · etaM=20 [2–100, 1] · tournamentSize=2 [2–10, 1] · eliteCount=1 [0–N, 1] | CLAMP (SBX re-samples out-of-bounds children) | 4 | N evals; O(N·n) | M | selection.ts, crossover.ts, mutation.ts | Original SBX paper (Deb & Agrawal 1995, Complex Systems) has no DOI → cite Deb & Beyer 2001 + BLX |
| `ga-permutation` | tournament selection → permutation crossover (OX, PMX, CX or ERX) → permutation mutation (swap, insert, invert, scramble) → elitist generational replacement | crossover=ox|pmx|cx|erx · crossoverRate=0.9 · mutation=invert|swap|insert|scramble · mutationRate=0.2 [0–1, .01] · tournamentSize=2 · eliteCount=1 | n/a (permutation repair after operators) | 4 | N evals; O(N·n²) worst case | M | permutation.ts + `representation` hint | Pairs with TSP / QAP / N-Queens / flow-shop gold standards; the existing `genetic` (uniform crossover + repair) already handles small permutation problems |
| `chc` | half-uniform crossover with incest prevention (Hamming-distance threshold), no mutation, restart by scattering divergent copies of the best | threshold decay · population | CLAMP | 4 | N evals; O(N·n) | M | — | Strong classic real-coded GA |
| `aga` | p_c and p_m raised for low-quality individuals and lowered for high-quality ones (linear mapping) | k1=1, k2=0.5, k3=1, k4=0.5 | CLAMP | 4 | N evals; O(N·n) | S | — | Implement as `adaptation=aga` option of `ga-real`, not as a separate plugin |
| `island-ga` | several subpopulations evolved independently with periodic migration of the best individuals | subpopulations=4 · migrationInterval=10 · migrationRate=0.1 | CLAMP | 8 | N evals; O(N·n) | M | — | Population-structure pattern; also applicable to DE/PSO |
| `cellular-ga` | individuals placed on a grid; mating restricted to a small neighbourhood → slow diffusion of good building blocks | neighbourhood=VN2|L5|compact | CLAMP | 9 | N evals; O(N·n) | M | — |  |
| `gp` | tree representation, subtree crossover and mutation | — | n/a | — | — | L | — | Not a fit for the vector-based `IMetaheuristic` contract (needs expression trees, evaluation, typing); consider a separate library |
| `umda` | truncate to the best ⌈r·N⌉ individuals, estimate per-dimension mean and standard deviation, resample N new individuals (keep elites) | selectionRatio=0.5 [.1–.9, .05] · eliteCount=1 [0–N, 1] · varianceFloor=0 (× width) [0–.1, .001] | CLAMP | 4 | N evals; O(N·n) | S | — | Simplest EDA; ideal to teach 'estimate → sample' and to show premature variance collapse |
| `emna` | same as UMDA but estimates the full covariance matrix of the selected set and samples through a Cholesky factor | selectionRatio=0.5 · eliteCount=1 · regularization=1e-6 | CLAMP | n+2 recommended | N evals; O(N·n² + n³) | M | linalg.ts | Link between EDAs and CMA-ES (CMA-ES = cleverly weighted EMNA with cumulation) |
| `cem` | take the best ρ·N samples ('elite'), update mean/variance with smoothing α; repeat | eliteRatio=0.1 [.02–.5, .01] · smoothing=0.7 [0–1, .05] · varianceFloor=1e-4 | CLAMP | 10 | N evals; O(N·n) | S | — | Very popular in robotics/RL; close relative of UMDA |
| `cga` | probability vector p (one gene per dimension) walked by simulated tournaments of `population` virtual individuals | population (virtual) · convergence epsilon | n/a | 2 | 2 evals per generation; O(n) | S | — | No real population: `points` = the two tournament individuals |
| `pbil` | sample N bit-vectors from p, move p toward the best k by learning rate LR, mutate p slightly | LR=0.1 · mutProbability=0.02 · mutShift=0.05 | n/a | 10 | N evals; O(N·n) | S | — | Original TR (Baluja 1994) has no DOI → cite the EDA survey |
| `boa` | Bayesian-network structure learning (BDe metric + greedy edges) then sampling | — | n/a | — | — | L | — | Structure learning is too heavy for a zero-dependency browser library |
| `pso-lbest` | velocity update of PSO where gbest is replaced by the best particle of a neighbourhood (ring, random, von Neumann or star) | topology=ring|random|vonNeumann|star · neighborhoodSize=2 [1–N, 1] · omega, phiP, phiG (inherit pso defaults) | WRAP (inherit) | 4 | N evals; O(N·n·k) | S | neighbourhoods (selection.ts) | Subclass of `PSOMH_Real` exactly like `pso-with-leap`; less prone to premature convergence than gbest PSO |
| `pso-cf` | v ← χ·(v + φ1 r1 (pbest − x) + φ2 r2 (gbest − x)) with χ = 0.729, φ1 = φ2 = 1.49445; V_max clamping | chi=0.729 · c1=1.49445 · c2=1.49445 · vMax (fraction of width, 0 = off) | WRAP | 2 | N evals; O(N·n) | S | — | Convergence-guaranteed parameterisation |
| `bbpso` | x'_j ~ N((pbest_j + gbest_j)/2, |pbest_j − gbest_j|) (optionally uniform jump with probability p) | jumpProbability=0 [0–1, .05] | CLAMP | 2 | N evals; O(N·n) | S | — | No velocity, no coefficients |
| `qpso` | mbest = mean of personal bests; attractor p = φ1·pbest + φ2·gbest; x = p ± β·|mbest − x|·ln(1/u); β decreases linearly 1.0 → 0.5 | betaStart=1.0 · betaEnd=0.5 | WRAP or CLAMP | 2 | N evals; O(N·n) | M | — |  |
| `clpso` | each dimension learns from an exemplar (own or another particle's pbest, chosen with probability Pc); exemplars refreshed after `refreshingGap` non-improving generations; w 0.9 → 0.4 | learningProbMin=0.05 · learningProbMax=0.5 · refreshingGap=7 [1–50, 1] · omegaStart=0.9 · omegaEnd=0.4 · c=1.49445 | WRAP | 2 | N evals; O(N·n) | M | — | Strong on multimodal functions |
| `apso` | classify the swarm state (exploration / exploitation / convergence / jumping-out) from fitness statistics and adapt w, c1, c2; Cauchy elitist learning at convergence | as in paper | CLAMP | 5 | N evals; O(N·n) | L | — |  |
| `fips` | v = Σ_{k∈N(i)} w_k·(pbest_k − x_i) over informative neighbours (uniform weights) | topology=ring|VN|random | WRAP | 3 | N evals; O(N·n·k) | S | neighbourhoods |  |
| `fdr-pso` | adds a third term towards the neighbour maximising fitness/distance | c3=1 · epsilon | WRAP | 3 | N evals; O(N²·n) | S | — |  |
| `bpso` | standard velocity update; x_j = 1 with probability T(v_j) (sigmoid or the repo's S/V-shape transfer functions); |v| ≤ vMax | transfer=sigmoid|sShape1..4|vShape1..4 · vMax=4 [0.5–10, .5] · rule=standard|complement|elitist · omega, phiP, phiG | n/a (velocity clamp) | 2 | N evals; O(N·n) | S | binarizationFloat.ts, binarizationStrategy.ts (existing) | Requires every dimension to have exactly 2 categories |
| `cpso` | split the n dimensions into K swarms (factor variables), each optimises its slice with the others fixed | K (swarms) · context vector | WRAP | K·(≥2) | K·N evals; O(K·N·n) | M | — | Large-scale (n > 100) |
| `gwo` | α, β, δ = three best wolves; a = 2·(1 − t/T); A = 2a·r − a, C = 2r; x ← (X_α + X_β + X_δ)/3 | a=2 [0.5–4, .1] | CLAMP | 3 | N evals; O(N·n) | S | — | Parameter-light, very popular (23k+ citations); strong centre-of-domain bias (test with shifted benchmarks) |
| `woa` | a = 2 − 2t/T, A = 2a·r − a, C = 2r; if |A| < 1: x ← x* − A·D else random whale; with probability 0.5 spiral x ← D'·e^{bl}·cos(2πl) + x* | a=2 · b=1 [0.1–5, .1] | CLAMP | 2 | N evals; O(N·n) | S | — | 16k+ citations; visual spiral motion looks great in the 2D tab |
| `salp` | c1 = 2e^{−(4t/T)²}; leader: x_j = F_j ± c1·((ub − lb) c2 + lb); followers: x_j^i = (x_j^i + x_j^{i−1})/2 | none (c1 fixed schedule) | CLAMP | 2 | N evals; O(N·n) | S | — |  |
| `sca` | x ← x + r1·sin(r2)·|r3·P − x| or + r1·cos(r2)·|r3·P − x| (50/50), r1 = a − t·a/T | a=2 [0.5–4, .1] | CLAMP | 1 | N evals; O(N·n) | S | — | Metaphor-free update rule |
| `hho` | escaping energy E = 2E1(1 − t/T); |E| ≥ 1 exploration (random perch or perching around the rabbit), else soft/hard besiege with or without progressive rapid dives (Lévy flights) | beta=1.5 (Lévy exponent) [0.5–2, .1] | CLAMP | 2 | N evals; O(N·n) | M | levy.ts |  |
| `tlbo` | teacher phase: x ← x + r·(x_teacher − TF·mean(X)), TF ∈ {1, 2}; learner phase: x_i ← x_i + r·(x_i − x_j) towards the better of two learners | none | CLAMP | 2 | N evals (teacher) + N evals (learner) | S | — | No algorithm-specific parameters |
| `jaya` | x ← x + r1·(x_best − |x|) − r2·(x_worst − |x|) | none | CLAMP | 2 | N evals; O(N·n) | S | — | Parameter-free; metaphor-free |
| `fpa` | with probability p: global pollination x ← x + γ·L(λ)·(g* − x) (Lévy step), else local x ← x + ε(x_j^t − x_k^t) | switchProbability=0.8 [.5–1, .05] · levyScale=0.1 [1e-3–1, 1e-3] · levyBeta=1.5 | CLAMP | 2 | N evals; O(N·n) | S | levy.ts |  |
| `gsa` | G = G0·e^{−αt/T}; masses from ranked fitness; total force from the Kbest agents; a_i = F_i/M_i; v ← rand·v + a; x ← x + v | G0=100 [1–500, 1] · alpha=20 [1–100, 1] · kbestFinal=2 [1–N, 1] | WRAP or CLAMP | 2 | N evals; O(N²·n) | M | — | 8k+ citations |
| `bbbc` | centre of mass x_c = Σ x_i/f_i / Σ 1/f_i; new candidates x_c + N(0,1)·(ub − lb)/(2k) plus a chaotic uniform term shrinking with k | none (optional chaos factor) | CLAMP | 2 | N evals; O(N·n) | S | — | Very short implementation |
| `bbo` | immigration rate λ_i and emigration rate μ_i from the fitness rank; each SIV is replaced with probability λ_i by a SIV from an emigrant chosen ∝ μ; rare mutation | pModify=1 · I=1 · E=1 · pMutate=0.005 [0–0.1, .005] · eliteCount=2 | CLAMP | 2 | N evals (no new sampling: mutation only) | M | — |  |
| `cso` | random pairs compete; the loser moves towards the winner and the population mean: x_l ← x_l + r1(x_w − x_l) + φ·r2(x̄ − x_l), φ ~ U(−1, 1) | none (optional φ range) | CLAMP | 4 | N/2 evals per iteration (only losers evaluated); O(N·n) | S | — | Designed for large-scale problems (n = 100–2000) — fits the 502-dim trajectory tab |
| `bfo` | chemotaxis (tumble + up to Ns swim steps of size C), reproduction (split the better half), elimination–dispersal with probability Ped | swimLength=4 · stepSize=0.1 (× width) · chemotacticSteps=10 · reproductionSteps=5 · eliminationProbability=0.25 | WRAP | 4 | ≥N evals (N·Ns worst case) | L | — |  |
| `alo` | ants random-walk around a selected ant lion; radius shrinks as 10^w·t/T; elite guidance (mean of ant lion and elite) | w=6 | CLAMP | 2 | N evals; O(N·n) | M | — |  |
| `mfo` | moths spiral S = D·e^{bt}·cos(2πt) + F around flames (best sorted solutions); number of flames decreases linearly | b=1 · spiral t ∈ [−2, −1] | CLAMP | 2 | N evals; O(N·n) | S | — |  |
| `dragonfly` | step = s·S + a·A + c·C + f·F + e·E + w·ΔX_prev (separation, alignment, cohesion, food, enemy); Lévy walk when no neighbours | s=a=c=f=e=0.1 · w 0.9→0.2 | CLAMP | 5 | N evals; O(N²·n) | M | levy.ts |  |
| `goa` | x_i = c·Σ_{j≠i} c·(ub − lb)/2·S((x_j − x_i)/d²)·(x_j − x_i) + x_best, S = f·e^{−r/l} − e^{−r}; c decreases 1 → ~0 | cMin=1e-5 · cMax=1 · l=1.5 · f=0.5 | CLAMP | 2 | N evals; O(N²·n) | M | — |  |
| `mvo` | WEP = min + t·(max − min)/T: with probability WEP teleport a dimension to the best universe via a wormhole with TDR radius | WEPmin=0.2 · WEPmax=1 · p=6 | CLAMP | 2 | N evals; O(N·n) | S | — |  |
| `mpa` | three phases (Brownian / Lévy moves between prey and predator, switching by iteration third) + Fish Aggregating Devices effect | FADs=0.2 · P=0.5 | CLAMP | 2 | N evals; O(N·n) | M | levy.ts |  |
| `boa` | fragrance f = c·I^a; global move towards the best, local move towards a random neighbour (switch p) | p=0.8 · c=0.01→0.3 · a=0.1–0.4 | CLAMP | 2 | N evals; O(N·n) | S | — |  |
| `slime` | approach food (best), wrap food with oscillating weights vb ∈ [−a, a], vc ∈ [−1, b], vine spread between two random individuals | z=0.03 | CLAMP | 2 | N evals; O(N·n) | M | — |  |
| `sparrow` | producers (20%) search with exponential decay or flee; scroungers follow the best producer; scouts (10%) reconnaissance | ST=0.8 · producerRatio=0.2 · scoutRatio=0.1 · awarenessProbability=0.1 | CLAMP | 5 | N evals; O(N²·n) | M | — |  |
| `wca` | sea = best, rivers = next N_sr − 1, streams flow to rivers/sea; evaporation when close to the sea re-rains new streams | Nsr=4 · dmax=0.1 · C=2 | CLAMP | 5 | N evals; O(N·n) | M | — |  |
| `css` | charged particles with fitness-proportional charge; attraction/repulsion forces; move with velocity memory; charged memory | CMS=4 · a=0.1 (× width) | CLAMP | 2 | N evals; O(N²·n) | L | — |  |
| `em` | charge q_i ∝ exp(−n·(f_i − f_best)/Σ(f − f_best)); total force attracts to better, repels from worse; local search per coordinate | maxLocalIter=2 · lsAlpha=0.5 · beta? (local search strength) | CLAMP | 2 | N + local-search evals; O(N²·n) | M | localSearch.ts |  |
| `cfo` | particles attracted along lines to heavier (better) particles; acceleration ∝ mass/(distance² − 1) with pruning | α, β weights | CLAMP | 2 | N evals; O(N²·n) | M | — | Deterministic unless seeded randomness is added |
| `eo` | concentration update C = (C_eq − λ·X)/(λ·G) + λ·G·GP·F around an equilibrium pool (4 best + their mean); G = G0·e^{−βt/T} | a1=2 · a2=1 · GP=0.5 · V=1 | CLAMP | 5 | N evals; O(N·n) | S | — |  |
| `spiral` | x_i ← r·R_θ·(x_i − x*) + x* with R_θ the product of n(n−1)/2 two-dimensional rotations | r=0.95 [0.5–1, .01] · theta=π/4 [0.01–π, .01] | CLAMP | 2 | N evals; O(N·n²) | M | linalg.ts (rotation matrix) |  |
| `sos` | mutualism (towards the best via MV = (x_i + x_j)/2), commensalism (x_i + r·(x_best − x_j)), parasitism (random replacement vector vs x_j) | none | CLAMP | 2 | ≥N evals | S | — |  |
| `sfla` | frogs in memeplexes: worst frog leaps towards the best of the memeplex (or the global best, or a random frog); periodic shuffle | memeplexCount=5 · localIterations=5 | CLAMP | 10 | ≥N evals | M | — |  |
| `kh` | motion induced by neighbours + foraging motion + random diffusion; distances to food decrease | Nmax=0.01 · Vf=0.02 · Dmax∈[0.002, 0.01] · Cr=0.2 | CLAMP | 2 | N evals; O(N²·n) | M | — |  |
| `fss` | individual movement (random, feed if improved), instinctive movement (weighted by success), volitive movement (shrink/expand around the barycenter) | stepInd=0.01 · stepVol=0.001 (× width) · weightScale | CLAMP | 2 | N evals; O(N·n) | M | — | Close to the existing `afsa` |
| `bees` | scout sites ranked; elite sites recruit more foragers; neighbourhood patch shrinks when no improvement | m=3 · e=1 · nep=4 · nsp=2 · ngh=0.1 (× width) · shrink=0.9 | CLAMP | m+nep+nsp | N evals + recruit evals | M | — | Close to the existing `abc` |
| `ica` | countries split into empires; colonies assimilate towards the imperialist; imperialistic competition moves weak colonies; revolution | imperialists=10 · beta=2 · gamma=0.5 · xi=0.1 · revolutionRate=0.3 | CLAMP | 11 | N evals; O(N·n) | L | — |  |
| `bso` | k-means clustering of ideas; new idea from one or two cluster centres with log-sigmoid step; replace worst centre randomly | m=5 clusters · pOne=0.8 · pTwo→0.2 · pReplace=0.1–0.5 · k=20 | CLAMP | 5 | N evals; O(N·n·m·iters) | L | k-means |  |
| `political` | constituency allocation, election campaign (towards party leader), party switching, parliamentarism | nParties · nConstituencies · switchProbability | CLAMP | 8 | N evals | L | — |  |
| `hbo` | corporate rank hierarchy: heap tree of workers; each worker interacts with its superior and colleagues; degree-driven exploration | q (heap degree) · p | CLAMP | 4 | N evals | M | — |  |
| `iwo` | seeds dispersed with a normal distribution whose deviation shrinks linearly; better weeds produce more seeds; competitive exclusion keeps the best | maxSeeds · minSeeds · sigmaInit · sigmaFinal | CLAMP | 2 | N evals | S | — |  |
| `iwd` | drops move between nodes of a graph choosing edges ∝ (1 − soil)·f(velocity); soil increases on traversed edges | soil params (a, b, c, v_s) | CLAMP | 2 | N evals | M | — | Graph-oriented; fits TSP-style problems |
| `freesearch` | animals explore with walk radius adapted per sense plus 'sense' (selection sensitivity); recombination across animals | walk radius · population | CLAMP | 2 | N evals | M | — |  |
| `soma` | individuals migrate in steps towards the leader along PRT-vector-masked paths; step ≈ 0.11·path length | pathLength=3 · step=0.11 · PRT=0.1 · migrations | CLAMP | 2 | N·(steps) evals | M | — |  |
| `seagull` | spiral navigation towards the best prey with A, C coefficients and avoid-collision factor | fc=2 · a→0 linearly | CLAMP | 2 | N evals | S | — |  |
| `hyena` | encircling prey + group hunting towards the best cluster of candidate solutions | h ∈ [0.5, 1.5] · N_h | CLAMP | 2 | N evals | S | — |  |
| `elephant` | clans: matriarch update x = x_i + α·(x_best − x_i); separating update for worst males with β | alpha=0.5 · beta=0.1 · nClan=5 | CLAMP | 5 | N evals | S | — |  |
| `penguin` | huddling: penguins move towards the best with an attraction coefficient a(t) and distance-grid adaptation | f, l, grid params | CLAMP | 2 | N evals | M | — |  |
| `aquila` | four hunting strategies selected by iteration half: high soar with Lévy, contour fly with Brownian, low glide, walk and grab | α=0.1 · δ=0.1 | CLAMP | 2 | N evals; O(N·n) | M | levy.ts |  |
| `vultures` | rate of starvation decides exploration (random vulture) vs exploitation (rotating around the first/second best, Lévy) | L1=L2=0.5 · w=2.5 · p=3 | CLAMP | 2 | N evals | M | levy.ts |  |
| `reptile` | interpolation/exploration around the best + 'hunting cooperation' exploitation with Lévy and Lévy flight | α=0.9 · β=0.1 | CLAMP | 2 | N evals | M | levy.ts |  |
| `gorilla` | exploration via troop position changes; exploitation via follow / race / pack strategies | p · β=1 · w | CLAMP | 2 | N evals | M | — |  |
| `porcupine` | four defence mechanisms (sight, sound, odour, physical attack) balancing exploration/exploitation cyclically | N (population) · T2 threshold | CLAMP | 4 | N evals | M | — |  |
| `snowball` | brownian exploration and snow-melt (elite-guided) exploitation with a population-size rule | pop size | CLAMP | 2 | N evals | M | — |  |
| `parrot` | staying, foraging (towards the best with a mean-anchored step) and communicating behaviours | none | CLAMP | 2 | N evals | M | — |  |
| `goshawk` | prey identification then chase: fast attack (towards the best) and quick attack (Lévy-based) | r | CLAMP | 2 | N evals | M | levy.ts |  |
| `social-spider` | female/male spiders on a web; vibration-based attraction to better spiders | PF=0.7 | CLAMP | 4 | N evals | M | — |  |
| `spider` | foraging via vibrations on the web; intensity decays with distance | — | CLAMP | 2 | N evals | M | — |  |
| `clonal` | clone proportionally to affinity; hypermutation inversely proportional to affinity; replace the worst by random | cloneFactor=0.1 · mutation rate | CLAMP | 2 | N evals | M | — |  |
| `cultural` | belief space (situational + normative knowledge) updated by accepted individuals and used to bias variation | acceptance interval | CLAMP | 2 | N evals | L | — | Original paper (Reynolds 1994) has no DOI; reference the 2020 Wiley book if needed |
| `coev` | split n dimensions into K subcomponents, optimise each with a base algorithm (DE) for one generation while the others stay fixed | K (group size) · base algorithm | inherited | 4 | K·N evals | L | — | Large-scale (n = 500+): directly relevant to the 502-dim trajectory tab |
| `acs` | pheromone τ_ij and heuristic η_ij = 1/d_ij; pseudo-random proportional rule (q0); local update τ ← (1−ξ)τ + ξτ0; global update by the best ant | variant=acs|as|mmas · alpha=1 [0–5, .1] · beta=2 [0–6, .1] · evaporationRate=0.5 [.01–.99, .01] · localEvaporation=0.1 [0–1, .01] · q0=0.9 [0–1, .05] | n/a | 2 | m ants × n² candidate evaluations (tour costs cached) | L | permutation.ts, `representation` + `distances` hint | Complements the existing continuous `aco`; pairs with TSP / QAP / flow-shop gold standards |
| `sa` | at each temperature run k Markov moves x' = x + σ(T)·N(0, I); accept with probability min(1, e^{−Δf/T}); T ← α·T; T0 estimated so that ~80% of uphill moves are accepted; `population` = independent chains | coolingRate=0.95 [.8–.999, .001] · stepSize=0.1 (× width) [.001–1, .01] · stepsPerTemperature=10 [1–100, 1] · initialTemperature=0 (auto) · initialAcceptance=0.8 · neighborhood=gaussian|uniform|coordinate | REJECT (out-of-box proposals are not evaluated) | 1 | k evals per iteration per chain | M | — | 54k+ citations; the canonical baseline and a building block for ILS / parallel tempering |
| `sa-categorical` | neighbour = change one random dimension to another category of its set (or swap two positions in permutation problems); Metropolis acceptance; geometric cooling | same as `sa` | n/a | 1 | k evals per iteration | S | — | Works on knapsack / N-Queens / TSP |
| `pta` | R replicas at temperatures T_1 < … < T_R run SA in parallel; swap adjacent replicas with probability min(1, e^{(β_i − β_j)(f_i − f_j)}) | replicas=population · Tmax/Tmin ratio | CLAMP | 2 | R·k evals per iteration | M | — | `population` = replicas; naturally population-based |
| `asa` | Cauchy-like generating function with parameter-dependent temperatures re-annealed from sensitivities | c, T0 | CLAMP | 1 | k evals | L | — |  |
| `ta` | accept any move with Δf ≤ T_h where the threshold decreases with a schedule; deterministic acceptance noise | threshold schedule | CLAMP | 1 | k evals | S | — |  |
| `tabu` | generate k neighbours (coordinate / pattern moves), choose the best non-tabu move (aspiration if it beats the best), record recent moves/regions in a tabu list of tenure L; restarts when stuck | tabuTenure=7 [1–50, 1] · neighbors=10 [2–50, 1] · stepSize=0.05 (× width) · aspiration=true | REJECT | 1 | k evals per iteration | M | — | Use Cvijović & Klinowski (Science 1995) for the continuous adaptation; reactive tabu for self-adjusted tenure |
| `ils` | local search (Hooke–Jeeves or stochastic hill climb) → perturb the local optimum (kick of scale s) → local search → accept if better (or with temperature) | perturbationScale=0.1 (× width) [.001–1, .01] · localSteps=20 [1–200, 1] · acceptanceTemperature=0 (0 = better-only) | CLAMP | 1 | localSteps evals per iteration | S | localSearch.ts | `population` = independent ILS chains |
| `hc` | x' = x + σ·N(0, I) per step, accept improvements; restart from a random point when stuck for `patience` steps; optional 1/5-rule step adaptation | stepSize=0.1 (× width) · patience=20 · adaptive=true | CLAMP | 1 | 1 eval per step (k steps per iteration) | S | — | The simplest local-search baseline |
| `vns` | systematic change of neighbourhood structures N_1 … N_kmax (increasing radius): local search in N_k, on failure k ← k+1, on success k ← 1 | kMax=5 · radii | CLAMP | 1 | local-search evals | M | localSearch.ts |  |
| `grasp` | greedy randomised construction (restricted candidate list with α) + local search; keep the best over iterations | alpha=0.3 | n/a | 1 | construction + local search | M | permutation.ts, localSearch.ts | Needs a problem-specific constructive heuristic (start with TSP) |
| `gls` | local search on an augmented objective f + λ·Σ g_i(feature_i) that penalises frequently visited features | lambda=1 · feature penalty | CLAMP | 1 | local-search evals | M | localSearch.ts |  |
| `nelder-mead` | reflection (α = 1), expansion (γ = 2), contraction (ρ = 0.5), shrink (σ = 0.5) of an n+1 vertex simplex; one iteration = one transformation | alpha=1 · gamma=2 · rho=0.5 · sigma=0.5 · initialStep=0.05 (× width) | CLAMP (penalise out-of-bounds vertices) | n+1 (fixed) | 1–2 evals per iteration | M | — | 35k+ citations; `points` = the simplex vertices (a 3-point triangle in the 2D tab) |
| `hooke-jeeves` | exploratory ± moves per coordinate, pattern move in the successful direction, halve the step when no improvement | stepSize=0.1 (× width) · minStep=1e-6 (× width) | CLAMP | 1 | ≤2n evals per iteration | S | — | Reused by `memetic`, `ils`, `scatter` |
| `pattern-search` | poll a positive spanning set of directions scaled by a mesh size; expand/shrink the mesh | meshInit · meshFactor=2 | PROJECTED onto the box | 1 | ≤2n evals | S | — |  |
| `direct` | recursively trisect the box into hyper-rectangles, evaluate centres, select potentially optimal rectangles | maxRects · epsilon | n/a (deterministic) | — | O(k·n) | L | — | Deterministic global optimiser; good reference for small n |
| `mads` | generalised pattern search with a sophisticated mesh (poll + search steps) | meshInit · meshFactor | PROJECTED | 1 | ≤2n evals | L | — |  |
| `random-search` | N uniform random points per iteration; keep the best | none | n/a | 1 | N evals | S | — | The null model every algorithm must beat |
| `memetic` | each `ga-real` generation, apply a bounded local search to the best or to every child with probability p_ls (Lamarckian: write back the improved point) | lsProbability=0.2 [0–1, .05] · lsMaxEvals=50 [1–1000, 10] | CLAMP | 4 | N + local-search evals | M | ga-real, localSearch.ts | Usually the strongest per-evaluation performer on smooth problems |
| `scatter` | diversified initial reference set (b1 best + b2 diverse), all-pairs subsets, combination by linear/BLX blends, improvement method, reference-set update | refSetSize=10 · b1=5 · b2=5 · combination=linear3|blx | CLAMP | 4 | pairs × local-search evals | L | localSearch.ts, samplers.ts |  |

#### Table C — Tracks that need a core extension (multi-objective, niching)

| Plugin id | Algorithm | Track | Year | Origin (first author, DOI) | ≈ cites | Core change needed |
|---|---|---|---|---|---|---|
| `nsga2` | Non-dominated Sorting Genetic Algorithm II | multi-objective | 2002 | Deb 2002, `10.1109/4235.996017` | 57777 | Requires vector-valued objectiveFunction; fast non-dominated sorting + crowding distance |
| `moead` | MOEA/D | multi-objective | 2007 | Zhang 2007, `10.1109/TEVC.2007.892759` | 11341 | Decomposition into scalar subproblems (Tchebycheff / weighted sum) with neighbourhood mating |
| `mopso` | Multi-objective PSO | multi-objective | 2004 | Coello 2004, `10.1109/TEVC.2004.826067` | 4897 | External Pareto archive + adaptive grid |
| `spea` | SPEA / SPEA2 | multi-objective | 1999 | Zitzler 1999, `10.1109/4235.797969` | 10154 | Strength Pareto with a fitness- and distance-based archive truncation |
| `smsemoa` | SMS-EMOA | multi-objective | 2007 | Beume 2007, `10.1016/j.ejor.2006.08.008` | 2418 | Hypervolume-based selection |
| `nsga3` | NSGA-III | multi-objective (many) | 2014 | Deb 2014, `10.1109/TEVC.2013.2281535` | 8340 | Reference-point based many-objective selection |
| `demo` | DEMO (DE for multi-objective) | multi-objective | 2005 | Robič 2005, `10.1007/978-3-540-31880-4_36` | 653 | DE + non-dominated sorting + crowding |
| `niche-pso` | Niche PSO | niching | 2007 | Brits 2007, `10.1016/j.amc.2006.12.066` | 251 | Multiple subswarms on detected niches (Gaussian topology shrinking) |
| `crowding-de` | Crowding-based DE | niching | 2004 | Thomsen 2004, `10.1109/CEC.2004.1331058` | 526 | Offspring competes with the most similar individual |
| `glowworm` | Glowworm Swarm Optimization | niching | 2009 | Krishnanand 2009, `10.1007/s11721-008-0021-5` | 495 | Luciferin-based attraction; simultaneous capture of multiple optima |
| `ainet` | opt-aiNet | niching | 2002 | de Castro 2002, `10.1109/CEC.2002.1007011` | 636 | Immune network with clone selection and suppression |
## 5. Conventions and shared foundations to create before implementing algorithms

This section is the "contract" for all new plugins. It fixes what the legacy plugins leave arbitrary (frame numbering, parameter passing, boundary handling) and specifies the shared utilities that the cards in Sections 6–7 reference by name.

### 5.1 Canonical frame contract (`runYielded`)

All new plugins follow exactly this sequence. Legacy plugins keep their own conventions (table in Section 1.3); the visualiser is agnostic because it only consumes `history.length`, `iteration`, `bestFitness`, `bestBinPoint`, `points` and `fitnesses`.

```text
runYielded(params):
  1. resolve options, create rng = new SeededRandom(seed), initialise the population
  2. best = best individual of the initial population
  3. yield { iteration: 0, bestFitness: best.fitness, bestBinPoint: preprocess(best.point),
             points: copy of current points, fitnesses: copy of current fitnesses }
  4. for t = 1 .. iterations:
       run ONE complete iteration of the algorithm (updates, evaluations, selection)
       best = better of (best, best of the population)            // elitist archive
       yield { iteration: t, bestFitness: best.fitness, bestBinPoint: preprocess(best.point),
               points: copy, fitnesses: copy }
  5. (no extra final yield)
run(params): consume all frames, return { fitness: lastFrame.bestFitness, point: lastFrame.bestBinPoint }
```

Rules: (a) exactly `iterations + 1` frames; (b) `bestFitness` never gets worse between frames; (c) `points[i]` and `fitnesses[i]` describe the **current** population (what the 2D tab draws), `bestBinPoint` the historical best after `preprocessFunction`; (d) yield copies, never references to mutable arrays; (e) `population` may be lowered by the algorithm (L-SHADE) but `points.length` must stay constant within a frame.

### 5.2 Parameter conventions

- **Options object, no positional arguments.** `run(params)` calls `instance.run(params)`, and the class reads `opts.strategy ?? "rand/1/bin"`. Coerce once at the top: `const iterations = Number(opts.iterations ?? 100)`.
- **Common block.** Every metaheuristic declares these four parameters (copy verbatim; change only the `population` default/minimum when the card says so):

```json
[
{ "name": "iterations", "type": "integer", "default": 100, "min": 1, "step": 1, "group": "common",
  "label": { "en": "Iterations", "es": "Iteraciones" },
  "description": { "en": "Maximum number of iterations to execute.", "es": "Número máximo de iteraciones a ejecutar." } },
{ "name": "population", "type": "integer", "default": 30, "min": 2, "step": 1, "group": "common",
  "label": { "en": "Population", "es": "Población" },
  "description": { "en": "Number of candidate solutions in the population.", "es": "Número de soluciones candidatas en la población." } },
{ "name": "seed", "type": "integer", "default": 42, "step": 1, "group": "common",
  "label": { "en": "Seed", "es": "Semilla" },
  "description": { "en": "Pseudo-random number generator seed for reproducible runs.", "es": "Semilla del generador de números pseudoaleatorios para ejecuciones reproducibles." } },
{ "name": "verbose", "type": "boolean", "default": false, "group": "common",
  "label": { "en": "Verbose", "es": "Detallado" },
  "description": { "en": "Log progress of every iteration to the console when enabled.", "es": "Registra el progreso de cada iteración en la consola cuando está habilitado." } }
]
```

- **Enumeration-like options** are declared as `"type": "string"` today (the schema has no enum type); the description lists the allowed values, e.g. `strategy=rand/1/bin|best/1/bin|current-to-best/1/bin|rand/2/bin|best/2/bin`, and the implementation throws on unknown values. If Section 8.3's `select` parameter type is adopted first, switch these to `select`.
- **Scales relative to the domain.** Any step size, standard deviation or neighbourhood radius is a fraction of `width = maxValue − minValue` (written "× width" in the tables). This keeps one default valid for `[-100, 100]^n` and `[0, 1]^n`.
- **Minimum population** in the `population` parameter equals the algorithmic minimum (4 for DE, 3 for GWO, 5 for L-SHADE, 2 for most swarms).
- **Name style:** lowerCamelCase, symbols spelled the way the paper writes them (`etaC`, `etaM`, `phiP`, `G0` → `g0`, `q0`), no units in names.
- **Description style:** one sentence saying *what it controls*, second sentence (optional) giving the literature range.

### 5.3 Boundary handling catalogue

| Key | Rule | Use it for | Cost |
|---|---|---|---|
| `WRAP` | `IMetaheuristic.cutModPoint` (existing): out-of-range coordinate is folded back from the opposite bound | momentum-based moves (PSO family, DE), keeps energy | O(n) |
| `CLAMP` | coordinate set to the violated bound | position-based updates towards other individuals (GWO, WOA, TLBO, EDA sampling) | O(n) |
| `REFLECT` | mirrored back into the box: `x < lo → 2lo − x` (repeat while out of range) | Gaussian/Cauchy mutations (ES, SA, ILS) — unbiased for symmetric distributions | O(n) |
| `MIDPOINT` | `x_j < lo → (lo + parent_j)/2`, `x_j > hi → (hi + parent_j)/2` | DE trial vectors (L-SHADE, JADE convention) | O(n) |
| `RESAMPLE` | out-of-range coordinate redrawn uniformly in `[lo, hi]` | reinitialisation, ABC scouts | O(n) |
| `REJECT` | proposal outside the box counts as a rejected move (SA/HC) | trajectory methods | 0 evals |
| `PENALTY` | evaluate `f(clamp(x)) + α·Σ_j (x_j − clamp(x_j))²` and discard the repaired point afterwards | CMA-ES, xNES (Hansen's tutorial, App. B.5) | O(n) |
| `REPAIR` | problem `repairFunction` decides (permutation repair, knapsack drop) | categorical problems | problem-defined |

Signatures to add to `src/utils/bounds.ts`:

```ts
export function clampPoint(x: number[], lo: number, hi: number): number[];
export function reflectPoint(x: number[], lo: number, hi: number): number[];
export function midpointRepair(x: number[], parent: number[], lo: number, hi: number): number[];
export function resampleOutOfBounds(rng: SeededRandom, x: number[], lo: number, hi: number): number[];
export function penalizedFitness(f: (p: number[]) => number | false, x: number[], lo: number, hi: number, alpha = 1e3): number;
```

### 5.4 The "leap" mechanism (library-specific) as a reusable helper

ANMetaL's leap is a stagnation detector: every `itsStagnation` iterations, if the relative change of the best fitness is below `stagnationVariation`, a random `leapPercentage` of the population is re-initialised. Today it is implemented twice by copy-paste (`pso-with-leap/index.ts`, `genetic-with-leap/index.ts`). For new algorithms:

```ts
// src/core/leap.ts
export interface LeapOptions { stagnationVariation: number; itsStagnation: number | null; leapPercentage: number; }

export class StagnationDetector {
  private tau = 1;
  private previous: number | null = null;
  constructor(private readonly opts: LeapOptions) {}
  /** Call once per iteration after the algorithm's own update. Returns true when a leap must be performed. */
  check(iteration: number, bestFitness: number): boolean {
    if (this.opts.itsStagnation === null || iteration !== this.tau * this.opts.itsStagnation) return false;
    const variation = this.previous === null || this.previous === 0 ? 0 : Math.abs(this.previous - bestFitness) / this.previous;
    this.previous = bestFitness;
    this.tau += 1;
    return variation < this.opts.stagnationVariation;
  }
}

export const LEAP_PARAMETERS = [ /* stagnationVariation (0.2, [0–1, 0.01]), itsStagnation (5, [1–, 1], nullable),
                                   leapPercentage (0.5, [0–1, 0.01]) — group "algorithm", EN + ES texts copied from pso-with-leap */ ];
export const LEAP_TAGS = ["leap"];
```

New plugin classes expose one protected hook so that a `-with-leap` subclass is ~25 lines:

```ts
protected afterIteration(iteration: number): void {}   // no-op in the base plugin
// in the leap variant:
protected afterIteration(iteration: number): void {
  if (this.detector.check(iteration, this.best!.fitness)) this.reinitializeRandom(this.leapPercentage);
}
```

`meta.json` of a leap variant: `id: "<base>-with-leap"`, `"hasLeap": true`, tag `leap`, same base parameters + the three leap parameters, `references` of the base plugin with role `source`.

### 5.5 Problem hints (small, backwards-compatible core change)

Permutation problems (TSP, QAP, flow-shop) need to tell permutation-aware plugins two things: *this is a permutation* and *here are the distances/flows*. Add optional fields and pass them through:

```ts
// src/core/types.ts
export type SolutionRepresentation = "real" | "binary" | "permutation" | "categorical";
export interface NormalizedMetaheuristicProblem {
  /* …existing fields… */
  representation?: SolutionRepresentation;   // hint; undefined = infer
  distances?: number[][];                    // e.g. TSP: n×n symmetric matrix
  weights?: number[][];                      // e.g. QAP flows; graph adjacency weights
  [key: string]: unknown;                    // pass-through of problem-specific extras
}
// src/core/validation.ts → normalizeProblemConfig(): return { ...problem, minValue, maxValue, … }  (spread keeps extras)
// src/utils/permutation.ts
export function isPermutationProblem(problem: NormalizedMetaheuristicProblem): boolean {
  if (problem.representation !== undefined) return problem.representation === "permutation";
  const c = problem.categorics;
  if (!c || c.length === 0 || c.length !== problem.ndims) return false;
  const first = c[0];
  return c.every(set => set.length === first.length && [...set].sort().join() === [...first].sort().join());
}
```

A categorical gold standard for TSP then declares `categorics = Array(n).fill([0 … n−1])`, `representation: "permutation"`, `distances`, and a `repairFunction` that turns any vector into a valid permutation (the algorithm already exists in `src/core/PartitionSubsetBase.ts`).

### 5.6 Controlled vocabularies

**Tags** (lower-case, kebab-case; existing ones first): `population`, `real`, `categorical`, `continuous`, `discrete`, `swarm`, `nature-inspired`, `physics-inspired`, `music-inspired`, `greedy`, `evolutionary`, `levy-flight`, `leap` · new: `binary`, `permutation`, `differential-evolution`, `evolution-strategy`, `genetic-algorithm`, `estimation-of-distribution`, `model-based`, `human-based`, `immune-inspired`, `math-based`, `trajectory`, `single-solution`, `local-search`, `memetic`, `adaptive`, `recombination`, `large-scale`, `baseline`, `classic` (published before 2000).

**`shortName`:** ≤ 10 ASCII characters, no spaces, not translated (`DE`, `LSHADE`, `CMAES`, `ES`, `RCGA`, `PermGA`, `UMDA`, `LbestPSO`, `BPSO`, `GWO`, `WOA`, `SA`, `ACS`, `RandSearch`, `NM`, `HJ`).

**Reference roles** (`PluginReference.role`): `original` = the paper that introduced the method (earliest when several exist); `source` = the publication whose equations and parameters the implementation follows (if it is the same DOI as the original, keep only `original`); `alternative` = a different formulation or the main competing variant; `related` = survey, parameter study, convergence analysis. A DOI may appear once per plugin.

### 5.7 Shared utilities to create (Phase 0)

| File | Exports | Used by |
|---|---|---|
| `src/utils/rngExtras.ts` (or extend `SeededRandom`) | `nextCauchy(x0 = 0, gamma = 1)`, `nextExponential(lambda = 1)`, `nextIntInclusive(min, max)`, `pickDistinct(rng, count, exclude, poolSize)` | L-SHADE, FEP, ES, DE |
| `src/utils/levy.ts` | `gammaLn(z)` (moved from `cuckoo`), `levyStep(rng, beta = 1.5)` (Mantegna 1994 `10.1103/PhysRevE.49.4677`), `levyFlightArray(rng, n, beta, scale)` | `fpa`, `hho`, `mpa`, `dragonfly`, Aquila-like plugins; `cuckoo` refactored to use it |
| `src/utils/bounds.ts` | Section 5.3 | all |
| `src/utils/selection.ts` | `tournamentSelect(rng, pop, size, toMax)`, `rankSelect`, `susSelect(rng, fitnesses, toMax)`, `truncate(solutions, count, toMax)`, `bestIndex`, `worstIndex` | GA family, ES, memetic, scatter |
| `src/utils/crossover.ts` | `sbx(rng, p1, p2, lo, hi, etaC, swapProb = 0.5)`, `blxAlpha(rng, p1, p2, lo, hi, alpha = 0.5)`, `uniformCrossover`, `arithmeticCrossover` | `ga-real`, `memetic`, `chc` |
| `src/utils/mutation.ts` | `polynomialMutation(rng, x, lo, hi, etaM, pm)`, `gaussianMutation(rng, x, sigma)`, `cauchyMutation(rng, x, scale)`, `nonUniformMutation(rng, x, lo, hi, pm, t, T, b = 5)` | `ga-real`, `fep`, `chc` |
| `src/utils/permutation.ts` | `isPermutationProblem`, `repairPermutation(x)`, `oxCrossover`, `pmxCrossover`, `cxCrossover`, `swapMutation`, `insertMutation`, `inversionMutation`, `scrambleMutation`, `argsortPermutation(x)` (random keys, Bean 1994 `10.1287/ijoc.6.2.154`), `twoOptPass(order, distances)` | `ga-permutation`, `acs`, TSP/QAP/flow-shop gold standards |
| `src/utils/localSearch.ts` | `hookeJeeves(f, x0, step, minStep, lo, hi, maxEvals)`, `stochasticHillClimb(f, x0, sigma, maxEvals)`, `solisWets(f, x0, rho, maxEvals)` (1981 `10.1287/moor.6.1.19`), `nelderMeadRun(f, x0, opts, maxEvals)` | `ils`, `memetic`, `scatter`, `vns`, `grasp`, `hooke-jeeves`, `nelder-mead` |
| `src/utils/linalg.ts` | `symmetricEigenDecomposition(A)` (cyclic Jacobi), `cholesky(A)`, `matVec`, `sampleMultivariateNormal(rng, mean, chol)`, `outer(a, b)`, `addScaled(A, B, s)` | `cmaes`, `emna`, `spiral`, `nes-xnes` |
| `src/utils/samplers.ts` | `latinHypercube(rng, n, lo, hi, dim)` (McKay et al. 1979 `10.1080/00401706.1979.10489755`), `halton(index, base)` | optional `initSampling` parameter of DE/CMA-ES |
| `src/utils/neighbourhoods.ts` | `ringNeighbours(i, N, l)`, `randomNeighbours(rng, i, N, k)`, `gridNeighbours(i, N, k)` | `pso-lbest`, `fips`, `cellular-ga` |
| `src/core/leap.ts` | Section 5.4 | leap variants |
| `src/core/IMetaheuristic.ts` (extend) | `protected evaluate(point): number` (repair → preprocess → objective; throws on `false`), `protected isBetter(a, b): boolean`, `protected randomPoint(): number[]`, `protected evals: number` counter, `protected afterIteration(t)` hook | all |

Complexity notes for `symmetricEigenDecomposition`: cyclic Jacobi is O(n³) per sweep, 6–10 sweeps; for n = 502 (trajectory tab) one call costs ~0.3–1 s in V8, hence the "diagonal covariance" option of CMA-ES and the lazy-update schedule in its card.

### 5.8 Canonical plugin skeleton (`index.ts`)

```ts
import { IMetaheuristic, YieldResult, RunResult } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl, NormalizedMetaheuristicProblem } from "../../../core/types";
import { SeededRandom } from "../../../utils/random";

export interface ExampleOptions {
  iterations?: number; population?: number; seed?: number; verbose?: boolean;
  /* algorithm parameters */
}

export class ExampleMH extends IMetaheuristic {
  protected _rng!: SeededRandom;
  protected _min!: number; protected _max!: number; protected _ndims!: number; protected _width!: number;
  protected _group: SolutionBasic[] = [];
  protected _best: SolutionBasic | null = null;
  protected evals = 0;

  constructor(problem: NormalizedMetaheuristicProblem) {
    super(problem.toMax);
    this._min = problem.minValue; this._max = problem.maxValue;
    this._ndims = problem.ndims; this._width = this._max - this._min;
    this.objectiveFunction = problem.objectiveFunction;
    this.repairFunction = problem.repairFunction;
    this.preprocessFunction = problem.preprocessFunction;
  }

  /** repair → preprocess → objective; the ONLY place that evaluates. `false` means invalid → +∞ / −∞. */
  protected evaluate(point: number[]): number {
    this.evals++;
    const repaired = this.repairFunction(point);
    const value = this.objectiveFunction(this.preprocessFunction(repaired));
    if (value === false) return this._toMax ? -Infinity : Infinity;
    return value;
  }

  protected isBetter(a: number, b: number): boolean { return this._toMax ? a > b : a < b; }

  protected initializePopulation(size: number): void {
    this._group = [];
    for (let i = 0; i < size; i++) {
      const point = this._rng.randomArray(this._ndims, this._min, this._max);
      this._group.push(new SolutionBasic(point, this.evaluate(point)));
    }
    this._best = this.findBestSolution(this._group);
  }

  protected afterIteration(_iteration: number): void {}   // hook used by `-with-leap` variants

  *runYielded(opts: ExampleOptions = {}): Generator<YieldResult> {
    const iterations = Number(opts.iterations ?? 100);
    const population = Number(opts.population ?? 30);
    this._iterations = iterations; this._population = population;
    this._rng = new SeededRandom(Number(opts.seed ?? 42));
    this.initializePopulation(population);
    yield this.frame(0);
    for (let t = 1; t <= iterations; t++) {
      this.iterate(opts);                                   // ← the algorithm
      const current = this.findBestSolution(this._group);
      if (this.isBetter(current.fitness, this._best!.fitness)) this._best = new SolutionBasic([...current.point], current.fitness);
      if (opts.verbose) console.log(`it ${t} best ${this._best!.fitness}`);
      this.afterIteration(t);
      yield this.frame(t);
    }
  }

  protected frame(iteration: number): YieldResult {
    return {
      iteration,
      bestFitness: this._best!.fitness,
      bestBinPoint: this.preprocessFunction([...this._best!.point]),
      points: this._group.map((s) => [...s.point]),
      fitnesses: this._group.map((s) => s.fitness),
    };
  }

  run(opts: ExampleOptions = {}): RunResult {
    let result!: YieldResult;
    for (result of this.runYielded(opts)) { /* consume */ }
    return { fitness: result.bestFitness, point: result.bestBinPoint };
  }

  protected iterate(_opts: ExampleOptions): void { throw new Error("not implemented"); }
}

const examplePlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new ExampleMH(problem);
    return { run: (params = {}) => instance.run(params as ExampleOptions),
             runYielded: (params = {}) => instance.runYielded(params as ExampleOptions) };
  },
};
export default examplePlugin;
```

The cards in Section 6 only specify what goes into `iterate()` and the algorithm-specific state.

---

## 6. Tier 1 implementation cards

Each card is self-contained: what the plugin is, the `references` array for `meta.json` (DOIs verified in Section 11), the algorithm as structured pseudocode, the algorithm-specific parameters as JSON objects to append after the common block of Section 5.2 (they double as the parameter table: name, type, default, range, step), implementation notes that complete the skeleton of Section 5.8, and acceptance tests. Every plugin follows the frame contract (5.1), the options-object style (5.2) and the validation rule `fitness === false` (1.4).

Tier 1 at a glance (order of implementation):

| # | id | Algorithm | Family | Why it is Tier 1 | Effort | Needs |
|---|---|---|---|---|---|---|
| 6.1 | `de` | Differential Evolution | evolutionary | 33.6k cites, missing family, reference for all adaptive variants | M | — |
| 6.2 | `lshade` | L-SHADE | evolutionary | current benchmark-winning lineage | L | — |
| 6.3 | `cmaes` | CMA-ES | evolutionary | strongest principled method for non-separable problems | L | `linalg.ts` |
| 6.4 | `es` | (μ/μ_W, λ)-ES | evolutionary | classic self-adaptation, missing family | M | — |
| 6.5 | `ga-real` | Real-coded GA | evolutionary | only a categorical GA exists today | M | `selection.ts`, `crossover.ts`, `mutation.ts` |
| 6.6 | `ga-permutation` | Permutation GA | evolutionary | unlocks TSP/QAP/flow-shop problems | M | `permutation.ts`, representation hint |
| 6.7 | `umda` | Gaussian UMDA | estimation-of-distribution | simplest model-based method, missing family | S | — |
| 6.8 | `pso-lbest` | lbest PSO | swarm | fixes premature convergence of the existing `pso`, needs 40 lines | S | `neighbourhoods.ts` |
| 6.9 | `bpso` | Binary PSO | swarm / binary | reuses the binarization utilities already in the repo | S | — |
| 6.10 | `gwo` | Grey Wolf Optimizer | swarm | 23k cites, parameter-light, very visual | S | — |
| 6.11 | `woa` | Whale Optimization Algorithm | swarm | 16.5k cites, very visual spiral motion | S | — |
| 6.12 | `sa` | Simulated Annealing | trajectory | 54.6k cites, the baseline every comparison needs | M | — |
| 6.13 | `acs` | Ant Colony System | swarm / permutation | canonical combinatorial metaheuristic; the existing `aco` is continuous | L | `permutation.ts`, distances hint |
| 6.14 | `random-search` | Random search | baseline | the null model every plugin must beat | S | — |

---

### 6.1 `de` — Differential Evolution

**Path:** `src/plugins/metaheuristics/de/` · **Tier 1** · **Effort M** · **Class** `DifferentialEvolution extends IMetaheuristic`

**What it is.** Storn & Price's differential evolution: each vector is perturbed with the weighted difference of two other population vectors, recombined binomially with the parent, and replaces it only if better. NP is typically 5–10·n; the mutation strategy and CR decide whether it excels on separable (CR 0.1–0.3) or rotated/multimodal (CR 0.9) landscapes. This plugin implements the four classical strategies behind a `strategy` parameter so that one plugin anchors the whole family (jDE, JADE, SHADE, L-SHADE in Table A rows 2–9).

**References** (`meta.json → references`):

```json
[
  { "doi": "10.1023/A:1008202821328", "role": "original",
    "title": "Differential Evolution – A Simple and Efficient Heuristic for global Optimization over Continuous Spaces",
    "authors": ["Rainer Storn", "Kenneth Price"], "year": 1997,
    "venue": "Journal of Global Optimization 11(4), 341-359" },
  { "doi": "10.1109/TEVC.2010.2059031", "role": "related",
    "title": "Differential Evolution: A Survey of the State-of-the-Art",
    "authors": ["Swagatam Das", "Ponnuthurai Nagaratnam Suganthan"], "year": 2011,
    "venue": "IEEE Transactions on Evolutionary Computation 15(1), 4-31" },
  { "doi": "10.1109/CEC.2005.1554725", "role": "related",
    "title": "Real-Parameter Optimization with Differential Evolution",
    "authors": ["J. Ronkkonen", "S. Kukkonen", "K. V. Price"], "year": 2005,
    "venue": "Proceedings of the 2005 IEEE Congress on Evolutionary Computation (CEC 2005), vol. 1, 506-513" },
  { "doi": "10.1145/1143997.1144086", "role": "alternative",
    "title": "A comparative study of differential evolution variants for global optimization",
    "authors": ["Efrén Mezura-Montes", "Jesús Velázquez-Reyes", "Carlos A. Coello Coello"], "year": 2006,
    "venue": "Proceedings of the 8th annual conference on Genetic and evolutionary computation (GECCO '06), 485-492" }
]
```

**Algorithm** (one iteration = `iterate()`; `lo`/`hi` = `_min`/`_max`, `n` = `_ndims`, `N` = population):

```text
state: P = { x_i }, i = 1..N (initialised uniformly) · x_best = best of P
options: strategy ∈ {rand/1/bin, best/1/bin, current-to-best/1/bin, rand/2/bin, best/2/bin}, F, CR, dither
for t = 1..iterations:
  F_g = dither ? U(0.5, 1) : F                                  // re-drawn per generation when dithering
  for i = 1..N:                                                 // sequential update (uses already-updated vectors)
    r1, r2, r3, r4, r5 = distinct indices, none equal to i
    switch strategy
      "rand/1/bin":            v = x_r1 + F_g·(x_r2 − x_r3)
      "best/1/bin":            v = x_best + F_g·(x_r1 − x_r2)
      "current-to-best/1/bin": v = x_i + F_g·(x_best − x_i) + F_g·(x_r1 − x_r2)
      "rand/2/bin":            v = x_r1 + F_g·(x_r2 − x_r3) + F_g·(x_r4 − x_r5)
      "best/2/bin":            v = x_best + F_g·(x_r1 − x_r2) + F_g·(x_r3 − x_r4)
    v = MIDPOINT repair of v with parent x_i                     // v_j < lo → (lo + x_ij)/2, v_j > hi → (hi + x_ij)/2
    j_rand = rng.nextIntInclusive(0, n − 1)
    u_j = v_j  if (rand_j ≤ CR or j = j_rand)  else x_ij
    f_u = evaluate(u)
    if isBetter(f_u, f(x_i)) or (f_u === f(x_i) and rand < 0.5): x_i ← u
  x_best = best of P
```

**Parameters** (`group: "algorithm"`, append after the common block; `population` default 50, min 4):

```json
[
  { "name": "strategy", "type": "string", "default": "rand/1/bin", "group": "algorithm",
    "label": { "en": "Mutation strategy", "es": "Estrategia de mutación" },
    "description": { "en": "Trial-vector generation rule: rand/1/bin, best/1/bin, current-to-best/1/bin, rand/2/bin or best/2/bin.",
                     "es": "Regla de generación del vector de prueba: rand/1/bin, best/1/bin, current-to-best/1/bin, rand/2/bin o best/2/bin." } },
  { "name": "F", "type": "float", "default": 0.5, "min": 0, "max": 2, "step": 0.01, "group": "algorithm",
    "label": { "en": "Scale factor (F)", "es": "Factor de escala (F)" },
    "description": { "en": "Weight of the difference vector in the mutation. Typical range 0.4–1.0.",
                     "es": "Peso del vector diferencia en la mutación. Rango típico 0.4–1.0." } },
  { "name": "CR", "type": "float", "default": 0.9, "min": 0, "max": 1, "step": 0.01, "group": "algorithm",
    "label": { "en": "Crossover rate (CR)", "es": "Tasa de cruce (CR)" },
    "description": { "en": "Probability that a coordinate is inherited from the trial vector. Use 0.1–0.3 for separable functions and 0.9 for rotated or multimodal ones.",
                     "es": "Probabilidad de que una coordenada se herede del vector de prueba. Use 0.1–0.3 para funciones separables y 0.9 para funciones rotadas o multimodales." } },
  { "name": "dither", "type": "boolean", "default": false, "group": "algorithm",
    "label": { "en": "Dither F", "es": "Variar F (dither)" },
    "description": { "en": "When enabled, F is re-drawn uniformly from [0.5, 1] at every generation.",
                     "es": "Cuando está habilitado, F se redibuja uniformemente de [0.5, 1] en cada generación." } }
]
```

**`meta.json`:**

```json
{
  "id": "de",
  "version": "1.0.0",
  "category": "metaheuristic",
  "subcategory": "evolutionary",
  "domain": "real",
  "shortName": "DE",
  "name": { "en": "Differential Evolution (DE)", "es": "Evolución Diferencial (DE)" },
  "description": {
    "en": "Population-based evolutionary metaheuristic that creates trial vectors by adding weighted differences of population members to a base vector, recombining them with the parent and keeping them only when they are better.",
    "es": "Metaheurística evolutiva poblacional que crea vectores de prueba sumando diferencias ponderadas de individuos de la población a un vector base, recombinándolos con el padre y conservándolos solo cuando son mejores."
  },
  "author": "Erick Merino",
  "tags": ["population", "real", "continuous", "evolutionary", "differential-evolution", "classic"],
  "supportsYielded": true,
  "hasLeap": false
}
```

**Implementation notes.**
- `pickDistinct()` must return indices different from `i` (and from each other); for `rand/2` and `best/2` five indices are needed → population ≥ 6 for those strategies (throw a clear error otherwise; `min: 4` covers `*/1`).
- Evaluate exactly `N` points per iteration; the best is updated after the loop; the frame shows the current population.
- Use `midpointRepair` (Section 5.3). Legacy plugins wrap; L-SHADE and JADE use the midpoint rule, and it is the convention in the DE literature.

**Acceptance tests.** `plugins.getMetaheuristic("de")` exists and passes metadata validation · same seed ⇒ identical result (run twice) · `iterations = 50` ⇒ 51 frames · all `points` inside `[lo, hi]` on `sphere` (10-D) · with `sphere`, 10 dimensions, population 30, iterations 200, seed 42: best fitness ≤ 1e-6 with `rand/1/bin` (pin the exact value after measuring) · `strategy: "typo"` throws · `rastrigrin` 10-D: `best/1/bin` converges faster than `rand/1/bin` in the first 50 iterations (exploration check, non-blocking).

---

### 6.2 `lshade` — L-SHADE

**Path:** `src/plugins/metaheuristics/lshade/` · **Tier 1** · **Effort L** · **Class** `Lshade extends IMetaheuristic`

**What it is.** SHADE with linear population size reduction (Tanabe & Fukunaga 2014). Two ideas make it the reference of the "modern DE" lineage: (1) each individual samples its own `F` from a Cauchy distribution and `CR` from a normal distribution centred on *memories* that are updated with the parameters of successful trials; (2) the population shrinks linearly from NP_init to N_min, which converts the extra evaluations of a large initial population into exploitation. Recommended after `de` is working: it reuses the same trial-vector machinery with `current-to-pbest/1`.

**References:**

```json
[
  { "doi": "10.1109/CEC.2014.6900380", "role": "original",
    "title": "Improving the search performance of SHADE using linear population size reduction",
    "authors": ["Ryoji Tanabe", "Alex S. Fukunaga"], "year": 2014,
    "venue": "Proceedings of the 2014 IEEE Congress on Evolutionary Computation (CEC), 1658-1665" },
  { "doi": "10.1109/CEC.2013.6557555", "role": "alternative",
    "title": "Success-history based parameter adaptation for Differential Evolution",
    "authors": ["Ryoji Tanabe", "Alex Fukunaga"], "year": 2013,
    "venue": "Proceedings of the 2013 IEEE Congress on Evolutionary Computation (CEC), 71-78" },
  { "doi": "10.1109/TEVC.2009.2014613", "role": "alternative",
    "title": "JADE: Adaptive Differential Evolution With Optional External Archive",
    "authors": ["Jingqiao Zhang", "Arthur C. Sanderson"], "year": 2009,
    "venue": "IEEE Transactions on Evolutionary Computation 13(5), 945-958" },
  { "doi": "10.1016/j.swevo.2016.01.004", "role": "related",
    "title": "Recent advances in differential evolution – An updated survey",
    "authors": ["Swagatam Das", "Sankha Subhra Mullick", "Ponnuthurai Nagaratnam Suganthan"], "year": 2016,
    "venue": "Swarm and Evolutionary Computation 27, 1-30" }
]
```

**Algorithm:**

```text
state: P (size NP = population at t = 0) · archive A = [] · memories M_F[1..H] = 0.5, M_CR[1..H] = 0.5 · k = 1 (memory index)
for t = 1..iterations:
  S_F = [], S_CR = [], replaced = []            // successful parameters and the parents they replaced
  for i = 1..NP (in order):
    r   = randint(H)                            // memory row
    CR_i = clip( N(M_CR[r], 0.1), 0, 1 )
    F_i  = min(1, Cauchy(M_F[r], 0.1))           // re-draw while F_i ≤ 0
    p    = max(2, round(pBestRate·NP)); x_pbest = random member of the p best of P
    r1   = random index ≠ i;  x_r2 = random member of P ∪ A, ≠ i and ≠ x_pbest
    v    = x_i + F_i·(x_pbest − x_i) + F_i·(x_r1 − x_r2);  v = MIDPOINT repair with parent x_i
    u    = binomial crossover(v, x_i, CR_i)     // always with j_rand
    f_u  = evaluate(u)
    if isBetter(f_u, f(x_i)) or f_u === f(x_i):
         replaced.push(x_i); x_i ← u; S_F.push(F_i); S_CR.push(CR_i)       // strict improvement only for S_*
  A = A ∪ replaced; while |A| > round(archiveRate·NP): remove one random element of A
  if S_F not empty:
       M_F[k]  = (Σ F²)/(Σ F) for F in S_F      // Lehmer mean
       M_CR[k] = mean(S_CR)                     // arithmetic mean
       k = k mod H + 1
  NP_new = round(NP_init + (t/iterations)·(nMin − NP_init))
  if NP_new < NP: remove the (NP − NP_new) worst individuals; NP = NP_new
```

**Parameters** (`group: "algorithm"`; `population` default 100, min 5, description "Initial population size NP_init (≈ 18·n in the authors' code)"):

```json
[
  { "name": "H", "type": "integer", "default": 6, "min": 2, "max": 20, "step": 1, "group": "algorithm",
    "label": { "en": "History size (H)", "es": "Tamaño del historial (H)" },
    "description": { "en": "Number of (F, CR) memory cells used to generate the parameters of each individual.",
                     "es": "Número de celdas de memoria (F, CR) usadas para generar los parámetros de cada individuo." } },
  { "name": "pBestRate", "type": "float", "default": 0.11, "min": 0.05, "max": 0.5, "step": 0.01, "group": "algorithm",
    "label": { "en": "p-best rate", "es": "Tasa de p-best" },
    "description": { "en": "Fraction of the best individuals from which the pbest guide of the mutation is chosen.",
                     "es": "Fracción de los mejores individuos de la que se elige la guía pbest de la mutación." } },
  { "name": "archiveRate", "type": "float", "default": 1.4, "min": 0, "max": 3, "step": 0.1, "group": "algorithm",
    "label": { "en": "Archive rate", "es": "Tasa de archivo" },
    "description": { "en": "Maximum size of the external archive of replaced parents, as a multiple of the current population size.",
                     "es": "Tamaño máximo del archivo externo de padres reemplazados, como múltiplo del tamaño actual de la población." } },
  { "name": "nMin", "type": "integer", "default": 4, "min": 2, "max": 10, "step": 1, "group": "algorithm",
    "label": { "en": "Final population (N_min)", "es": "Población final (N_min)" },
    "description": { "en": "Population size reached at the last iteration by the linear reduction.",
                     "es": "Tamaño de población alcanzado en la última iteración mediante la reducción lineal." } }
]
```

**`meta.json`:**

```json
{
  "id": "lshade",
  "version": "1.0.0",
  "category": "metaheuristic",
  "subcategory": "evolutionary",
  "domain": "real",
  "shortName": "LSHADE",
  "name": { "en": "L-SHADE (Success-History Adaptive DE with Linear Population Size Reduction)", "es": "L-SHADE (DE adaptativo por historial de éxito con reducción lineal de población)" },
  "description": {
    "en": "Self-adaptive differential evolution: F and CR are sampled per individual from Cauchy and normal distributions centred on successful past values, a current-to-pbest mutation uses an archive of replaced parents, and the population shrinks linearly over the run.",
    "es": "Evolución diferencial autoadaptativa: F y CR se muestrean por individuo de distribuciones de Cauchy y normal centradas en valores exitosos previos, una mutación current-to-pbest usa un archivo de padres reemplazados y la población se reduce linealmente durante la ejecución."
  },
  "author": "Erick Merino",
  "tags": ["population", "real", "continuous", "evolutionary", "differential-evolution", "adaptive"],
  "supportsYielded": true,
  "hasLeap": false
}
```

**Implementation notes.**
- `Cauchy(loc, scale)` = `loc + scale·tan(π·(U − 0.5))` (`rng.nextCauchy`).
- The population can only shrink, so `points.length` decreases between frames. Check in the visualiser that frames with fewer points than the initial population render correctly (`gColors` is seeded with the initial population).
- With `population ≤ nMin` the reduction is a no-op (degenerates to SHADE).

**Acceptance tests.** determinism · 51 frames for 50 iterations · last frame has `nMin` points when `population = 100`, `nMin = 4` · sphere 10-D, population 60, 300 iterations, seed 42: best ≤ 1e-10 (pin value) · Griewank 10-D is solved more reliably than by `de` (non-blocking comparison).

---

### 6.3 `cmaes` — Covariance Matrix Adaptation Evolution Strategy

**Path:** `src/plugins/metaheuristics/cmaes/` · **Tier 1** · **Effort L** · **Class** `CMAES extends IMetaheuristic`

**What it is.** A (μ/μ_W, λ)-ES that learns the covariance matrix of the mutation distribution from the successful steps (rank-one update from an evolution path + rank-μ update from the selected population) and the global step size from a second evolution path. It is invariant to rotations of the search space and is the method of choice for non-separable, ill-conditioned and badly scaled functions. Equations and default coefficients below follow Hansen's tutorial (arXiv:1604.00772), whose reference implementation is the basis of the card.

**References:**

```json
[
  { "doi": "10.1162/106365601750190398", "role": "original",
    "title": "Completely Derandomized Self-Adaptation in Evolution Strategies",
    "authors": ["Nikolaus Hansen", "Andreas Ostermeier"], "year": 2001,
    "venue": "Evolutionary Computation 9(2), 159-195" },
  { "doi": "10.1162/106365603321828970", "role": "source",
    "title": "Reducing the Time Complexity of the Derandomized Evolution Strategy with Covariance Matrix Adaptation (CMA-ES)",
    "authors": ["Nikolaus Hansen", "Sibylle D. Müller", "Petros Koumoutsakos"], "year": 2003,
    "venue": "Evolutionary Computation 11(1), 1-18" },
  { "doi": "10.1109/CEC.2005.1554902", "role": "related",
    "title": "A Restart CMA Evolution Strategy With Increasing Population Size",
    "authors": ["Anne Auger", "Nikolaus Hansen"], "year": 2005,
    "venue": "Proceedings of the 2005 IEEE Congress on Evolutionary Computation, 1769-1776" },
  { "doi": "10.1007/978-3-540-87700-4_30", "role": "alternative",
    "title": "A Simple Modification in CMA-ES Achieving Linear Time and Space Complexity",
    "authors": ["Raymond Ros", "Nikolaus Hansen"], "year": 2008,
    "venue": "Parallel Problem Solving from Nature – PPSN X, Lecture Notes in Computer Science 5199, 296-305" }
]
```

**Algorithm** (minimisation assumed; `isBetter` handles `toMax`):

```text
n = ndims; λ = population > 0 ? population : 4 + ⌊3 ln n⌋;  μ = mu > 0 ? mu : ⌊λ/2⌋
w'_i = ln((μ + 1)/2) − ln i,  i = 1..μ;   w = w'/Σw';   μ_eff = 1/Σ w_i²
c_σ = (μ_eff + 2)/(n + μ_eff + 5);   d_σ = 1 + 2·max(0, √((μ_eff − 1)/(n + 1)) − 1) + c_σ
c_c = (4 + μ_eff/n)/(n + 4 + 2 μ_eff/n)
c_1 = 2/((n + 1.3)² + μ_eff);   c_μ = min(1 − c_1, 2·(μ_eff − 2 + 1/μ_eff)/((n + 2)² + μ_eff))
χ_n = √n·(1 − 1/(4n) + 1/(21 n²))                     // E‖N(0, I)‖
initialisation: x_1..x_λ uniform in the box, evaluated; m = arithmetic mean; σ = sigma·width;
                C = I (or diagonal ones in "diagonal" mode); p_σ = p_c = 0; B = I; D = ones; g = 0
frame 0 shows the λ initial points
for t = 1..iterations:
  g = g + 1
  sample: z_k ~ N(0, I);  y_k = B·(D ∘ z_k);  x_k = m + σ·y_k                      (diagonal mode: y_k = D ∘ z_k)
  f_k = penalizedFitness(x_k): evaluate clamp(x_k) and add penaltyWeight·Σ_j (x_kj − clamp(x_kj))²  (or plain clamp evaluation)
  sort x by f;  m_old = m;  m = Σ_{i ≤ μ} w_i·x_{i:λ}
  y_w = (m − m_old)/σ;   C^{-1/2}·y_w = B·(D^{-1} ∘ (Bᵀ·y_w))
  p_σ = (1 − c_σ)·p_σ + √(c_σ(2 − c_σ)μ_eff)·C^{-1/2}·y_w
  h_σ = [ ‖p_σ‖ / √(1 − (1 − c_σ)^{2 g}) < 1.4/√n + 1 ]
  p_c = (1 − c_c)·p_c + h_σ·√(c_c(2 − c_c)μ_eff)·y_w
  for i ≤ μ: y_{i:λ} = (x_{i:λ} − m_old)/σ
  C = (1 − c_1 − c_μ)·C + c_1·(p_c p_cᵀ + (1 − h_σ)·c_c(2 − c_c)·C) + c_μ·Σ_{i ≤ μ} w_i·y_{i:λ} y_{i:λ}ᵀ
  σ = σ·exp((c_σ/d_σ)·(‖p_σ‖/χ_n − 1))
  full covariance: recompute B, D = eig(C) every generation when n ≤ 30, otherwise every
                   max(1, ⌊1/(10·n·(c_1 + c_μ))⌋) generations (lazy update); enforce C symmetric
  frame t shows x_1..x_λ (the clamped points that were evaluated)
```

**Parameters** (`group: "algorithm"`; `population` default 0, min 0, description "0 = automatic: 4 + ⌊3 ln n⌋"):

```json
[
  { "name": "sigma", "type": "float", "default": 0.5, "min": 0.01, "max": 1, "step": 0.01, "group": "algorithm",
    "label": { "en": "Initial step size (σ)", "es": "Tamaño de paso inicial (σ)" },
    "description": { "en": "Initial standard deviation of the search distribution as a fraction of the domain width (0.5 in the reference implementation).",
                     "es": "Desviación estándar inicial de la distribución de búsqueda como fracción del ancho del dominio (0.5 en la implementación de referencia)." } },
  { "name": "mu", "type": "integer", "default": 0, "min": 0, "step": 1, "group": "algorithm",
    "label": { "en": "Parents (μ)", "es": "Padres (μ)" },
    "description": { "en": "Number of best offspring recombined into the new mean. 0 = ⌊λ/2⌋.",
                     "es": "Número de mejores descendientes recombinados en la nueva media. 0 = ⌊λ/2⌋." } },
  { "name": "covariance", "type": "string", "default": "auto", "group": "algorithm",
    "label": { "en": "Covariance model", "es": "Modelo de covarianza" },
    "description": { "en": "full = full covariance matrix; diagonal = axis-parallel (linear time); auto = diagonal when the problem has more than 50 dimensions.",
                     "es": "full = matriz de covarianza completa; diagonal = paralela a los ejes (tiempo lineal); auto = diagonal cuando el problema tiene más de 50 dimensiones." } },
  { "name": "boundaryHandling", "type": "string", "default": "penalty", "group": "algorithm",
    "label": { "en": "Boundary handling", "es": "Tratamiento de fronteras" },
    "description": { "en": "penalty = evaluate the closest feasible point plus a quadratic penalty; clamp = evaluate the closest feasible point only.",
                     "es": "penalty = evalúa el punto factible más cercano más una penalización cuadrática; clamp = evalúa solo el punto factible más cercano." } },
  { "name": "penaltyWeight", "type": "float", "default": 1000, "min": 0, "max": 100000, "step": 100, "group": "algorithm",
    "label": { "en": "Penalty weight (α)", "es": "Peso de penalización (α)" },
    "description": { "en": "Multiplier of the squared distance to the repaired point when boundaryHandling is penalty.",
                     "es": "Multiplicador de la distancia al cuadrado al punto reparado cuando boundaryHandling es penalty." } }
]
```

**`meta.json`:**

```json
{
  "id": "cmaes",
  "version": "1.0.0",
  "category": "metaheuristic",
  "subcategory": "evolutionary",
  "domain": "real",
  "shortName": "CMAES",
  "name": { "en": "Covariance Matrix Adaptation Evolution Strategy (CMA-ES)", "es": "Estrategia Evolutiva con Adaptación de la Matriz de Covarianza (CMA-ES)" },
  "description": {
    "en": "Derandomized evolution strategy that samples offspring from a multivariate normal distribution whose covariance matrix is learned from the evolution path and the selected offspring, and adapts a global step size by cumulative step-size adaptation.",
    "es": "Estrategia evolutiva desaleatorizada que muestrea descendientes de una distribución normal multivariada cuya matriz de covarianza se aprende del camino evolutivo y de los descendientes seleccionados, y adapta un tamaño de paso global mediante adaptación acumulativa."
  },
  "author": "Erick Merino",
  "tags": ["population", "real", "continuous", "evolutionary", "evolution-strategy", "model-based", "adaptive"],
  "supportsYielded": true,
  "hasLeap": false
}
```

**Implementation notes.**
- `symmetricEigenDecomposition(C)` (cyclic Jacobi, `src/utils/linalg.ts`) returns eigenvalues and an orthonormal basis; `D = √eigenvalues`, negative eigenvalues (numerical noise) clamped to 1e-20.
- Enforce symmetry (`C = (C + Cᵀ)/2`) before the eigendecomposition.
- In "diagonal" mode `C` is a vector `c_j`, `C^{-1/2}·y` is element-wise, and the rank-one term becomes `(p_c ∘ p_c)`; cost O(λ·n).
- The initial frame needs λ evaluated points before the loop: sample and evaluate them, set `m` to their arithmetic mean (not the weighted mean), `g = 0`.
- For n = 502 (trajectory tab) use `auto` → diagonal; the full mode would cost ~0.3–1 s per eigendecomposition.

**Acceptance tests.** determinism · 51 frames for 50 iterations · sphere 10-D, population 12, 60 iterations, seed 42: best ≤ 1e-12 · Rosenbrock 10-D, 300 iterations: best ≤ 1e-6 · ellipsoid (new benchmark) 20-D with `covariance: full` beats `covariance: diagonal` by ≥ 3 orders of magnitude after 200 iterations (non-blocking, measures rotation invariance) · every frame point inside the box when `boundaryHandling = clamp`.

---

### 6.4 `es` — Evolution Strategy (μ/μ_W, λ) with individual step sizes

**Path:** `src/plugins/metaheuristics/es/` · **Tier 1** · **Effort M** · **Class** `EvolutionStrategy extends IMetaheuristic`

**What it is.** The self-adaptive evolution strategy of Rechenberg and Schwefel in the (μ/μ, λ) form described by Bäck & Schwefel: each individual carries its own vector of standard deviations, mutated log-normally together with the object variables, so the strategy parameters evolve with the solution ("learning" without a gradient).

**References:**

```json
[
  { "doi": "10.1007/978-3-0348-5927-1", "role": "original",
    "title": "Numerische Optimierung von Computer-Modellen mittels der Evolutionsstrategie",
    "authors": ["Hans-Paul Schwefel"], "year": 1977,
    "venue": "Birkhäuser Basel (Interdisciplinary Systems Research, vol. 26)" },
  { "doi": "10.1162/evco.1993.1.1.1", "role": "source",
    "title": "An Overview of Evolutionary Algorithms for Parameter Optimization",
    "authors": ["Thomas Bäck", "Hans-Paul Schwefel"], "year": 1993,
    "venue": "Evolutionary Computation 1(1), 1-23" },
  { "doi": "10.1023/A:1015059928466", "role": "related",
    "title": "Evolution strategies – A comprehensive introduction",
    "authors": ["Hans-Georg Beyer", "Hans-Paul Schwefel"], "year": 2002,
    "venue": "Natural Computing 1(1), 3-52" },
  { "doi": "10.1093/oso/9780195099713.001.0001", "role": "alternative",
    "title": "Evolutionary Algorithms in Theory and Practice: Evolution Strategies, Evolutionary Programming, Genetic Algorithms",
    "authors": ["Thomas Bäck"], "year": 1996,
    "venue": "Oxford University Press" }
]
```

**Algorithm:**

```text
state: λ = population parents { (x_i, σ_i) }, σ_i = sigma·width·(1, …, 1); τ0 = 1/√(2n); τ1 = 1/√(2√n)
for t = 1..iterations:
  offspring = []
  for k = 1..λ:
    p1, p2 = two random parents
    x   = recombination == "intermediate" ? (x_p1 + x_p2)/2 : x_p1                       // object variables
    σ   = recombination == "intermediate" ? (σ_p1 + σ_p2)/2 : σ_p1                       // strategy parameters
    σ'_j = σ_j·exp(τ0·N(0, 1) + τ1·N_j(0, 1))                                            // global + individual mutation
    x'_j = REFLECT(x_j + σ'_j·N_j(0, 1))                                                 // reflect into [lo, hi]
    offspring.push((x', σ', evaluate(x')))
  if selection == "comma": parents = the μ best offspring
  else:                     parents = the μ best of parents ∪ offspring
  the frame shows the λ offspring (not the μ parents)
```

**Parameters** (`group: "algorithm"`; `population` = λ, default 30, min 4):

```json
[
  { "name": "mu", "type": "integer", "default": 5, "min": 1, "step": 1, "group": "algorithm",
    "label": { "en": "Parents (μ)", "es": "Padres (μ)" },
    "description": { "en": "Number of surviving individuals that become parents of the next generation. Keep the ratio λ/μ between 4 and 7.",
                     "es": "Número de individuos supervivientes que se convierten en padres de la siguiente generación. Mantenga la razón λ/μ entre 4 y 7." } },
  { "name": "sigma", "type": "float", "default": 0.1, "min": 0.001, "max": 1, "step": 0.01, "group": "algorithm",
    "label": { "en": "Initial step size (σ)", "es": "Tamaño de paso inicial (σ)" },
    "description": { "en": "Initial per-coordinate standard deviation as a fraction of the domain width; it is self-adapted afterwards.",
                     "es": "Desviación estándar inicial por coordenada como fracción del ancho del dominio; luego se autoadapta." } },
  { "name": "selection", "type": "string", "default": "comma", "group": "algorithm",
    "label": { "en": "Selection scheme", "es": "Esquema de selección" },
    "description": { "en": "comma = (μ, λ): only offspring survive; plus = (μ+λ): parents compete with offspring (elitist).",
                     "es": "comma = (μ, λ): solo sobreviven los descendientes; plus = (μ+λ): los padres compiten con los descendientes (elitista)." } },
  { "name": "recombination", "type": "string", "default": "intermediate", "group": "algorithm",
    "label": { "en": "Recombination", "es": "Recombinación" },
    "description": { "en": "intermediate = average of two random parents; discrete = take each parent's values without averaging.",
                     "es": "intermediate = promedio de dos padres aleatorios; discrete = toma los valores de un padre sin promediar." } }
]
```

**`meta.json`:**

```json
{
  "id": "es",
  "version": "1.0.0",
  "category": "metaheuristic",
  "subcategory": "evolutionary",
  "domain": "real",
  "shortName": "ES",
  "name": { "en": "Evolution Strategy (μ/μ, λ) with self-adaptive step sizes", "es": "Estrategia Evolutiva (μ/μ, λ) con tamaños de paso autoadaptativos" },
  "description": {
    "en": "Classic self-adaptive evolution strategy: each individual carries per-coordinate standard deviations that are mutated log-normally together with its variables, offspring are generated by recombination plus Gaussian mutation, and the best μ survive.",
    "es": "Estrategia evolutiva clásica autoadaptativa: cada individuo lleva desviaciones estándar por coordenada que se mutan log-normalmente junto con sus variables, los descendientes se generan por recombinación más mutación gaussiana y sobreviven los mejores μ."
  },
  "author": "Erick Merino",
  "tags": ["population", "real", "continuous", "evolutionary", "evolution-strategy", "adaptive", "classic"],
  "supportsYielded": true,
  "hasLeap": false
}
```

**Implementation notes.**
- Use `reflectPoint` for Gaussian mutations; clamping would bias the population towards the bounds.
- Validate `mu ≤ population` (throw otherwise).
- In `plus` selection, keep the strategy vector together with the object vector (`SolutionBasic` has no σ field: store a parallel array or add `SolutionWithStrategy extends SolutionBasic { sigma: number[] }` in the plugin file).
- Evaluations per iteration: λ.

**Acceptance tests.** determinism · 51 frames for 50 iterations · `mu = 40 > population = 30` throws · sphere 10-D, population 30, μ = 5, 300 iterations, seed 42: best ≤ 1e-6 · σ of the surviving parents decreases monotonically on sphere (log σ via `verbose`).

---

### 6.5 `ga-real` — Real-coded Genetic Algorithm

**Path:** `src/plugins/metaheuristics/ga-real/` · **Tier 1** · **Effort M** · **Class** `RealCodedGA extends IMetaheuristic`

**What it is.** A generational genetic algorithm operating directly on real vectors: tournament (or rank) selection, crossover designed for real parameters (simulated binary crossover, blend-α, uniform, arithmetic), polynomial mutation, elitism. It complements the existing categorical `genetic` and is the base of the `memetic` plugin.

**References:**

```json
[
  { "doi": "10.7551/mitpress/1090.001.0001", "role": "original",
    "title": "Adaptation in Natural and Artificial Systems",
    "authors": ["John H. Holland"], "year": 1992,
    "venue": "The MIT Press" },
  { "doi": "10.1162/106365601750190406", "role": "source",
    "title": "Self-Adaptive Genetic Algorithms with Simulated Binary Crossover",
    "authors": ["Kalyanmoy Deb", "Hans-Georg Beyer"], "year": 2001,
    "venue": "Evolutionary Computation 9(2), 197-221" },
  { "doi": "10.1016/B978-0-08-094832-4.50018-0", "role": "alternative",
    "title": "Real-Coded Genetic Algorithms and Interval-Schemata",
    "authors": ["Larry J. Eshelman", "J. David Schaffer"], "year": 1993,
    "venue": "Foundations of Genetic Algorithms 2 (FOGA 1992), Elsevier, 187-202" },
  { "doi": "10.1002/int.10091", "role": "related",
    "title": "A taxonomy for the crossover operator for real-coded genetic algorithms: An experimental study",
    "authors": ["F. Herrera", "M. Lozano", "A. M. Sánchez"], "year": 2003,
    "venue": "International Journal of Intelligent Systems 18(3), 309-338" },
  { "doi": "10.1016/B978-0-08-050684-5.50008-2", "role": "related",
    "title": "A Comparative Analysis of Selection Schemes Used in Genetic Algorithms",
    "authors": ["David E. Goldberg", "Kalyanmoy Deb"], "year": 1991,
    "venue": "Foundations of Genetic Algorithms (FOGA 1990), Morgan Kaufmann, 69-93" }
]
```

(The original SBX publication — Deb & Agrawal 1995, *Complex Systems* 9(2):115–148 — and the polynomial mutation paper — Deb & Goyal 1996 — have no DOI; the 2001 paper is the DOI-bearing source that describes both operators.)

**Algorithm:**

```text
crossover(a, b) → two children (per variable j, with the rules of the selected operator):
  sbx (η = etaC):  if rand < 0.5 and |a_j − b_j| > 1e-12:
                      u = rand;  β = (2u)^{1/(η+1)}  if u ≤ 0.5  else  (1/(2(1 − u)))^{1/(η+1)}
                      c1_j = 0.5·[(1 + β)·a_j + (1 − β)·b_j];   c2_j = 0.5·[(1 − β)·a_j + (1 + β)·b_j]
                      if a child coordinate leaves [lo, hi]: redraw u (max 10 tries), then clamp
                   else: c1_j = a_j, c2_j = b_j (swap both if rand ≥ 0.5)
  blxAlpha:        d = |a_j − b_j|;  c_j ~ U(min(a_j, b_j) − α·d, max(a_j, b_j) + α·d); clamp
  uniform:         c1_j = rand < 0.5 ? a_j : b_j (and the other way for c2_j)
  arithmetic:      c1_j = λ·a_j + (1 − λ)·b_j, c2_j = (1 − λ)·a_j + λ·b_j with λ ~ U(0, 1)
mutation(x): for each variable j, with probability pm (= mutationRate, or 1/n when mutationRate = 0):
     u = rand;  δ = (2u)^{1/(η_m+1)} − 1            if u < 0.5 →  x_j ← x_j + δ·(x_j − lo)
              δ = 1 − (2(1 − u))^{1/(η_m+1)}        otherwise →  x_j ← x_j + δ·(hi − x_j)         (η_m = etaM)
selection:  tournament → best of `tournamentSize` individuals drawn with replacement
            rank       → stochastic universal sampling on fitness ranks (1 = worst … N = best)
for t = 1..iterations:
  sort P;  elites = the best eliteCount individuals (copies)
  children = []
  while children.length < N − eliteCount:
     a = selection(); b = selection()
     [c1, c2] = rand < crossoverRate ? crossover(a, b) : [copy a, copy b]
     c1 = mutation(c1); c2 = mutation(c2); clamp; evaluate; push into children
  P = elites ∪ children (first N − eliteCount children)
```

**Parameters** (`group: "algorithm"`; `population` default 30, min 4):

```json
[
  { "name": "crossover", "type": "string", "default": "sbx", "group": "algorithm",
    "label": { "en": "Crossover operator", "es": "Operador de cruce" },
    "description": { "en": "sbx = simulated binary crossover; blxAlpha = blend-α crossover; uniform; arithmetic.",
                     "es": "sbx = cruce binario simulado; blxAlpha = cruce mezcla-α; uniform; arithmetic." } },
  { "name": "crossoverRate", "type": "float", "default": 0.9, "min": 0, "max": 1, "step": 0.01, "group": "algorithm",
    "label": { "en": "Crossover rate", "es": "Tasa de cruce" },
    "description": { "en": "Probability that a pair of parents is recombined instead of copied.",
                     "es": "Probabilidad de que una pareja de padres se recombine en lugar de copiarse." } },
  { "name": "etaC", "type": "float", "default": 20, "min": 2, "max": 100, "step": 1, "group": "algorithm",
    "label": { "en": "SBX distribution index (η_c)", "es": "Índice de distribución del SBX (η_c)" },
    "description": { "en": "Controls how close children stay to their parents: larger values produce children nearer to the parents.",
                     "es": "Controla qué tan cerca quedan los hijos de sus padres: valores mayores producen hijos más cercanos a los padres." } },
  { "name": "alpha", "type": "float", "default": 0.5, "min": 0, "max": 1, "step": 0.05, "group": "algorithm",
    "label": { "en": "BLX expansion (α)", "es": "Expansión de BLX (α)" },
    "description": { "en": "Fraction of the parents' distance by which the blend-α interval extends beyond them.",
                     "es": "Fracción de la distancia entre padres en la que el intervalo del cruce mezcla-α se extiende más allá de ellos." } },
  { "name": "mutationRate", "type": "float", "default": 0, "min": 0, "max": 1, "step": 0.01, "group": "algorithm",
    "label": { "en": "Mutation rate", "es": "Tasa de mutación" },
    "description": { "en": "Probability of mutating each variable. 0 = 1/dimensions (the usual recommendation).",
                     "es": "Probabilidad de mutar cada variable. 0 = 1/dimensiones (la recomendación habitual)." } },
  { "name": "etaM", "type": "float", "default": 20, "min": 2, "max": 100, "step": 1, "group": "algorithm",
    "label": { "en": "Polynomial mutation index (η_m)", "es": "Índice de mutación polinomial (η_m)" },
    "description": { "en": "Controls the size of polynomial mutations: larger values give smaller perturbations.",
                     "es": "Controla el tamaño de las mutaciones polinomiales: valores mayores dan perturbaciones menores." } },
  { "name": "selection", "type": "string", "default": "tournament", "group": "algorithm",
    "label": { "en": "Selection scheme", "es": "Esquema de selección" },
    "description": { "en": "tournament = best of tournamentSize individuals; rank = stochastic universal sampling over fitness ranks.",
                     "es": "tournament = el mejor de tournamentSize individuos; rank = muestreo universal estocástico sobre los rangos de aptitud." } },
  { "name": "tournamentSize", "type": "integer", "default": 2, "min": 2, "max": 10, "step": 1, "group": "algorithm",
    "label": { "en": "Tournament size", "es": "Tamaño del torneo" },
    "description": { "en": "Number of individuals compared in each tournament.",
                     "es": "Número de individuos comparados en cada torneo." } },
  { "name": "eliteCount", "type": "integer", "default": 1, "min": 0, "step": 1, "group": "algorithm",
    "label": { "en": "Elites", "es": "Élites" },
    "description": { "en": "Number of best individuals copied unchanged into the next generation.",
                     "es": "Número de mejores individuos copiados sin cambios a la siguiente generación." } }
]
```

**`meta.json`:**

```json
{
  "id": "ga-real",
  "version": "1.0.0",
  "category": "metaheuristic",
  "subcategory": "evolutionary",
  "domain": "real",
  "shortName": "RCGA",
  "name": { "en": "Real-Coded Genetic Algorithm", "es": "Algoritmo Genético de Codificación Real" },
  "description": {
    "en": "Generational genetic algorithm working directly on real vectors: tournament or rank selection, real-parameter crossover (simulated binary, blend-α, uniform or arithmetic), polynomial mutation and elitism.",
    "es": "Algoritmo genético generacional que trabaja directamente sobre vectores reales: selección por torneo o por rango, cruce para parámetros reales (binario simulado, mezcla-α, uniforme o aritmético), mutación polinomial y elitismo."
  },
  "author": "Erick Merino",
  "tags": ["population", "real", "continuous", "evolutionary", "genetic-algorithm", "recombination", "classic"],
  "supportsYielded": true,
  "hasLeap": false
}
```

**Implementation notes.**
- `eliteCount` is capped at `population − 2` so that at least two children are generated each generation.
- Evaluate exactly `N` children (and re-evaluate nothing: elites keep their fitness).
- Roulette-wheel selection on raw fitness is deliberately absent: negative and zero fitness values make it undefined on the library's problems.

**Acceptance tests.** determinism · 51 frames for 50 iterations · all four crossovers run on `sphere` and `rastrigrin` · sphere 10-D, population 30, 300 iterations, seed 42: best ≤ 1e-3 with `sbx` (pin) · `mutationRate: 0` mutates on average 1 variable per child (count mutated coordinates over 1000 children).

---

### 6.6 `ga-permutation` — Permutation Genetic Algorithm

**Path:** `src/plugins/metaheuristics/ga-permutation/` · **Tier 1** · **Effort M** · **Class** `PermutationGA extends IMetaheuristic`

**What it is.** A genetic algorithm whose individuals are permutations (TSP tours, QAP assignments, job sequences, N-Queens rows), with order-based crossover (OX, PMX, CX) and permutation-safe mutations. It requires the `representation` hint of Section 5.5 (or the inference rule `isPermutationProblem`).

**References:**

```json
[
  { "doi": "10.1023/A:1006529012972", "role": "source",
    "title": "Genetic Algorithms for the Travelling Salesman Problem: A Review of Representations and Operators",
    "authors": ["P. Larrañaga", "C. M. H. Kuijpers", "R. H. Murga", "I. Inza", "S. Dizdarevic"], "year": 1999,
    "venue": "Artificial Intelligence Review 13(2), 129-170" },
  { "doi": "10.7551/mitpress/1090.001.0001", "role": "original",
    "title": "Adaptation in Natural and Artificial Systems",
    "authors": ["John H. Holland"], "year": 1992,
    "venue": "The MIT Press" },
  { "doi": "10.1287/ijoc.6.2.154", "role": "alternative",
    "title": "Genetic Algorithms and Random Keys for Sequencing and Optimization",
    "authors": ["James C. Bean"], "year": 1994,
    "venue": "ORSA Journal on Computing 6(2), 154-160" },
  { "doi": "10.1016/B978-0-08-050684-5.50008-2", "role": "related",
    "title": "A Comparative Analysis of Selection Schemes Used in Genetic Algorithms",
    "authors": ["David E. Goldberg", "Kalyanmoy Deb"], "year": 1991,
    "venue": "Foundations of Genetic Algorithms (FOGA 1990), Morgan Kaufmann, 69-93" }
]
```

(PMX — Goldberg & Lingle 1985 — and OX — Davis 1985 — appeared in conference proceedings without DOIs; the 1999 review is the citable source.)

**Algorithm:**

```text
initialisation: individuals = uniform random permutations of the category set (length n = ndims)
crossover(a, b):
  ox  (order crossover):   pick two cut points; copy a[cut1..cut2] into the child; fill the rest with the
                           genes of b in order starting after cut2, skipping genes already present
  pmx (partially mapped):   copy a[cut1..cut2]; for each position p in the segment take g = b[p]; if g is not
                           yet in the child, find where g sits in a (position q): if q is inside the segment
                           repeat with b[q], otherwise place g at q; copy the remaining genes from b
  cx  (cycle crossover):   alternate cycles of positions of a and b to child 1 / child 2
mutation(x):
  swap:    exchange two random positions            invert:  reverse a random sub-sequence
  insert:  remove one gene and reinsert elsewhere   scramble: shuffle a random sub-sequence
for t = 1..iterations:
  elites = best eliteCount;  children = []
  while children.length < N − eliteCount:
     a = tournament(k); b = tournament(k)
     [c1, c2] = rand < crossoverRate ? crossover(a, b) : [a, b]
     for each child: if rand < mutationRate: child = mutation(child); evaluate(child); push
  P = elites ∪ children
```

**Parameters** (`group: "algorithm"`; `population` default 30, min 4):

```json
[
  { "name": "crossover", "type": "string", "default": "ox", "group": "algorithm",
    "label": { "en": "Crossover operator", "es": "Operador de cruce" },
    "description": { "en": "ox = order crossover; pmx = partially mapped crossover; cx = cycle crossover.",
                     "es": "ox = cruce por orden; pmx = cruce parcialmente mapeado; cx = cruce por ciclos." } },
  { "name": "crossoverRate", "type": "float", "default": 0.9, "min": 0, "max": 1, "step": 0.01, "group": "algorithm",
    "label": { "en": "Crossover rate", "es": "Tasa de cruce" },
    "description": { "en": "Probability that a pair of parents is recombined instead of copied.",
                     "es": "Probabilidad de que una pareja de padres se recombine en lugar de copiarse." } },
  { "name": "mutation", "type": "string", "default": "invert", "group": "algorithm",
    "label": { "en": "Mutation operator", "es": "Operador de mutación" },
    "description": { "en": "swap, insert, invert (2-opt-like sub-sequence reversal) or scramble.",
                     "es": "swap, insert, invert (inversión de una subsecuencia, similar a 2-opt) o scramble." } },
  { "name": "mutationRate", "type": "float", "default": 0.2, "min": 0, "max": 1, "step": 0.01, "group": "algorithm",
    "label": { "en": "Mutation rate", "es": "Tasa de mutación" },
    "description": { "en": "Probability that a child is mutated.",
                     "es": "Probabilidad de que un hijo sea mutado." } },
  { "name": "tournamentSize", "type": "integer", "default": 2, "min": 2, "max": 10, "step": 1, "group": "algorithm",
    "label": { "en": "Tournament size", "es": "Tamaño del torneo" },
    "description": { "en": "Number of individuals compared in each tournament.",
                     "es": "Número de individuos comparados en cada torneo." } },
  { "name": "eliteCount", "type": "integer", "default": 1, "min": 0, "step": 1, "group": "algorithm",
    "label": { "en": "Elites", "es": "Élites" },
    "description": { "en": "Number of best individuals copied unchanged into the next generation.",
                     "es": "Número de mejores individuos copiados sin cambios a la siguiente generación." } }
]
```

**`meta.json`:**

```json
{
  "id": "ga-permutation",
  "version": "1.0.0",
  "category": "metaheuristic",
  "subcategory": "evolutionary",
  "domain": "categorical",
  "shortName": "PermGA",
  "name": { "en": "Permutation Genetic Algorithm", "es": "Algoritmo Genético de Permutaciones" },
  "description": {
    "en": "Genetic algorithm for problems whose solutions are permutations (tours, assignments, sequences): order-based crossover (OX, PMX, CX), permutation-safe mutation (swap, insert, invert, scramble), tournament selection and elitism.",
    "es": "Algoritmo genético para problemas cuyas soluciones son permutaciones (recorridos, asignaciones, secuencias): cruce basado en orden (OX, PMX, CX), mutación segura para permutaciones (swap, insert, invert, scramble), selección por torneo y elitismo."
  },
  "author": "Erick Merino",
  "tags": ["population", "categorical", "discrete", "permutation", "evolutionary", "genetic-algorithm", "recombination"],
  "supportsYielded": true,
  "hasLeap": false
}
```

**Implementation notes.**
- Constructor: `if (!isPermutationProblem(problem)) throw new Error("ga-permutation requires a permutation problem (all dimensions must share one category set of size ndims)")`.
- Genes are the **category values** (numbers or strings); operators only need equality comparison; use the order of `problem.categorics[0]` to index.
- Apply `repairFunction` only if the problem defines it (permutation operators always produce valid permutations).
- Pair with the gold standards of Section 8.2: `tsp`, `qap`, `flowshop`, `nqueens`.

**Acceptance tests.** throws on `knapsack-categorical` and `sphere` · every frame point is a permutation of the category set (no duplicates) on `nqueens` 8×8 and `tsp` 20 cities · solves the 8-Queens problem (fitness 0) within 100 generations with population 50 and seed 42 in ≥ 9 of 10 seeds · tour length on a seeded 20-city TSP is at least 5 % shorter than a random tour after 50 generations.

---

### 6.7 `umda` — Gaussian Univariate Marginal Distribution Algorithm

**Path:** `src/plugins/metaheuristics/umda/` · **Tier 1** · **Effort S** · **Class** `UmdaGaussian extends IMetaheuristic`

**What it is.** The simplest estimation-of-distribution algorithm for continuous variables: select the best half of the population, estimate an independent normal distribution per coordinate, resample a new population from it. No crossover, no mutation: selection + estimation + sampling is the whole algorithm, which makes it the best introduction to model-based search and to the problem of premature variance collapse.

**References:**

```json
[
  { "doi": "10.1007/3-540-61723-X_983", "role": "original",
    "title": "From recombination of genes to the estimation of distributions II. Continuous parameters",
    "authors": ["H. Mühlenbein", "J. Bendisch", "H.-M. Voigt"], "year": 1996,
    "venue": "Parallel Problem Solving from Nature — PPSN IV, Lecture Notes in Computer Science 1141, 188-197" },
  { "doi": "10.1162/evco.1997.5.3.303", "role": "alternative",
    "title": "The Equation for Response to Selection and Its Use for Prediction",
    "authors": ["Heinz Mühlenbein"], "year": 1997,
    "venue": "Evolutionary Computation 5(3), 303-346" },
  { "doi": "10.1007/978-1-4615-1539-5", "role": "source",
    "title": "Estimation of Distribution Algorithms: A New Tool for Evolutionary Computation",
    "authors": ["Pedro Larrañaga", "Jose A. Lozano"], "year": 2002,
    "venue": "Kluwer Academic Publishers" },
  { "doi": "10.1023/A:1013500812258", "role": "related",
    "title": "A Survey of Optimization by Building and Using Probabilistic Models",
    "authors": ["Martin Pelikan", "David E. Goldberg", "Fernando G. Lobo"], "year": 2002,
    "venue": "Computational Optimization and Applications 21(1), 5-20" }
]
```

**Algorithm:**

```text
for t = 1..iterations:
  sort P by fitness;  K = max(2, ⌈selectionRatio·N⌉);  S = best K individuals
  for j = 1..n:  μ_j = mean(S_j);  s_j = populationStd(S_j);  s_j = max(s_j, varianceFloor·width)
  elites = best eliteCount individuals (copies)
  P = elites ∪ { clamp(μ + s ∘ N(0, 1)) : N − eliteCount samples }, evaluated
```

**Parameters** (`group: "algorithm"`; `population` default 30, min 4):

```json
[
  { "name": "selectionRatio", "type": "float", "default": 0.5, "min": 0.1, "max": 0.9, "step": 0.05, "group": "algorithm",
    "label": { "en": "Selection ratio", "es": "Proporción de selección" },
    "description": { "en": "Fraction of best individuals used to estimate the distribution (truncation selection).",
                     "es": "Fracción de mejores individuos usada para estimar la distribución (selección por truncamiento)." } },
  { "name": "eliteCount", "type": "integer", "default": 1, "min": 0, "step": 1, "group": "algorithm",
    "label": { "en": "Elites", "es": "Élites" },
    "description": { "en": "Number of best individuals copied unchanged into the next generation.",
                     "es": "Número de mejores individuos copiados sin cambios a la siguiente generación." } },
  { "name": "varianceFloor", "type": "float", "default": 0, "min": 0, "max": 0.1, "step": 0.001, "group": "algorithm",
    "label": { "en": "Variance floor", "es": "Piso de varianza" },
    "description": { "en": "Minimum standard deviation per coordinate as a fraction of the domain width (0 = none). Prevents premature convergence at the cost of final precision.",
                     "es": "Desviación estándar mínima por coordenada como fracción del ancho del dominio (0 = ninguna). Evita la convergencia prematura a costa de la precisión final." } }
]
```

**`meta.json`:**

```json
{
  "id": "umda",
  "version": "1.0.0",
  "category": "metaheuristic",
  "subcategory": "estimation-of-distribution",
  "domain": "real",
  "shortName": "UMDA",
  "name": { "en": "Univariate Marginal Distribution Algorithm (Gaussian UMDA)", "es": "Algoritmo de Distribución Marginal Univariada (UMDA Gaussiana)" },
  "description": {
    "en": "Estimation-of-distribution algorithm that selects the best individuals, estimates an independent normal distribution per variable and samples the next population from it, without crossover or mutation.",
    "es": "Algoritmo de estimación de distribuciones que selecciona los mejores individuos, estima una distribución normal independiente por variable y muestrea la siguiente población a partir de ella, sin cruce ni mutación."
  },
  "author": "Erick Merino",
  "tags": ["population", "real", "continuous", "estimation-of-distribution", "model-based", "classic"],
  "supportsYielded": true,
  "hasLeap": false
}
```

**Implementation notes.**
- Use the population standard deviation (divide by K); with K = 2 the estimate is cheap but noisy — fine for a pedagogical plugin.
- Evaluations per iteration: `N − eliteCount`.
- `varianceFloor = 0` reproduces the textbook algorithm; `0.001`–`0.01` makes it robust on multimodal functions.

**Acceptance tests.** determinism · 51 frames for 50 iterations · sphere 10-D, population 100, 100 iterations, seed 42: best ≤ 1e-8 (pin) · mean of the sampled points equals μ (±3σ/√N) on a fixed seed (statistical check of the sampler).

---

### 6.8 `pso-lbest` — Local-best PSO with population topologies

**Path:** `src/plugins/metaheuristics/pso-lbest/` · **Tier 1** · **Effort S** · **Class** `LbestPSO extends PSOMH_Real` (import from `../pso/index`)

**What it is.** The same velocity update as the existing `pso`, but the social term points to the best **neighbour** instead of the global best. Rings and grids slow the spread of information, keep diversity and often improve results on multimodal functions (Kennedy 1999; Kennedy & Mendes 2002). This is the plugin with the best effort/benefit ratio of the list: ~60 lines on top of `PSOMH_Real`.

**References:**

```json
[
  { "doi": "10.1109/CEC.2002.1004493", "role": "original",
    "title": "Population structure and particle swarm performance",
    "authors": ["J. Kennedy", "R. Mendes"], "year": 2002,
    "venue": "Proceedings of the 2002 Congress on Evolutionary Computation (CEC'02), 1671-1676" },
  { "doi": "10.1109/CEC.1999.785509", "role": "alternative",
    "title": "Small worlds and mega-minds: effects of neighborhood topology on particle swarm performance",
    "authors": ["J. Kennedy"], "year": 1999,
    "venue": "Proceedings of the 1999 Congress on Evolutionary Computation, 1931-1938" },
  { "doi": "10.1109/TEVC.2004.826074", "role": "related",
    "title": "The Fully Informed Particle Swarm: Simpler, Maybe Better",
    "authors": ["R. Mendes", "J. Kennedy", "J. Neves"], "year": 2004,
    "venue": "IEEE Transactions on Evolutionary Computation 8(3), 204-210" },
  { "doi": "10.1007/s11721-007-0002-0", "role": "related",
    "title": "Particle swarm optimization: An overview",
    "authors": ["Riccardo Poli", "James Kennedy", "Tim Blackwell"], "year": 2007,
    "venue": "Swarm Intelligence 1(1), 33-57" }
]
```

**Algorithm:**

```text
neighbourhoods (fixed for the run unless stated):
  ring:        N(i) = { i − l, …, i + l } (mod N), l = neighborhoodSize
  vonNeumann:  place particles on a rows × cols square grid (rows = cols = ⌈√N⌉); N(i) = 4 neighbours, wrap-around
  random:      N(i) = neighborhoodSize distinct random indices, re-drawn every iteration (dynamic topology)
  star:        N(i) = all particles (equivalent to gbest `pso`)
velocity update of particle i (same constants as `pso`):
  lbest_i = best personal best among N(i) ∪ { i }
  v_ij = omega·v_ij + phiP·r1·(pbest_ij − x_ij) + phiG·r2·(lbest_ij − x_ij)
  x_i = wrap(x_i + v_i)  (cutModPoint, inherited from PSOMH_Real.move)
```

**Parameters** (`group: "algorithm"`; `population` default 30, min 4):

```json
[
  { "name": "topology", "type": "string", "default": "ring", "group": "algorithm",
    "label": { "en": "Topology", "es": "Topología" },
    "description": { "en": "ring = l neighbours on each side; vonNeumann = square grid; random = k random neighbours re-drawn each iteration; star = global best.",
                     "es": "ring = l vecinos a cada lado; vonNeumann = cuadrícula; random = k vecinos aleatorios redibujados en cada iteración; star = mejor global." } },
  { "name": "neighborhoodSize", "type": "integer", "default": 2, "min": 1, "step": 1, "group": "algorithm",
    "label": { "en": "Neighborhood size (l)", "es": "Tamaño del vecindario (l)" },
    "description": { "en": "Half-width of the ring or number of random neighbours. Ignored by vonNeumann and star.",
                     "es": "Semiancho del anillo o número de vecinos aleatorios. Se ignora con vonNeumann y star." } },
  { "name": "omega", "type": "float", "default": 0.5, "min": 0, "max": 2, "step": 0.01, "group": "algorithm",
    "label": { "en": "Inertia weight (Omega)", "es": "Peso de inercia (Omega)" },
    "description": { "en": "Controls how much of each particle's previous velocity is preserved.",
                     "es": "Controla qué proporción de la velocidad previa de cada partícula se conserva." } },
  { "name": "phiP", "type": "float", "default": 1, "min": 0, "max": 4, "step": 0.01, "group": "algorithm",
    "label": { "en": "Cognitive coefficient (Phi P)", "es": "Coeficiente cognitivo (Phi P)" },
    "description": { "en": "Attraction weight toward each particle's own personal best position.",
                     "es": "Peso de atracción hacia la mejor posición personal de cada partícula." } },
  { "name": "phiG", "type": "float", "default": 1, "min": 0, "max": 4, "step": 0.01, "group": "algorithm",
    "label": { "en": "Social coefficient (Phi G)", "es": "Coeficiente social (Phi G)" },
    "description": { "en": "Attraction weight toward the best position found by the neighbourhood.",
                     "es": "Peso de atracción hacia la mejor posición encontrada por el vecindario." } }
]
```

**`meta.json`:**

```json
{
  "id": "pso-lbest",
  "version": "1.0.0",
  "category": "metaheuristic",
  "subcategory": "swarm-intelligence",
  "domain": "real",
  "shortName": "LbestPSO",
  "name": { "en": "Particle Swarm Optimization with local best (lbest PSO)", "es": "Optimización por Enjambre de Partículas con mejor local (lbest PSO)" },
  "description": {
    "en": "PSO variant in which the social attraction points to the best personal position found inside each particle's neighbourhood (ring, square grid, random or global topology), slowing down information flow and preserving diversity.",
    "es": "Variante de PSO en la que la atracción social apunta a la mejor posición personal encontrada dentro del vecindario de cada partícula (anillo, cuadrícula, aleatoria o global), ralentizando el flujo de información y preservando la diversidad."
  },
  "author": "Erick Merino",
  "tags": ["population", "real", "swarm", "continuous"],
  "supportsYielded": true,
  "hasLeap": false
}
```

**Implementation notes.**
- Do not copy the `runYielded` loop again: override only the per-iteration part. If `PSOMH_Real` were refactored to expose `protected socialBest(i): number[]` (default: global best), `pso-lbest` would be a 30-line subclass without any loop duplication — the recommended refactor (non-breaking: `pso` keeps its behaviour).
- `neighborhoodSize ≥ N` reduces `ring` to `star`; clamp `l` to `⌊(N − 1)/2⌋`.
- Frame contract: to stay consistent with `pso` (whose loop yields the legacy way), either reuse the parent loop as is (legacy frames) or implement the canonical contract; the card recommends the canonical contract, i.e. a new `runYielded(opts)`.

**Acceptance tests.** determinism · `topology: star` gives the same trajectory as `pso` with the same seed only if the RNG consumption is identical — otherwise assert equality of the *best fitness after 1 iteration* (non-blocking) · on `rastrigrin` 10-D (50 seeds) `ring` reaches a better median best-fitness than `star` (non-blocking, documented in the test comment).

---

### 6.9 `bpso` — Binary Particle Swarm Optimization

**Path:** `src/plugins/metaheuristics/bpso/` · **Tier 1** · **Effort S** · **Class** `BinaryPSO extends IMetaheuristic`

**What it is.** Kennedy & Eberhart's discrete PSO: the velocity update is unchanged, but positions are bits obtained by thresholding a sigmoid (or another transfer function) of the velocity. It is the natural optimizer for the binary problems of Section 8.2 (Max-Cut, Max-SAT, LABS, set cover) and for the existing `knapsack-categorical`, and it exercises the binarization utilities that already exist in `src/utils` (`sShape*`, `vShape*`, `standard`, `complement`, `elitist`).

**References:**

```json
[
  { "doi": "10.1109/ICSMC.1997.637339", "role": "original",
    "title": "A discrete binary version of the particle swarm algorithm",
    "authors": ["J. Kennedy", "R. C. Eberhart"], "year": 1997,
    "venue": "Proceedings of the 1997 IEEE International Conference on Systems, Man, and Cybernetics, 5, 4104-4108" },
  { "doi": "10.3390/math13193129", "role": "source",
    "title": "An Experimental Study of Transfer Functions and Binarization Strategies in Binary Arithmetic Optimization",
    "authors": ["Broderick Crawford", "Ricardo Soto", "Hugo Caballero", "Gino Astorga", "Felipe Cisternas-Caneo", "Fabián Solís-Piñones", "Giovanni Giachetti"], "year": 2025,
    "venue": "Mathematics 13(19), 3129" },
  { "doi": "10.1016/j.swevo.2018.08.006", "role": "related",
    "title": "A clustering algorithm applied to the binarization of Swarm intelligence continuous metaheuristics",
    "authors": ["José García", "Broderick Crawford", "Ricardo Soto", "Gino Astorga"], "year": 2019,
    "venue": "Swarm and Evolutionary Computation 44, 646-664" },
  { "doi": "10.3390/math9222887", "role": "related",
    "title": "A Novel Learning-Based Binarization Scheme Selector for Swarm Algorithms Solving Combinatorial Problems",
    "authors": ["José Lemus-Romani", "Marcelo Becerra-Rozas", "Broderick Crawford", "Ricardo Soto", "Felipe Cisternas-Caneo", "Emanuel Vega", "Mauricio Castillo", "Diego Tapia", "Gino Astorga", "Wenceslao Palma", "Carlos Castro", "José García"], "year": 2021,
    "venue": "Mathematics 9(22), 2887" }
]
```

**Algorithm:**

```text
requires: every problem.categorics[j] has exactly 2 entries; bit 0 ↔ categorics[j][0], bit 1 ↔ categorics[j][1]
state: x_i ∈ {0,1}^n (random), v_i ~ U(−vMax, vMax)^n, pbest_i = x_i, gbest = best
for t = 1..iterations:
  for each particle i, for j = 1..n:
     v_ij = omega·v_ij + phiP·r1·(pbest_ij − x_ij) + phiG·r2·(gbest_j − x_ij);   v_ij = clamp(v_ij, −vMax, vMax)
     s = transfer(v_ij)      // sigmoid = sShape2 = 1/(1 + e^{−v}); or sShape1/3/4, vShape1..4 of src/utils/binarizationFloat.ts
     x_ij = binarize(s)      // rule standard: rand < s ? 1 : 0; complement / elitist as in binarizationStrategy.ts
  evaluate x_i (point = categories mapped from bits); update pbest_i, gbest
```

**Parameters** (`group: "algorithm"`; `population` default 30, min 2):

```json
[
  { "name": "transfer", "type": "string", "default": "sigmoid", "group": "algorithm",
    "label": { "en": "Transfer function", "es": "Función de transferencia" },
    "description": { "en": "Maps velocity to the probability of 1: sigmoid, sShape1, sShape3, sShape4, vShape1, vShape2, vShape3 or vShape4.",
                     "es": "Mapea la velocidad a la probabilidad de 1: sigmoid, sShape1, sShape3, sShape4, vShape1, vShape2, vShape3 o vShape4." } },
  { "name": "binarizationRule", "type": "string", "default": "standard", "group": "algorithm",
    "label": { "en": "Binarization rule", "es": "Regla de binarización" },
    "description": { "en": "standard = compare with a uniform random number; complement = second chance with the complement; elitist = biased toward the current bit.",
                     "es": "standard = compara con un número aleatorio uniforme; complement = segunda oportunidad con el complemento; elitist = sesgada hacia el bit actual." } },
  { "name": "vMax", "type": "float", "default": 4, "min": 0.5, "max": 10, "step": 0.5, "group": "algorithm",
    "label": { "en": "Maximum velocity", "es": "Velocidad máxima" },
    "description": { "en": "Clamps |v| so that the sigmoid does not saturate and bits can still flip.",
                     "es": "Acota |v| para que la sigmoide no se sature y los bits aún puedan cambiar." } },
  { "name": "omega", "type": "float", "default": 0.5, "min": 0, "max": 2, "step": 0.01, "group": "algorithm",
    "label": { "en": "Inertia weight (Omega)", "es": "Peso de inercia (Omega)" },
    "description": { "en": "Controls how much of each particle's previous velocity is preserved.",
                     "es": "Controla qué proporción de la velocidad previa de cada partícula se conserva." } },
  { "name": "phiP", "type": "float", "default": 1, "min": 0, "max": 4, "step": 0.01, "group": "algorithm",
    "label": { "en": "Cognitive coefficient (Phi P)", "es": "Coeficiente cognitivo (Phi P)" },
    "description": { "en": "Attraction weight toward each particle's own personal best position.",
                     "es": "Peso de atracción hacia la mejor posición personal de cada partícula." } },
  { "name": "phiG", "type": "float", "default": 1, "min": 0, "max": 4, "step": 0.01, "group": "algorithm",
    "label": { "en": "Social coefficient (Phi G)", "es": "Coeficiente social (Phi G)" },
    "description": { "en": "Attraction weight toward the global best position found by the swarm.",
                     "es": "Peso de atracción hacia la mejor posición global encontrada por el enjambre." } }
]
```

**`meta.json`:**

```json
{
  "id": "bpso",
  "version": "1.0.0",
  "category": "metaheuristic",
  "subcategory": "swarm-intelligence",
  "domain": "categorical",
  "shortName": "BPSO",
  "name": { "en": "Binary Particle Swarm Optimization (BPSO)", "es": "Optimización por Enjambre de Partículas Binario (BPSO)" },
  "description": {
    "en": "Discrete PSO for binary-encoded categorical problems: velocities are updated as in PSO and mapped through a transfer function to the probability of setting each bit.",
    "es": "PSO discreto para problemas categóricos con codificación binaria: las velocidades se actualizan como en PSO y se mapean mediante una función de transferencia a la probabilidad de activar cada bit."
  },
  "author": "Erick Merino",
  "tags": ["population", "categorical", "discrete", "binary", "swarm", "classic"],
  "supportsYielded": true,
  "hasLeap": false
}
```

**Implementation notes.**
- Constructor throws `"bpso requires binary problems (two categories per dimension)"` otherwise.
- `points` in the frames are the **category arrays** (what the categorical tab renders), not the velocities.
- Evaluations per iteration: N.

**Acceptance tests.** throws on `sphere` and on `sudoku` (9 categories) · solves `knapsack-categorical` (20 items, capacity 50, seed 0) to the same value as `genetic` or better in ≥ 8 of 10 seeds · Max-Cut (Section 8.2) improves over random sampling in 20 iterations.

---

### 6.10 `gwo` — Grey Wolf Optimizer

**Path:** `src/plugins/metaheuristics/gwo/` · **Tier 1** · **Effort S** · **Class** `GreyWolfOptimizer extends IMetaheuristic`

**What it is.** Mirjalili, Mirjalili & Lewis (2014). The three best individuals (α, β, δ) guide every other wolf towards their mean position with random coefficients whose range shrinks linearly — a parameter-light centroid-attraction algorithm (23k citations). Its search bias towards the domain centre is well documented (Ma et al. 2023), so it must be tested on shifted benchmarks.

**References:**

```json
[
  { "doi": "10.1016/j.advengsoft.2013.12.007", "role": "original",
    "title": "Grey Wolf Optimizer",
    "authors": ["Seyedali Mirjalili", "Seyed Mohammad Mirjalili", "Andrew Lewis"], "year": 2014,
    "venue": "Advances in Engineering Software 69, 46-61" },
  { "doi": "10.1016/j.swevo.2023.101248", "role": "related",
    "title": "Performance assessment and exhaustive listing of 500+ nature inspired metaheuristic algorithms",
    "authors": ["Zhongqiang Ma", "Guohua Wu", "Ponnuthurai Nagaratnam Suganthan", "Aijuan Song", "Qizhang Luo"], "year": 2023,
    "venue": "Swarm and Evolutionary Computation 77, 101248" }
]
```

**Algorithm:**

```text
for t = 1..iterations:
  a = aStart·(1 − (t − 1)/iterations)                    // 2 → 0 (linearly; aStart = 2)
  sort; X_α = best, X_β = second best, X_δ = third best
  for each wolf i (skip the three leaders):
     A1 = 2a·r1 − a; C1 = 2·r2;   X1 = X_α − A1·|C1·X_α − X_i|        (coordinate-wise r1, r2 ∈ [0, 1])
     A2 = 2a·r1' − a; C2 = 2·r2'; X2 = X_β − A2·|C2·X_β − X_i|
     A3 = 2a·r1'' − a; C3 = 2·r2''; X3 = X_δ − A3·|C3·X_δ − X_i|
     X_i = clamp((X1 + X2 + X3)/3); evaluate
```

**Parameters** (`group: "algorithm"`; `population` default 30, min 3):

```json
[
  { "name": "aStart", "type": "float", "default": 2, "min": 0.5, "max": 4, "step": 0.1, "group": "algorithm",
    "label": { "en": "Initial coefficient (a)", "es": "Coeficiente inicial (a)" },
    "description": { "en": "Value from which the coefficient a decreases linearly to 0; it sets the exploration strength.",
                     "es": "Valor desde el cual el coeficiente a disminuye linealmente hasta 0; fija la fuerza de exploración." } }
]
```

**`meta.json`:**

```json
{
  "id": "gwo",
  "version": "1.0.0",
  "category": "metaheuristic",
  "subcategory": "swarm-intelligence",
  "domain": "real",
  "shortName": "GWO",
  "name": { "en": "Grey Wolf Optimizer (GWO)", "es": "Optimizador del Lobo Gris (GWO)" },
  "description": {
    "en": "Swarm intelligence metaheuristic inspired by the leadership hierarchy of grey wolf packs: the three best solutions (alpha, beta, delta) guide every candidate towards their average position with random coefficients that shrink over the run.",
    "es": "Metaheurística de inteligencia de enjambre inspirada en la jerarquía de liderazgo de las manadas de lobos grises: las tres mejores soluciones (alfa, beta, delta) guían a cada candidato hacia su posición promedio con coeficientes aleatorios que se reducen durante la ejecución."
  },
  "author": "Erick Merino",
  "tags": ["population", "real", "swarm", "continuous", "nature-inspired"],
  "supportsYielded": true,
  "hasLeap": false
}
```

**Implementation notes.** Population ≥ 3; `|A| > 1` (early iterations) pushes some wolves away from the leaders (exploration), `|A| < 1` pulls them in (exploitation). Evaluate exactly `N − 3` new wolves per iteration (leaders keep their fitness).

**Acceptance tests.** determinism · 51 frames · sphere 10-D, 100 iterations, seed 42: best ≤ 1e-10 (pin) · **shifted** sphere (Section 8.1, shift 0.3·width): best ≤ 1e-6 (detects centre bias) · `population: 2` throws.

---

### 6.11 `woa` — Whale Optimization Algorithm

**Path:** `src/plugins/metaheuristics/woa/` · **Tier 1** · **Effort S** · **Class** `WhaleOptimizer extends IMetaheuristic`

**What it is.** Mirjalili & Lewis (2016): whales either encircle the best solution ("prey") or swim along a shrinking logarithmic spiral around it; when |A| ≥ 1 they move towards a random whale instead (exploration). 16.5k citations; the spiral path is very expressive in the 2D visualiser.

**References:**

```json
[
  { "doi": "10.1016/j.advengsoft.2016.01.008", "role": "original",
    "title": "The Whale Optimization Algorithm",
    "authors": ["Seyedali Mirjalili", "Andrew Lewis"], "year": 2016,
    "venue": "Advances in Engineering Software 95, 51-67" },
  { "doi": "10.1016/j.swevo.2023.101248", "role": "related",
    "title": "Performance assessment and exhaustive listing of 500+ nature inspired metaheuristic algorithms",
    "authors": ["Zhongqiang Ma", "Guohua Wu", "Ponnuthurai Nagaratnam Suganthan", "Aijuan Song", "Qizhang Luo"], "year": 2023,
    "venue": "Swarm and Evolutionary Computation 77, 101248" }
]
```

**Algorithm:**

```text
for t = 1..iterations:
  a = aStart·(1 − (t − 1)/iterations)                    // 2 → 0
  X* = best whale
  for each whale i:
     r = rand; A = 2a·r − a; C = 2·rand; p = rand; l = U(−1, 1)
     if p < 0.5:
         if |A| < 1:  D = |C·X* − X_i|;          X_i = X* − A·D                     // encircling (exploitation)
         else:        X_rand = random whale;     D = |C·X_rand − X_i|;  X_i = X_rand − A·D   // search (exploration)
     else:            D' = |X* − X_i|;           X_i = D'·e^{b·l}·cos(2π l) + X*    // spiral bubble-net (b = spiralB)
     clamp; evaluate
```

**Parameters** (`group: "algorithm"`; `population` default 30, min 2):

```json
[
  { "name": "aStart", "type": "float", "default": 2, "min": 0.5, "max": 4, "step": 0.1, "group": "algorithm",
    "label": { "en": "Initial coefficient (a)", "es": "Coeficiente inicial (a)" },
    "description": { "en": "Value from which the coefficient a decreases linearly to 0; |A| < 1 exploits the best solution and |A| ≥ 1 explores.",
                     "es": "Valor desde el cual el coeficiente a disminuye linealmente hasta 0; |A| < 1 explota la mejor solución y |A| ≥ 1 explora." } },
  { "name": "spiralB", "type": "float", "default": 1, "min": 0.1, "max": 5, "step": 0.1, "group": "algorithm",
    "label": { "en": "Spiral constant (b)", "es": "Constante de la espiral (b)" },
    "description": { "en": "Shape of the logarithmic spiral used by the bubble-net attacking method.",
                     "es": "Forma de la espiral logarítmica usada por el método de ataque de red de burbujas." } }
]
```

**`meta.json`:**

```json
{
  "id": "woa",
  "version": "1.0.0",
  "category": "metaheuristic",
  "subcategory": "swarm-intelligence",
  "domain": "real",
  "shortName": "WOA",
  "name": { "en": "Whale Optimization Algorithm (WOA)", "es": "Algoritmo de Optimización de la Ballena (WOA)" },
  "description": {
    "en": "Nature-inspired metaheuristic that mimics the bubble-net hunting of humpback whales: candidates encircle the best solution, follow a shrinking logarithmic spiral around it, or move towards a random whale to explore.",
    "es": "Metaheurística bioinspirada que imita la caza con red de burbujas de las ballenas jorobadas: los candidatos rodean la mejor solución, siguen una espiral logarítmica que se contrae alrededor de ella o se mueven hacia una ballena aleatoria para explorar."
  },
  "author": "Erick Merino",
  "tags": ["population", "real", "swarm", "continuous", "nature-inspired"],
  "supportsYielded": true,
  "hasLeap": false
}
```

**Implementation notes.** The best whale is not re-evaluated (skip index of X* or keep its old fitness) so that each iteration costs ≤ N evaluations.

**Acceptance tests.** determinism · 51 frames · sphere 10-D ≤ 1e-10 (pin) · shifted sphere (shift 0.3·width) ≤ 1e-6 · `rastrigrin` 10-D with 100 iterations: final best below the initial best by ≥ 80 % (non-blocking).

---

### 6.12 `sa` — Simulated Annealing (multi-chain)

**Path:** `src/plugins/metaheuristics/sa/` · **Tier 1** · **Effort M** · **Class** `SimulatedAnnealing extends IMetaheuristic`

**What it is.** Kirkpatrick, Gelatt & Vecchi's annealing (54.6k citations, independently proposed by Černý): a random walk that accepts worsening moves with probability `e^{−Δ/T}` while a temperature schedule cools down. ANMetaL's version runs `population` **independent chains** (so the trajectory tab shows several annealing walkers), estimates the initial temperature from the data so that ~80 % of uphill moves are accepted at the start, and supports geometric cooling.

**References:**

```json
[
  { "doi": "10.1126/science.220.4598.671", "role": "original",
    "title": "Optimization by Simulated Annealing",
    "authors": ["S. Kirkpatrick", "C. D. Gelatt", "M. P. Vecchi"], "year": 1983,
    "venue": "Science 220(4598), 671-680" },
  { "doi": "10.1007/BF00940812", "role": "original",
    "title": "Thermodynamical approach to the traveling salesman problem: An efficient simulation algorithm",
    "authors": ["V. Černý"], "year": 1985,
    "venue": "Journal of Optimization Theory and Applications 45(1), 41-51" },
  { "doi": "10.1088/0305-4470/31/41/011", "role": "related",
    "title": "A comparison of simulated annealing cooling strategies",
    "authors": ["Yaghout Nourani", "Bjarne Andresen"], "year": 1998,
    "venue": "Journal of Physics A: Mathematical and General 31(41), 8373-8381" },
  { "doi": "10.1016/0895-7177(93)90204-C", "role": "related",
    "title": "Simulated annealing: Practice versus theory",
    "authors": ["Lester Ingber"], "year": 1993,
    "venue": "Mathematical and Computer Modelling 18(11), 29-57" }
]
```

**Algorithm:**

```text
state: `population` chains { (x_c, f_c, best_c) }, x_c uniform random; T = T0
T0 = initialTemperature if > 0, else: sample 20 random pairs (x, x') → mean |Δf| → T0 = −mean|Δf| / ln(initialAcceptance)
for t = 1..iterations:
  for each chain c: for k = 1..stepsPerTemperature:
     σ = max(stepSize·width·(T/T0), 1e-4·width)                       // proposal shrinks as T decreases
     x' = case neighborhood of gaussian: x + σ·N(0, I)  |  uniform: x + U(−σ, σ)^n  |  coordinate: x_j ± σ on one random j
     if x' ∉ [lo, hi]^n: reject (do not evaluate, count the step)      // REJECT
     f' = evaluate(x');  Δ = toMax ? f_c − f' : f' − f_c                // Δ > 0 = worsening
     if Δ ≤ 0 or rand < exp(−Δ/T): x_c ← x', f_c ← f'                  // Metropolis acceptance
     update chain best and global best
  T = max(T·coolingRate, finalTemperature)                              // geometric schedule
frame t shows the current position of every chain (points.length = population)
```

**Parameters** (`group: "algorithm"`; `population` default 30, min 1, description "Number of independent annealing chains"):

```json
[
  { "name": "coolingRate", "type": "float", "default": 0.95, "min": 0.8, "max": 0.999, "step": 0.001, "group": "algorithm",
    "label": { "en": "Cooling rate (α)", "es": "Tasa de enfriamiento (α)" },
    "description": { "en": "Temperature multiplier applied after every iteration (geometric cooling). Values close to 1 cool slowly.",
                     "es": "Multiplicador de temperatura aplicado después de cada iteración (enfriamiento geométrico). Valores cercanos a 1 enfrían lentamente." } },
  { "name": "stepSize", "type": "float", "default": 0.1, "min": 0.001, "max": 1, "step": 0.01, "group": "algorithm",
    "label": { "en": "Step size", "es": "Tamaño de paso" },
    "description": { "en": "Standard deviation (or half-width) of the proposal at the initial temperature as a fraction of the domain width; it decreases with the temperature.",
                     "es": "Desviación estándar (o semiancho) de la propuesta a la temperatura inicial como fracción del ancho del dominio; disminuye con la temperatura." } },
  { "name": "stepsPerTemperature", "type": "integer", "default": 10, "min": 1, "max": 100, "step": 1, "group": "algorithm",
    "label": { "en": "Steps per temperature", "es": "Pasos por temperatura" },
    "description": { "en": "Markov-chain moves performed by every chain before the temperature is reduced (evaluations per chain and iteration).",
                     "es": "Movimientos de la cadena de Markov que realiza cada cadena antes de reducir la temperatura (evaluaciones por cadena e iteración)." } },
  { "name": "initialTemperature", "type": "float", "default": 0, "min": 0, "step": 0.001, "group": "algorithm",
    "label": { "en": "Initial temperature", "es": "Temperatura inicial" },
    "description": { "en": "Starting temperature. 0 = estimated from the problem so that about initialAcceptance of the uphill moves are accepted.",
                     "es": "Temperatura de partida. 0 = se estima del problema para que se acepte cerca de initialAcceptance de los movimientos en subida." } },
  { "name": "initialAcceptance", "type": "float", "default": 0.8, "min": 0.1, "max": 0.99, "step": 0.01, "group": "algorithm",
    "label": { "en": "Initial acceptance", "es": "Aceptación inicial" },
    "description": { "en": "Target probability of accepting an average uphill move at the initial temperature (used when initialTemperature is 0).",
                     "es": "Probabilidad objetivo de aceptar un movimiento medio en subida a la temperatura inicial (se usa cuando initialTemperature es 0)." } },
  { "name": "finalTemperature", "type": "float", "default": 1e-6, "min": 0, "step": 0.000001, "group": "algorithm",
    "label": { "en": "Final temperature", "es": "Temperatura final" },
    "description": { "en": "Lower bound of the temperature.",
                     "es": "Límite inferior de la temperatura." } },
  { "name": "neighborhood", "type": "string", "default": "gaussian", "group": "algorithm",
    "label": { "en": "Neighborhood", "es": "Vecindario" },
    "description": { "en": "gaussian = all coordinates perturbed normally; uniform = all coordinates perturbed uniformly; coordinate = a single random coordinate.",
                     "es": "gaussian = todas las coordenadas perturbadas con distribución normal; uniform = todas las coordenadas perturbadas uniformemente; coordinate = una sola coordenada aleatoria." } }
]
```

**`meta.json`:**

```json
{
  "id": "sa",
  "version": "1.0.0",
  "category": "metaheuristic",
  "subcategory": "trajectory",
  "domain": "real",
  "shortName": "SA",
  "name": { "en": "Simulated Annealing (multi-chain)", "es": "Recocido Simulado (múltiples cadenas)" },
  "description": {
    "en": "Stochastic trajectory method that accepts worsening moves with probability exp(-Δ/T) while the temperature decreases geometrically; several independent chains are annealed in parallel and the best solution is kept.",
    "es": "Método trayectorial estocástico que acepta movimientos que empeoran con probabilidad exp(-Δ/T) mientras la temperatura disminuye geométricamente; se recocen varias cadenas independientes en paralelo y se conserva la mejor solución."
  },
  "author": "Erick Merino",
  "tags": ["trajectory", "single-solution", "real", "continuous", "local-search", "classic"],
  "supportsYielded": true,
  "hasLeap": false
}
```

**Implementation notes.**
- Evaluations per iteration = `population × stepsPerTemperature` (minus rejected proposals).
- The auto-estimated `T0` uses 20 random pairs; with `verbose`, log `T0`.
- `Δ = 0` accepts (random walk on plateaus). Guard `exp(−Δ/T)` against `T = 0`.
- A categorical sibling (`sa-categorical`, Section 7.26) shares this structure; implement the acceptance loop in a small shared helper if both exist.

**Acceptance tests.** determinism · 51 frames, `points.length === population` · sphere 10-D, population 5, 200 iterations, steps 10, seed 42: best ≤ 1e-6 (pin) · on `eggholder` (2-D, Section 8.1) with 500 iterations SA finds a point within 1 % of −959.64 in ≥ 7 of 10 seeds (non-blocking) · with `initialAcceptance = 0.8` and `verbose`, the measured acceptance ratio of uphill moves in the first iteration is in [0.5, 0.95].

---

### 6.13 `acs` — Ant Colony System for permutation problems

**Path:** `src/plugins/metaheuristics/acs/` · **Tier 1** · **Effort L** · **Class** `AntColonySystem extends IMetaheuristic`

**What it is.** Ant Colony Optimization (Dorigo et al.) in its three classical formulations — Ant System (1996), Ant Colony System (1997) and MAX–MIN Ant System (2000) — for problems whose solutions are permutations with a cost that decomposes over adjacent assignments (TSP, asymmetric TSP, QAP-like). The existing `aco` plugin discretises continuous variables; this one works on the combinatorial structure through the `distances` hint of Section 5.5.

**References:**

```json
[
  { "doi": "10.1109/4235.585892", "role": "original",
    "title": "Ant colony system: a cooperative learning approach to the traveling salesman problem",
    "authors": ["M. Dorigo", "L. M. Gambardella"], "year": 1997,
    "venue": "IEEE Transactions on Evolutionary Computation 1(1), 53-66" },
  { "doi": "10.1109/3477.484436", "role": "alternative",
    "title": "Ant system: optimization by a colony of cooperating agents",
    "authors": ["M. Dorigo", "V. Maniezzo", "A. Colorni"], "year": 1996,
    "venue": "IEEE Transactions on Systems, Man, and Cybernetics, Part B (Cybernetics) 26(1), 29-41" },
  { "doi": "10.1016/S0167-739X(00)00043-1", "role": "alternative",
    "title": "MAX–MIN ant system",
    "authors": ["Thomas Stützle", "Holger H. Hoos"], "year": 2000,
    "venue": "Future Generation Computer Systems 16(8), 889-914" },
  { "doi": "10.7551/mitpress/1290.001.0001", "role": "related",
    "title": "Ant Colony Optimization",
    "authors": ["Marco Dorigo", "Thomas Stützle"], "year": 2004,
    "venue": "The MIT Press" },
  { "doi": "10.1016/j.tcs.2005.05.020", "role": "related",
    "title": "Ant colony optimization theory: A survey",
    "authors": ["Marco Dorigo", "Christian Blum"], "year": 2005,
    "venue": "Theoretical Computer Science 344(2-3), 243-278" }
]
```

**Algorithm:**

```text
requires: permutation problem with problem.distances (n × n; d_ij = cost of placing j right after i)
initialisation:
  L_nn = length of a nearest-neighbour tour (start at a random city, always go to the closest unvisited one)
  ACS:  τ0 = 1/(n·L_nn);  τ_ij = τ0 for all i, j
  MMAS: τ_max = 1/(evaporationRate·L_nn); τ_min = τ_max/(2n);  τ_ij = τ_max
  AS:   τ_ij = small constant (e.g. 1e-6) for all i, j;  η_ij = 1/d_ij  (d = 0 → η = ∞ handled as mandatory choice)
for t = 1..iterations:
  for each ant m = 1..M (M = population):
     current = random city; tour = [current]; unvisited = rest
     while unvisited ≠ ∅:
        for j in unvisited: v_j = τ_{current,j}^alpha · η_{current,j}^beta
        j = (variant = acs and rand ≤ q0) ? argmax_j v_j : weightedRandom(v)
        if variant = acs: τ_{current,j} = (1 − localEvaporation)·τ_{current,j} + localEvaporation·τ0    // local update
        tour.push(j); unvisited.remove(j); current = j
     f_m = evaluate(tour)                        // the PROBLEM decides the cost (closed tour, QAP objective, …)
  pheromone update:
     ACS:  evaporation on all pairs τ ← (1 − ρ)·τ; deposit only on the edges of the best tour:
           τ_ij += ρ / L_best   for consecutive pairs (i, j) of the best-so-far tour
     AS:   τ ← (1 − ρ)·τ on all pairs; τ_ij += Σ_m deposit / L_m  for the edges of every ant's tour
     MMAS: τ ← (1 − ρ)·τ; deposit by the iteration-best or the global-best ant (alternate); clamp τ to [τ_min, τ_max]
  frames: points = the M tours of this iteration
```

**Parameters** (`group: "algorithm"`; `population` default 30, min 2, description "Number of ants constructed per iteration"):

```json
[
  { "name": "variant", "type": "string", "default": "acs", "group": "algorithm",
    "label": { "en": "Variant", "es": "Variante" },
    "description": { "en": "acs = Ant Colony System (pseudo-random proportional rule, local pheromone update); as = Ant System; mmas = MAX–MIN Ant System.",
                     "es": "acs = Ant Colony System (regla pseudoaleatoria proporcional, actualización local de feromonas); as = Ant System; mmas = MAX–MIN Ant System." } },
  { "name": "alpha", "type": "float", "default": 1, "min": 0, "max": 5, "step": 0.1, "group": "algorithm",
    "label": { "en": "Pheromone exponent (alpha)", "es": "Exponente de feromona (alfa)" },
    "description": { "en": "Weight of the pheromone trail in the transition probability.",
                     "es": "Peso del rastro de feromona en la probabilidad de transición." } },
  { "name": "beta", "type": "float", "default": 2, "min": 0, "max": 6, "step": 0.1, "group": "algorithm",
    "label": { "en": "Heuristic exponent (beta)", "es": "Exponente heurístico (beta)" },
    "description": { "en": "Weight of the heuristic desirability 1/distance in the transition probability.",
                     "es": "Peso de la conveniencia heurística 1/distancia en la probabilidad de transición." } },
  { "name": "evaporationRate", "type": "float", "default": 0.5, "min": 0.01, "max": 0.99, "step": 0.01, "group": "algorithm",
    "label": { "en": "Evaporation rate (ρ)", "es": "Tasa de evaporación (ρ)" },
    "description": { "en": "Fraction of pheromone removed from every pair before the global deposit.",
                     "es": "Fracción de feromona eliminada de cada par antes del depósito global." } },
  { "name": "localEvaporation", "type": "float", "default": 0.1, "min": 0, "max": 1, "step": 0.01, "group": "algorithm",
    "label": { "en": "Local evaporation (ξ)", "es": "Evaporación local (ξ)" },
    "description": { "en": "ACS only: pheromone decay applied to the edges an ant traverses while building its tour.",
                     "es": "Solo ACS: decaimiento de feromona aplicado a las aristas que una hormiga recorre al construir su recorrido." } },
  { "name": "q0", "type": "float", "default": 0.9, "min": 0, "max": 1, "step": 0.01, "group": "algorithm",
    "label": { "en": "Greedy probability (q0)", "es": "Probabilidad greedy (q0)" },
    "description": { "en": "ACS only: probability of choosing the best candidate deterministically instead of sampling.",
                     "es": "Solo ACS: probabilidad de elegir el mejor candidato de forma determinista en lugar de muestrear." } },
  { "name": "deposit", "type": "float", "default": 1, "min": 0.01, "max": 100, "step": 0.1, "group": "algorithm",
    "label": { "en": "Pheromone deposit (Q)", "es": "Depósito de feromona (Q)" },
    "description": { "en": "Ant System only: numerator of the deposit Q / tour length.",
                     "es": "Solo Ant System: numerador del depósito Q / longitud del recorrido." } }
]
```

**`meta.json`:**

```json
{
  "id": "acs",
  "version": "1.0.0",
  "category": "metaheuristic",
  "subcategory": "swarm-intelligence",
  "domain": "categorical",
  "shortName": "ACS",
  "name": { "en": "Ant Colony System (permutation problems)", "es": "Sistema de Colonia de Hormigas (problemas de permutación)" },
  "description": {
    "en": "Ant colony optimization for permutation-encoded problems: ants build tours following pheromone trails and a distance heuristic; pheromones evaporate and are reinforced on the best tours. Implements the Ant System, Ant Colony System and MAX–MIN Ant System variants.",
    "es": "Optimización por colonia de hormigas para problemas codificados como permutaciones: las hormigas construyen recorridos siguiendo rastros de feromona y una heurística de distancia; las feromonas se evaporan y se refuerzan en los mejores recorridos. Implementa las variantes Ant System, Ant Colony System y MAX–MIN Ant System."
  },
  "author": "Erick Merino",
  "tags": ["population", "categorical", "discrete", "permutation", "swarm", "classic"],
  "supportsYielded": true,
  "hasLeap": false
}
```

**Implementation notes.**
- The constructor throws when `isPermutationProblem(problem)` is false or `problem.distances` is missing (`"acs requires a permutation problem with a distances matrix"`). Gold standards expose `distances` (Section 8.2).
- The plugin never computes the tour length itself; it calls `evaluate(tour)` so that asymmetric, open and QAP-style costs work. `L_nn` and `τ0` only need the matrix for the heuristic.
- Complexity per iteration: M·n² candidate evaluations of `v_j` (no objective calls) + M objective calls. Memoise `η_ij`.
- Memory: one `Float64Array(n·n)` for τ.

**Acceptance tests.** throws on `knapsack-categorical` and on a permutation problem without distances · every frame point is a valid tour · on the seeded 30-city Euclidean TSP (Section 8.2, seed 0), ACS with 30 ants reaches a tour ≤ 8 % longer than the 2-opt-improved nearest-neighbour tour within 100 iterations (pin the value) · MMAS keeps τ within [τ_min, τ_max] at all times.

---

### 6.14 `random-search` — Random search

**Path:** `src/plugins/metaheuristics/random-search/` · **Tier 1** · **Effort S** · **Class** `RandomSearch extends IMetaheuristic`

**What it is.** Blind uniform sampling: the null model of optimisation (Brooks 1958). It costs 30 lines and gives three things: a floor that every other plugin must beat, a quick check that a new gold standard is wired correctly, and a visual reference of the search box in the 2D tab.

**References:**

```json
[
  { "doi": "10.1287/opre.6.2.244", "role": "original",
    "title": "A Discussion of Random Methods for Seeking Maxima",
    "authors": ["Samuel H. Brooks"], "year": 1958,
    "venue": "Operations Research 6(2), 244-251" }
]
```

**Algorithm:**

```text
state: best = null
for t = 1..iterations:
  S = { N uniform random points in [lo, hi]^n }, evaluated
  best = better of (best, best of S)
  frame t shows S
```

**Parameters:** none beyond the common block (`population` default 30, min 1, description "Number of random points sampled per iteration").

**`meta.json`:**

```json
{
  "id": "random-search",
  "version": "1.0.0",
  "category": "metaheuristic",
  "subcategory": "baseline",
  "domain": "real",
  "shortName": "RandSearch",
  "name": { "en": "Random Search (blind)", "es": "Búsqueda Aleatoria (a ciegas)" },
  "description": {
    "en": "Uniform random sampling used as the baseline that every other metaheuristic must beat.",
    "es": "Muestreo aleatorio uniforme usado como línea base que toda otra metaheurística debe superar."
  },
  "author": "Erick Merino",
  "tags": ["population", "real", "continuous", "baseline", "classic"],
  "supportsYielded": true,
  "hasLeap": false
}
```

**Implementation notes.** `points` of frame t are the N fresh samples of that iteration (not the best-so-far population); the historical best is only in `bestFitness`/`bestBinPoint`. It works unchanged on categorical problems if the constructor samples from `categorics` — optional extension.

**Acceptance tests.** determinism · 51 frames · N evaluations per iteration exactly (count via a spy objective function) · on sphere 10-D the best after 100·N evaluations is worse than `de` after the same budget (sanity of the comparison harness).

---

## 7. Tier 2 compact cards

Same structure as Section 6 but shorter: one JSON block with the `references` array, the update rule, a parameter table (name · type · default · range, step · meaning) and notes with the acceptance criterion. Everything else (frame contract, common block, skeleton, boundary keys) is defined in Section 5. `shortName` is given in the title line.

---

### 7.1 `pso-cf` — Constriction-factor PSO (`PSO-CF`)

**What.** Clerc & Kennedy's analysis of PSO stability yields the constriction factor χ: with φ = c1 + c2 = 4.1 and χ = 0.729 the swarm converges without clamping the velocity. Subclass of `PSOMH_Real` (velocity multiplied by χ, no inertia weight).

```json
[
  { "doi": "10.1109/4235.985692", "role": "original", "title": "The particle swarm - explosion, stability, and convergence in a multidimensional complex space",
    "authors": ["M. Clerc", "J. Kennedy"], "year": 2002, "venue": "IEEE Transactions on Evolutionary Computation 6(1), 58-73" },
  { "doi": "10.1109/SIS.2007.368035", "role": "related", "title": "Defining a Standard for Particle Swarm Optimization",
    "authors": ["Daniel Bratton", "James Kennedy"], "year": 2007, "venue": "2007 IEEE Swarm Intelligence Symposium, 120-127" }
]
```

```text
v_ij ← χ·(v_ij + c1·r1·(pbest_ij − x_ij) + c2·r2·(gbest_j − x_ij));  x_i = wrap(x_i + v_i)
χ = 2k / |2 − φ − √(φ² − 4φ)|  with k = 1, φ = c1 + c2 (> 4)   →  χ = 0.72984 for c1 = c2 = 1.49445
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `c1` | float | 1.49445 | 0–4, 0.01 | cognitive coefficient |
| `c2` | float | 1.49445 | 0–4, 0.01 | social coefficient |
| `vMax` | float | 0 | 0–10, 0.1 | velocity clamp as a multiple of the domain width per step; 0 = off |

**Notes.** If `c1 + c2 ≤ 4` use χ = 1 (plain PSO). Test: sphere 10-D, 100 iterations, seed 42 → best ≤ 1e-10; same RNG consumption as `pso` is *not* required.

---

### 7.2 `bbpso` — Bare-bones PSO (`BBPSO`)

**What.** Kennedy's velocity-free PSO: each coordinate is resampled from a normal distribution centred midway between the personal and the global best, with standard deviation equal to their distance. No coefficients to tune.

```json
[
  { "doi": "10.1109/SIS.2003.1202251", "role": "original", "title": "Bare bones particle swarms",
    "authors": ["J. Kennedy"], "year": 2003, "venue": "Proceedings of the 2003 IEEE Swarm Intelligence Symposium (SIS'03), 80-87" },
  { "doi": "10.1007/s11721-007-0002-0", "role": "related", "title": "Particle swarm optimization: An overview",
    "authors": ["Riccardo Poli", "James Kennedy", "Tim Blackwell"], "year": 2007, "venue": "Swarm Intelligence 1(1), 33-57" }
]
```

```text
x_ij ~ N( (pbest_ij + gbest_j)/2 , |pbest_ij − gbest_j| )      per coordinate and particle; clamp; evaluate
with probability jumpProbability: x_ij ~ U(lo, hi) instead      (exploration jump, optional)
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `jumpProbability` | float | 0 | 0–1, 0.05 | probability that a coordinate is redrawn uniformly |

**Notes.** When personal and global bests coincide the standard deviation is 0 → the swarm freezes; the jump parameter prevents it. Test: sphere 10-D, 200 iterations → best ≤ 1e-8 with `jumpProbability = 0.01`.

---

### 7.3 `qpso` — Quantum-behaved PSO (`QPSO`)

**What.** Sun, Feng & Xu replace the trajectory with a double-exponential position distribution around an attractor built from the personal best, the global best and the swarm mean ("mbest"); the contraction–expansion coefficient β controls the balance.

```json
[
  { "doi": "10.1109/CEC.2004.1330875", "role": "original", "title": "Particle swarm optimization with particles having quantum behavior",
    "authors": ["Jun Sun", "Bin Feng", "Wenbo Xu"], "year": 2004, "venue": "Proceedings of the 2004 Congress on Evolutionary Computation (CEC2004), vol. 1, 325-331" },
  { "doi": "10.1162/EVCO_a_00049", "role": "source", "title": "Quantum-Behaved Particle Swarm Optimization: Analysis of Individual Particle Behavior and Parameter Selection",
    "authors": ["Jun Sun", "Wei Fang", "Xiaojun Wu", "Vasile Palade", "Wenbo Xu"], "year": 2012, "venue": "Evolutionary Computation 20(3), 349-393" }
]
```

```text
mbest = (1/N)·Σ_i pbest_i
for each particle i, coordinate j:
   φ = rand;  p_ij = φ·pbest_ij + (1 − φ)·gbest_j;   u = rand
   x_ij = p_ij ± β·|mbest_j − x_ij|·ln(1/u)        (sign chosen with probability 0.5)
β decreases linearly from betaStart to betaEnd over the run; clamp; evaluate
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `betaStart` | float | 1.0 | 0.1–2, 0.01 | contraction–expansion coefficient at iteration 1 |
| `betaEnd` | float | 0.5 | 0.1–2, 0.01 | coefficient at the last iteration |

**Notes.** Subclass of `PSOMH_Real` to reuse `SolutionParticle.bestPoint`; no velocity. Test: sphere 10-D → best ≤ 1e-10 in 200 iterations.

---

### 7.4 `clpso` — Comprehensive Learning PSO (`CLPSO`)

**What.** Liang, Qin, Suganthan & Baskar let every coordinate of a particle learn from an "exemplar" (its own or another particle's personal best), which keeps diversity on multimodal landscapes (4k citations, strong on CEC multimodal suites).

```json
[
  { "doi": "10.1109/TEVC.2005.857610", "role": "original", "title": "Comprehensive learning particle swarm optimizer for global optimization of multimodal functions",
    "authors": ["J. J. Liang", "A. K. Qin", "P. N. Suganthan", "S. Baskar"], "year": 2006, "venue": "IEEE Transactions on Evolutionary Computation 10(3), 281-295" }
]
```

```text
exemplar selection for particle i, coordinate j: with probability Pc ∈ [Pmin, Pmax] take f_i(j) = random particle ≠ i, else f_i(j) = i
v_ij = w·v_ij + c·rand·(pbest_{f_i(j), j} − x_ij);   x_i = wrap(x_i + v_i)
w decreases linearly 0.9 → 0.4; c = 1.49445 (constant); no gbest term
if particle i has not improved for `refreshingGap` generations: reselect its exemplars
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `learningProbMin` | float | 0.05 | 0–0.5, 0.01 | lower bound of the per-particle learning probability |
| `learningProbMax` | float | 0.5 | 0–1, 0.01 | upper bound of the per-particle learning probability |
| `refreshingGap` | integer | 7 | 1–50, 1 | non-improving generations before reselecting exemplars |
| `omegaStart` | float | 0.9 | 0–1, 0.01 | initial inertia weight |
| `omegaEnd` | float | 0.4 | 0–1, 0.01 | final inertia weight |
| `c` | float | 1.49445 | 0–4, 0.01 | acceleration coefficient |

**Notes.** Needs `population ≥ 2`. Test: `rastrigrin` 10-D, 300 iterations: median best over 10 seeds better than `pso` (non-blocking).

---

### 7.5 `salp` — Salp Swarm Algorithm (`SSA`)

**What.** Mirjalili et al. (2017): a chain of salps whose leader follows the food (best solution) with a range shrinking as `2e^{−(4t/T)²}` and whose followers average their position with the one in front.

```json
[
  { "doi": "10.1016/j.advengsoft.2017.07.002", "role": "original", "title": "Salp Swarm Algorithm: A bio-inspired optimizer for engineering design problems",
    "authors": ["Seyedali Mirjalili", "Amir H. Gandomi", "Seyedeh Zahra Mirjalili", "Shahrzad Saremi", "Hossam Faris", "Seyed Mohammad Mirjalili"], "year": 2017,
    "venue": "Advances in Engineering Software 114, 163-191" }
]
```

```text
c1 = 2·exp( −(4·t/T)² );  F = best salp
leader (i = 1):  x_j = F_j + (c2 < c3 ? +1 : −1)·( (hi_j − lo_j)·c1 + lo_j )        c2, c3 ~ U(0, 1)
followers (i > 1):  x_j^i = (x_j^i + x_j^{i−1})/2
clamp; evaluate
```

**Parameters:** none besides the common block (`population` min 2). **Notes.** Test on shifted sphere: centre bias is strong (the leader oscillates around F ± c1·width).

---

### 7.6 `sca` — Sine Cosine Algorithm (`SCA`)

**What.** Mirjalili (2016): metaphor-free update — each candidate oscillates towards or away from the best solution with sine or cosine terms of decreasing amplitude r1 = a − t·a/T.

```json
[
  { "doi": "10.1016/j.knosys.2015.12.022", "role": "original", "title": "SCA: A Sine Cosine Algorithm for solving optimization problems",
    "authors": ["Seyedali Mirjalili"], "year": 2016, "venue": "Knowledge-Based Systems 96, 120-133" }
]
```

```text
r1 = a·(1 − t/T);  r2 ~ U(0, 2π);  r3 ~ U(0, 2);  r4 = rand
x_i = x_i + r1·sin(r2)·|r3·P − x_i|   if r4 < 0.5   else   x_i + r1·cos(r2)·|r3·P − x_i|      P = best; clamp; evaluate
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `a` | float | 2 | 0.5–4, 0.1 | initial oscillation amplitude |

**Notes.** `subcategory: "math-based"`; `population` min 1. Test: sphere 10-D → best ≤ 1e-6 in 200 iterations.

---

### 7.7 `hho` — Harris Hawks Optimization (`HHO`)

**What.** Heidari et al. (2019): the "escaping energy" of the prey E = 2E1(1 − t/T) selects between exploration and four exploitation regimes, including soft and hard besieges with Lévy-flights "progressive rapid dives" (7k citations).

```json
[
  { "doi": "10.1016/j.future.2019.02.028", "role": "original", "title": "Harris hawks optimization: Algorithm and applications",
    "authors": ["Ali Asghar Heidari", "Seyedali Mirjalili", "Hossam Faris", "Ibrahim Aljarah", "Majdi Mafarja", "Huiling Chen"], "year": 2019,
    "venue": "Future Generation Computer Systems 97, 849-872" },
  { "doi": "10.1103/PhysRevE.49.4677", "role": "related", "title": "Fast, accurate algorithm for numerical simulation of Lévy stable stochastic processes",
    "authors": ["Rosario Nunzio Mantegna"], "year": 1994, "venue": "Physical Review E 49(5), 4677-4683" }
]
```

```text
E0 = 2·rand − 1;  E = 2·E0·(1 − t/T);  r = rand;  X_rabbit = best;  X_m = population mean;  J = 2·rand − 1
if |E| ≥ 1 (exploration):   X_i = rand < 0.5 ?  X_rand − r1·|2·r2·X_rand − X_i|   :   (X_rabbit − X_m) − r1·(lo + r2·(hi − lo))
else if r ≥ 0.5 and |E| ≥ 0.5 (soft besiege):      ΔX = X_rabbit − X_i;        X_i = ΔX − E·|J·X_rabbit − X_i|
else if r ≥ 0.5 (hard besiege):                   ΔX = X_rabbit − X_i;        X_i = X_rabbit − E·|ΔX|
else if |E| ≥ 0.5 (soft besiege, rapid dives):     Y = X_rabbit − E·|J·X_rabbit − X_i|;  Z = Y + S·Levy(D)   (S = 1×D random vector)
else (hard besiege, rapid dives):                  Y = X_rabbit − E·|J·X_rabbit − X_m|;  Z = Y + S·Levy(D)
   accept Z only if f(Z) is better than f(X_i); clamp; evaluate
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `levyBeta` | float | 1.5 | 0.5–2, 0.1 | stability index of the Lévy flight used in the rapid dives |
| `levyScale` | float | 0.1 | 1e-3–1, 1e-3 | Lévy step as a fraction of the domain width |

**Notes.** Needs `levy.ts`. Test: sphere 10-D ≤ 1e-6 in 200 iterations; shifted sphere ≤ 1e-3.

---

### 7.8 `tlbo` — Teaching–Learning-Based Optimization (`TLBO`)

**What.** Rao, Savsani & Vakharia (2011): a two-phase, parameter-free population method — the "teacher" (best) pulls the class mean in the teacher phase; learners learn pairwise in the learner phase (5.7k citations, very popular in engineering design).

```json
[
  { "doi": "10.1016/j.cad.2010.12.015", "role": "original", "title": "Teaching–learning-based optimization: A novel method for constrained mechanical design and optimization problems",
    "authors": ["R. V. Rao", "V. J. Savsani", "D. P. Vakharia"], "year": 2011, "venue": "Computer-Aided Design 43(3), 303-315" }
]
```

```text
teacher phase: X_teacher = best; TF = round(1 + rand) ∈ {1, 2}; M = class mean
               X_new = X_i + r·(X_teacher − TF·M);  keep if better
learner phase: X_j = random learner ≠ i
               X_new = f(X_i) < f(X_j) ?  X_i + r·(X_i − X_j)   :   X_i + r·(X_j − X_i);  keep if better; clamp
```

**Parameters:** none besides the common block (`population` min 2). **Notes.** Evaluations per iteration: 2N. `subcategory: "human-based"`. Test: sphere 10-D ≤ 1e-8 in 200 iterations.

---

### 7.9 `fpa` — Flower Pollination Algorithm (`FPA`)

**What.** Yang (2012): global pollination = Lévy flight towards the best; local pollination = random local step between two individuals; a switch probability p (0.8) mixes them.

```json
[
  { "doi": "10.1007/978-3-642-32894-7_27", "role": "original", "title": "Flower Pollination Algorithm for Global Optimization",
    "authors": ["Xin-She Yang"], "year": 2012, "venue": "Unconventional Computation and Natural Computation (UCNC 2012), Lecture Notes in Computer Science 7445, 240-249" },
  { "doi": "10.1103/PhysRevE.49.4677", "role": "related", "title": "Fast, accurate algorithm for numerical simulation of Lévy stable stochastic processes",
    "authors": ["Rosario Nunzio Mantegna"], "year": 1994, "venue": "Physical Review E 49(5), 4677-4683" }
]
```

```text
if rand < switchProbability:  x_i = x_i + levyScale·L(levyBeta) ∘ (g* − x_i)        // global, L = Lévy step per coordinate
else:                          ε ~ U(0, 1);  x_i = x_i + ε·(x_j − x_k)  with j, k random flowers // local
clamp; evaluate
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `switchProbability` | float | 0.8 | 0.5–1, 0.05 | probability of global (Lévy) pollination |
| `levyScale` | float | 0.1 | 1e-3–1, 1e-3 | Lévy step as a fraction of the domain width |
| `levyBeta` | float | 1.5 | 0.5–2, 0.1 | Lévy stability index |

**Notes.** Share `levy.ts` with `cuckoo` (which uses β = 1.5, step 0.01). Test: sphere 10-D ≤ 1e-6 in 200 iterations.

---

### 7.10 `gsa` — Gravitational Search Algorithm (`GSA`)

**What.** Rashedi, Nezamabadi-pour & Saryazdi (2009): masses proportional to fitness, forces among the Kbest bodies with a gravitational constant decaying exponentially (8k citations).

```json
[
  { "doi": "10.1016/j.ins.2009.03.004", "role": "original", "title": "GSA: A Gravitational Search Algorithm",
    "authors": ["Esmat Rashedi", "Hossein Nezamabadi-pour", "Saeid Saryazdi"], "year": 2009, "venue": "Information Sciences 179(13), 2232-2248" },
  { "doi": "10.1007/s11047-009-9175-3", "role": "alternative", "title": "BGSA: binary gravitational search algorithm",
    "authors": ["Esmat Rashedi", "Hossein Nezamabadi-pour", "Saeid Saryazdi"], "year": 2010, "venue": "Natural Computing 9(3), 727-745" }
]
```

```text
best = best fitness, worst = worst fitness of the population
m_i = (f_i − worst)/(best − worst)   (toMax)  or  (worst − f_i)/(worst − best)   (minimisation);   M_i = m_i / Σ m_k
G = G0·exp(−alpha·t/T);   K = agents with the best K(t) masses, K(t) decreasing linearly from N to kbestFinal
for i ≠ j in K:  F_ij = rand·G·(M_i·M_j / (‖X_i − X_j‖ + ε))·(X_j − X_i)     // random per dimension
a_i = Σ_j F_ij / M_i;   v_i = rand·v_i + a_i;   X_i = X_i + v_i;  wrap or clamp; evaluate
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `g0` | float | 100 | 1–500, 1 | initial gravitational constant |
| `alpha` | float | 20 | 1–100, 1 | decay coefficient of G |
| `kbestFinal` | integer | 2 | 1–N, 1 | number of force-applying agents at the end |

**Notes.** O(N²·n) per iteration; `population` min 2; guard the division when `best === worst` (flat population). Test: sphere 10-D ≤ 1e-6 in 200 iterations.

---

### 7.11 `bbbc` — Big Bang–Big Crunch (`BBBC`)

**What.** Erol & Eksin (2006): "Big Crunch" contracts the population to its centre of mass (weighted by inverse fitness), "Big Bang" scatters new candidates around it with a normal distribution that narrows over the run.

```json
[
  { "doi": "10.1016/j.advengsoft.2005.04.005", "role": "original", "title": "A new optimization method: Big Bang–Big Crunch",
    "authors": ["Osman K. Erol", "Ibrahim Eksin"], "year": 2006, "venue": "Advances in Engineering Software 37(2), 106-111" }
]
```

```text
w_i = 1 / (f_i − f_min + ε)   (minimisation; use 1/(f_max − f_i + ε) when toMax)      // never negative or zero
x_c = Σ w_i·x_i / Σ w_i                                                             // centre of mass
for i = 1..N:  x_i = x_c + N(0, 1)·(hi − lo)/(2·k)  (+ optional chaos term: λ·U(0, 1)·(hi − lo)/k², λ = 1) ; clamp; evaluate
keep the best individual (elitism)
```

**Parameters:** none besides the common block (`population` min 2). **Notes.** ~50 lines. Test: sphere 10-D ≤ 1e-6 in 300 iterations (the contraction is slow).

---

### 7.12 `bbo` — Biogeography-Based Optimization (`BBO`)

**What.** Simon (2008): habitats with a suitability index (fitness); poor habitats *immigrate* features (coordinates) from good habitats chosen with probability proportional to their *emigration* rate; rare random "mutations" of features (4.6k citations).

```json
[
  { "doi": "10.1109/TEVC.2008.919004", "role": "original", "title": "Biogeography-Based Optimization",
    "authors": ["David Simon"], "year": 2008, "venue": "IEEE Transactions on Evolutionary Computation 12(6), 702-713" }
]
```

```text
rank habitats from worst (k = 1) to best (k = N):   λ_k = I·(1 − k/N)  (immigration),   μ_k = E·k/N  (emigration)
for each habitat i, each feature j:  if rand < pModify·λ_i:   choose an emigrant j' with probability ∝ μ_{j'} ;  x_ij ← x_{j'j}
mutation: with probability pMutate per feature: x_ij ~ U(lo, hi)
clamp; evaluate the modified habitats (unmodified ones keep their fitness); keep the eliteCount best
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `pModify` | float | 1 | 0–1, 0.05 | probability scale of the immigration step |
| `iMax` | float | 1 | 0–1, 0.05 | maximum immigration rate I |
| `eMax` | float | 1 | 0–1, 0.05 | maximum emigration rate E |
| `pMutate` | float | 0.005 | 0–0.1, 0.005 | per-feature mutation probability |
| `eliteCount` | integer | 2 | 0–N, 1 | habitats kept unchanged |

**Notes.** Test: sphere 10-D ≤ 1e-4 in 300 iterations (BBO converges slowly on smooth functions).

---

### 7.13 `cso` — Competitive Swarm Optimizer (`CSO`)

**What.** Cheng & Jin (2015): particles are paired, the loser of each pair moves towards the winner and towards the population mean, and only losers are re-evaluated — designed for large-scale problems (n = 100–2000), which makes it a natural candidate for the 502-dimensional trajectory tab.

```json
[
  { "doi": "10.1109/TCYB.2014.2322602", "role": "original", "title": "A Competitive Swarm Optimizer for Large Scale Optimization",
    "authors": ["Ran Cheng", "Yaochu Jin"], "year": 2015, "venue": "IEEE Transactions on Cybernetics 45(2), 191-204" }
]
```

```text
pair the particles randomly (shuffle indices); x̄ = population mean
for each pair (i, j):   winner w = better, loser l
   φ = U(−1, 1);   x_l = x_l + r1·(x_w − x_l) + φ·r2·(x̄ − x_l);   v_l = x_l − x_l_old
evaluate only the losers; v_winners unchanged; clamp
```

**Parameters:** none besides the common block (`population` min 4, even recommended). **Notes.** Evaluations per iteration: N/2. Test: sphere 50-D, population 50, 500 iterations → best ≤ 1e-3.

---

### 7.14 `emna` — Estimation of Multivariate Normal Algorithm (`EMNA`)

**What.** The multivariate EDA of Larrañaga & Lozano: estimate mean **and full covariance** of the selected set, sample the next population through a Cholesky factor. Pedagogical bridge between UMDA and CMA-ES (CMA-ES ≈ weighted EMNA + evolution paths).

```json
[
  { "doi": "10.1007/978-1-4615-1539-5", "role": "original", "title": "Estimation of Distribution Algorithms: A New Tool for Evolutionary Computation",
    "authors": ["Pedro Larrañaga", "Jose A. Lozano"], "year": 2002, "venue": "Kluwer Academic Publishers" },
  { "doi": "10.1023/A:1013500812258", "role": "related", "title": "A Survey of Optimization by Building and Using Probabilistic Models",
    "authors": ["Martin Pelikan", "David E. Goldberg", "Fernando G. Lobo"], "year": 2002, "venue": "Computational Optimization and Applications 21(1), 5-20" }
]
```

```text
S = best ⌈selectionRatio·N⌉;  μ = mean(S);  Σ = covariance(S) + regularization·I
L = cholesky(Σ);  sample x = clamp(μ + L·z), z ~ N(0, I);  evaluate
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `selectionRatio` | float | 0.5 | 0.1–0.9, 0.05 | truncation selection fraction |
| `eliteCount` | integer | 1 | 0–N, 1 | individuals copied unchanged |
| `regularization` | float | 1e-6 | 0–0.1, 1e-6 | ridge term added to the covariance diagonal |

**Notes.** Needs `population ≥ n + 2` for a non-singular covariance; fall back to `umda` behaviour (diagonal) when the population is too small and log a warning with `verbose`. Test: ellipsoid 10-D (Section 8.1) → best ≤ 1e-4 in 100 iterations with population 60.

---

### 7.15 `cem` — Cross-Entropy Method (`CEM`)

**What.** Rubinstein's method: sample N candidates, keep the best ρ fraction, update the Gaussian with smoothing α. One of the simplest model-based optimizers; widespread in robotics and reinforcement learning.

```json
[
  { "doi": "10.1016/S0377-2217(96)00385-2", "role": "original", "title": "Optimization of computer simulation models with rare events",
    "authors": ["Reuven Y. Rubinstein"], "year": 1997, "venue": "European Journal of Operational Research 99(1), 89-112" },
  { "doi": "10.1023/A:1010091220143", "role": "source", "title": "The Cross-Entropy Method for Combinatorial and Continuous Optimization",
    "authors": ["Reuven Rubinstein"], "year": 1999, "venue": "Methodology and Computing in Applied Probability 1(2), 127-190" },
  { "doi": "10.1007/978-1-4757-4321-0", "role": "related", "title": "The Cross-Entropy Method: A Unified Approach to Combinatorial Optimization, Monte-Carlo Simulation, and Machine Learning",
    "authors": ["Reuven Y. Rubinstein", "Dirk P. Kroese"], "year": 2004, "venue": "Springer (Information Science and Statistics)" }
]
```

```text
elite = best ⌈eliteRatio·N⌉ samples;  μ_e, σ_e = per-coordinate mean and standard deviation of the elite
μ ← smoothing·μ + (1 − smoothing)·μ_e;   σ ← smoothing·σ + (1 − smoothing)·σ_e;   σ = max(σ, varianceFloor·width)
sample N new points x = clamp(μ + σ ∘ N(0, 1)); evaluate
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `eliteRatio` | float | 0.1 | 0.02–0.5, 0.01 | fraction of best samples used for the update |
| `smoothing` | float | 0.7 | 0–1, 0.05 | weight of the previous distribution (0 = UMDA-like) |
| `varianceFloor` | float | 1e-4 | 0–0.1, 1e-4 | minimum σ as a fraction of the domain width |

**Notes.** Test: sphere 10-D → best ≤ 1e-4 in 200 iterations with population 50.

---

### 7.16 `one-plus-one-es` — (1+1)-ES with the 1/5 success rule (`1+1ES`)

**What.** The original evolution strategy (Rechenberg 1973): one parent, one Gaussian-mutated offspring, keep the better; every `window` trials compare the success rate with 1/5 and adapt σ (multiply by 1.5 when more, divide when less). Population = independent runs.

```json
[
  { "doi": "10.1023/A:1015059928466", "role": "source", "title": "Evolution strategies – A comprehensive introduction",
    "authors": ["Hans-Georg Beyer", "Hans-Paul Schwefel"], "year": 2002, "venue": "Natural Computing 1(1), 3-52" },
  { "doi": "10.1007/978-3-0348-5927-1", "role": "original", "title": "Numerische Optimierung von Computer-Modellen mittels der Evolutionsstrategie",
    "authors": ["Hans-Paul Schwefel"], "year": 1977, "venue": "Birkhäuser Basel (Interdisciplinary Systems Research, vol. 26)" }
]
```

```text
x' = reflect(x + σ·N(0, I));  accept if better;  successes++ when accepted
every window = max(5, n) trials:  rate = successes/window;  σ *= rate > successTarget ? factor : 1/factor;  successes = 0
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `sigma` | float | 0.1 | 1e-4–1, 0.001 | initial step as a fraction of the domain width |
| `successTarget` | float | 0.2 | 0.05–0.5, 0.01 | target success probability (1/5 rule) |
| `window` | integer | 0 | 0–500, 1 | trials between adaptations; 0 = max(5, dimensions) |
| `factor` | float | 1.5 | 1.01–3, 0.01 | step-size multiplier |

**Notes.** `stepsPerIteration` = 10 (`population` = independent runs; evaluations = 10·population per iteration). Test: sphere 10-D with one run, 300 iterations → best ≤ 1e-8.

---

### 7.17 `hc` — Stochastic hill climbing with random restarts (`HC`)

**What.** The simplest local search: Gaussian perturbation, accept improvements, restart from a random point after `patience` failures. Baseline for every memetic/ILS plugin and the "local search" that ILS, VNS, GRASP and GLS share.

```text
x' = clamp(x + σ·N(0, I)) (or reflect);  if better: x ← x', failures = 0 else failures++
if failures ≥ patience: x ← random point;  failures = 0
optional 1/5-rule adaptation of σ (adaptive = true)
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `stepSize` | float | 0.1 | 1e-3–1, 0.01 | proposal σ as a fraction of the domain width |
| `patience` | integer | 20 | 1–500, 1 | consecutive failures before a restart |
| `stepsPerIteration` | integer | 10 | 1–100, 1 | moves per iteration and restart chain |
| `adaptive` | boolean | true | — | adapt σ with the 1/5 rule |

**References.** No specific DOI for hill climbing (Brooks 1958, `10.1287/opre.6.2.244`, covers the random-restart idea; cite it as `related`). `subcategory: "trajectory"`. Test: sphere 10-D ≤ 1e-6 in 300 iterations.

---

### 7.18 `ils` — Iterated Local Search (`ILS`)

**What.** Lourenço, Martin & Stützle's framework: local search → perturbation ("kick") → local search → acceptance. One of the strongest simple recipes on smooth unimodal problems; the building block of memetic algorithms.

```json
[
  { "doi": "10.1007/0-306-48056-5_11", "role": "original", "title": "Iterated Local Search",
    "authors": ["Helena R. Lourenço", "Olivier C. Martin", "Thomas Stützle"], "year": 2003,
    "venue": "Handbook of Metaheuristics (International Series in Operations Research & Management Science, vol. 57), Springer, 320-353" },
  { "doi": "10.1145/321062.321069", "role": "related", "title": "\"Direct Search\" Solution of Numerical and Statistical Problems",
    "authors": ["Robert Hooke", "T. A. Jeeves"], "year": 1961, "venue": "Journal of the ACM 8(2), 212-229" }
]
```

```text
s = localSearch(x)     // stochastic hill climb (hc) or Hooke–Jeeves with `localSteps` evaluations
for t = 1..iterations:
   s' = localSearch( perturb(s, perturbationScale·width) )          // kick: uniform or Gaussian displacement of all coordinates
   if better(s', s) or (acceptanceTemperature > 0 and rand < exp(−Δ/acceptanceTemperature)): s ← s'
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `perturbationScale` | float | 0.1 | 1e-3–1, 0.01 | kick strength as a fraction of the domain width |
| `localSteps` | integer | 20 | 1–200, 1 | evaluations of each local search |
| `acceptanceTemperature` | float | 0 | 0–100, 0.1 | 0 = accept only improvements; > 0 = Metropolis acceptance (LSMC) |

**Notes.** Requires `localSearch.ts` (7.17/7.21). Test: sphere 10-D → best ≤ 1e-8; Rosenbrock 10-D ≤ 1e-2 in 300 iterations.

---

### 7.19 `tabu` — Tabu Search for continuous functions (`TS`)

**What.** Glover's tabu search (5.8k citations for Part I) adapted to continuous variables à la Cvijović & Klinowski (*Science* 1995): evaluate several neighbours, move to the best non-tabu one even if worse, forbid recently visited moves/regions, aspiration when a tabu move improves the best.

```json
[
  { "doi": "10.1016/0305-0548(86)90048-1", "role": "original", "title": "Future paths for integer programming and links to artificial intelligence",
    "authors": ["Fred Glover"], "year": 1986, "venue": "Computers & Operations Research 13(5), 533-549" },
  { "doi": "10.1126/science.267.5198.664", "role": "source", "title": "Taboo Search: An Approach to the Multiple Minima Problem",
    "authors": ["Djurdje Cvijović", "Jacek Klinowski"], "year": 1995, "venue": "Science 267(5198), 664-666" },
  { "doi": "10.1287/ijoc.6.2.126", "role": "related", "title": "The Reactive Tabu Search",
    "authors": ["Roberto Battiti", "Giampietro Tecchiolli"], "year": 1994, "venue": "ORSA Journal on Computing 6(2), 126-140" }
]
```

```text
tabu list = ring buffer of the last `tabuTenure` visited points (rounded to a grid) and of the last directions per coordinate
for t = 1..iterations:
   candidates = `neighbors` points x + stepSize·width·N(0, I) (coordinate moves also allowed); reject out-of-box
   choose the best candidate that is not tabu (or that beats the global best: aspiration); move there even if worse
   record the move; shrink stepSize by 0.5 after `tabuTenure` iterations without improvement (restart when < minStep)
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `tabuTenure` | integer | 7 | 1–50, 1 | number of recent moves kept in the tabu list |
| `neighbors` | integer | 10 | 2–50, 1 | candidate neighbours evaluated per move |
| `stepSize` | float | 0.05 | 1e-3–1, 0.01 | neighbourhood radius as a fraction of the domain width |
| `aspiration` | boolean | true | — | allow tabu moves that improve the global best |

**Notes.** `population` = independent tabu searches. Test: `shubert` (2-D, 18 global minima): finds a point with fitness ≤ −186.7 within 100 iterations in ≥ 8 of 10 seeds.

---

### 7.20 `nelder-mead` — Nelder–Mead simplex (`NM`)

**What.** The classical derivative-free simplex method (35k citations): reflection, expansion, contraction and shrink of an n+1-vertex simplex. In the 2-D tab the simplex triangle is a very intuitive animation.

```json
[
  { "doi": "10.1093/comjnl/7.4.308", "role": "original", "title": "A Simplex Method for Function Minimization",
    "authors": ["J. A. Nelder", "R. Mead"], "year": 1965, "venue": "The Computer Journal 7(4), 308-313" },
  { "doi": "10.1017/S0962492900002841", "role": "related", "title": "Direct search algorithms for optimization calculations",
    "authors": ["M. J. D. Powell"], "year": 1998, "venue": "Acta Numerica 7, 287-336" }
]
```

```text
initial simplex: x0 + initialStep·width·e_j for every coordinate j (x0 = first random sample), evaluate all vertices
loop (one iteration = one transformation): sort vertices (best … worst); centroid c of the n best
   reflection r = c + alpha·(c − worst);  if f(best) ≤ f(r) < f(second worst): replace worst by r
   else if f(r) < f(best): expansion e = c + gamma·(r − c);  replace worst by (f(e) < f(r) ? e : r)
   else: contraction: if f(r) < f(worst): outside c_out = c + rho·(r − c) else inside c_in = c − rho·(c − worst); replace worst if better
   else shrink: x_i = x_best + sigma·(x_i − x_best) for i ≠ best; evaluate all
out-of-box vertices: evaluate clamp(x) + penalty (as CMA-ES)
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `alpha` | float | 1 | 0.5–2, 0.05 | reflection coefficient |
| `gamma` | float | 2 | 1–4, 0.1 | expansion coefficient |
| `rho` | float | 0.5 | 0.1–1, 0.05 | contraction coefficient |
| `sigma` | float | 0.5 | 0.1–1, 0.05 | shrink coefficient |
| `initialStep` | float | 0.05 | 1e-3–1, 0.001 | initial edge as a fraction of the domain width |

**Notes.** `points` = the n+1 simplex vertices (population parameter ignored; document it in the `population` description). Evaluations: 1–2 per iteration (n+1 on shrink). Test: sphere 10-D ≤ 1e-8 in 200 iterations; Rosenbrock 2-D ≤ 1e-6 in 200 iterations.

---

### 7.21 `hooke-jeeves` — Hooke–Jeeves pattern search (`HJ`)

**What.** Hooke & Jeeves (1961): exploratory ± moves per coordinate, then an accelerating pattern move; halve the step when nothing improves. It is also the local-search engine of `memetic`, `ils`, `scatter` and `vns`.

```json
[
  { "doi": "10.1145/321062.321069", "role": "original", "title": "\"Direct Search\" Solution of Numerical and Statistical Problems",
    "authors": ["Robert Hooke", "T. A. Jeeves"], "year": 1961, "venue": "Journal of the ACM 8(2), 212-229" },
  { "doi": "10.1093/comjnl/7.2.155", "role": "related", "title": "An efficient method for finding the minimum of a function of several variables without calculating derivatives",
    "authors": ["M. J. D. Powell"], "year": 1964, "venue": "The Computer Journal 7(2), 155-162" },
  { "doi": "10.1137/S1052623496300507", "role": "related", "title": "Pattern Search Algorithms for Bound Constrained Minimization",
    "authors": ["Robert Michael Lewis", "Virginia Torczon"], "year": 1999, "venue": "SIAM Journal on Optimization 9(4), 1082-1099" }
]
```

```text
for t = 1..iterations:
   base = best point so far
   for each coordinate j (twice: +, −): try x_j ± step (projected onto the box); keep the change if it improves
   if improved: pattern move x = x + (x − base)  (keep if it improves)
   else: step = step/2;  if step < minStep: step = initialStep and (population chain) restarts from a random point
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `stepSize` | float | 0.1 | 1e-3–1, 0.01 | initial step as a fraction of the domain width |
| `minStep` | float | 1e-6 | 1e-9–1e-2, 1e-6 | stopping step; triggers a restart |
| `shrink` | float | 0.5 | 0.1–0.9, 0.05 | step reduction factor |

**Notes.** Export `hookeJeeves(f, x0, step, minStep, lo, hi, maxEvals)` from `src/utils/localSearch.ts`; the plugin is a thin wrapper with `population` independent searches. Test: sphere 10-D ≤ 1e-10 in 100 iterations.

---

### 7.22 `sa-categorical` — Simulated Annealing for categorical domains (`SA-C`)

**What.** `sa` (6.12) on categorical problems: the neighbour changes one random dimension to another category of its set (binary, general categorical) or applies an inversion/swap to permutation problems. Useful on knapsack, N-Queens, TSP, Max-SAT, graph colouring.

```json
[
  { "doi": "10.1126/science.220.4598.671", "role": "original", "title": "Optimization by Simulated Annealing",
    "authors": ["S. Kirkpatrick", "C. D. Gelatt", "M. P. Vecchi"], "year": 1983, "venue": "Science 220(4598), 671-680" }
]
```

```text
neighbour(x): if permutation problem → inversion of a random sub-sequence (2-opt style) with probability 0.7, else swap of two positions
              else → pick a random dimension j; x_j = random category of categorics[j] different from x_j
Metropolis acceptance and geometric cooling exactly as `sa`
```

**Parameters:** `coolingRate`, `stepsPerTemperature`, `initialTemperature`, `initialAcceptance`, `finalTemperature`, `neighborhood` (`category|swap|invert`) as in 6.12 (no `stepSize`). **Notes.** Test: 8-Queens reaches 0 conflicts in ≥ 9 of 10 seeds within 100 iterations; TSP-30 improves ≥ 10 % over the random initial tour.

---

### 7.23 `memetic` — Memetic GA (`MA`)

**What.** A `ga-real` generation followed by a bounded Hooke–Jeeves local search on a fraction of the children (Lamarckian: the improved point replaces the child). Usually the best plugin per evaluation on smooth problems — and the reason to have `localSearch.ts`.

```json
[
  { "doi": "10.1016/j.swevo.2011.11.003", "role": "source", "title": "Memetic algorithms and memetic computing optimization: A literature review",
    "authors": ["Ferrante Neri", "Carlos Cotta"], "year": 2012, "venue": "Swarm and Evolutionary Computation 2, 1-14" },
  { "doi": "10.1007/978-1-4419-1665-5_6", "role": "original", "title": "A Modern Introduction to Memetic Algorithms",
    "authors": ["Pablo Moscato", "Carlos Cotta"], "year": 2010, "venue": "Handbook of Metaheuristics, 2nd ed., Springer, 141-183" },
  { "doi": "10.1109/TEVC.2005.850260", "role": "related", "title": "A Tutorial for Competent Memetic Algorithms: Model, Taxonomy, and Design Issues",
    "authors": ["N. Krasnogor", "J. Smith"], "year": 2005, "venue": "IEEE Transactions on Evolutionary Computation 9(5), 474-488" }
]
```

```text
children = ga-real generation (6.5) → for each child: if rand < lsProbability: child = hookeJeeves(f, child, step0, minStep, lo, hi, lsMaxEvals)
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `lsProbability` | float | 0.2 | 0–1, 0.05 | probability that a child is improved by local search |
| `lsMaxEvals` | integer | 50 | 1–1000, 10 | evaluation budget of each local search |
| `lsStep` | float | 0.05 | 1e-3–1, 0.01 | initial local-search step as a fraction of the domain width |
| (+ all `ga-real` parameters) | | | | inherited |

**Notes.** Evaluations per iteration: N + Σ local-search evaluations (count them; this is why `maxEvaluations` of Section 8.3 matters). Test: Rosenbrock 10-D ≤ 1e-6 within 5 000 evaluations, better than `ga-real` under the same budget.

---

### 7.24 `scatter` — Scatter Search for real vectors (`SS`)

**What.** Glover, Laguna & Martí's population framework: a small reference set of good *and diverse* solutions, systematic pairwise combinations, and an improvement method — a principled alternative to GA randomness.

```json
[
  { "doi": "10.1007/978-1-4615-0337-8", "role": "original", "title": "Scatter Search: Methodology and Implementations in C",
    "authors": ["Manuel Laguna", "Rafael Martí"], "year": 2003, "venue": "Kluwer Academic Publishers (Operations Research/Computer Science Interfaces Series, vol. 24)" },
  { "doi": "10.1007/978-1-4419-1665-5_4", "role": "source", "title": "Scatter Search and Path-Relinking: Fundamentals, Advances, and Applications",
    "authors": ["Mauricio G. C. Resende", "Celso C. Ribeiro", "Fred Glover", "Rafael Martí"], "year": 2010,
    "venue": "Handbook of Metaheuristics, 2nd ed., Springer, 87-107" }
]
```

```text
initialisation: N diversified points (Latin hypercube + GRG-like perturbations), improved by a short local search
reference set RefSet = b1 best + b2 most diverse (max-min distance to the selected ones), |RefSet| = population (≥ 10)
for t = 1..iterations:
   for every pair (i, j) in RefSet not tried yet:
      children c1 = 0.5·x_i + 0.5·x_j, c2 = 1.5·x_i − 0.5·x_j, c3 = −0.5·x_i + 1.5·x_j (or BLX-α blend) → clamp → local search → evaluate
      add to RefSet if better than the worst (quality) or more diverse than the least diverse (diversity); drop the replaced one
   when all pairs were tried: rebuild RefSet (keep b1 best, refresh diversity)
```

| name | type | default | range, step | meaning |
|---|---|---|---|---|
| `b1` | integer | 5 | 1–N, 1 | quality solutions kept in the reference set |
| `b2` | integer | 5 | 1–N, 1 | diversity solutions kept in the reference set |
| `combination` | string | `linear3` | `linear3|blx` | combination operator of pairs |
| `lsMaxEvals` | integer | 20 | 0–500, 5 | improvement-method budget per new solution (0 = none) |

**Notes.** Requires `samplers.ts` and `localSearch.ts`; `points` = the current reference set (constant size). Test: sphere 10-D ≤ 1e-8 in 50 iterations; Rosenbrock 2-D ≤ 1e-8.

---

## 8. Other things to add

### 8.1 New benchmark functions (gold standards, category `gold_standard`)

The existing set (sphere, Rosenbrock, Griewank, Rastrigin, Schwefel 2.26, quartic, penalized, sum of squares, Michalewicz, Brown 1/3, f10n, f15n, 6 two-dimensional functions) has one structural weakness: **every optimum sits at a special point of an unshifted, unrotated box** (usually its centre or a corner), which rewards algorithms that converge to the centre. The following functions add the standard "hard" landscapes with closed-form definitions and per-function references. All are created with the existing helper `createNonlinearBenchmarkImpl` (`src/core/nonlinearHelper.ts`): a 14-line `index.ts` plus `meta.json` and the standard `dimensions` parameter. Ids follow the existing style (lower-case, no punctuation: `rastrigrin`, `goldsteinprice`).

**N-dimensional** (`subcategory: "nonlinear-nd"`, `dimensions: "n"`, `optimizationType: "min"`):

| id | Definition | Bounds | Optimum | Landscape properties | Reference (role) |
|---|---|---|---|---|---|
| `ackley` | −20 exp(−0.2·√(mean x²)) − exp(mean cos 2πx) + 20 + e | [−32.768, 32.768] | 0 at 0 | multimodal with a regular grid of local minima, weak non-separability, nearly flat outer region | `10.1007/978-1-4613-1997-9` (original, Ackley 1987) |
| `levy` | w_i = 1 + (x_i − 1)/4; sin²(πw₁) + Σ_{i<n} (w_i − 1)²(1 + 10 sin²(π w_{i+1})) + (w_n − 1)²(1 + sin²(2πw_n)) | [−10, 10] | 0 at 1 | multimodal, non-separable | `10.1504/IJMMNO.2013.055204` (source, Jamil & Yang 2013) |
| `zakharov` | Σx² + (Σ 0.5·i·x_i)² + (Σ 0.5·i·x_i)⁴ | [−5, 10] | 0 at 0 | unimodal, narrow parabolic valley, cubic/plateau-like | Jamil & Yang (source) |
| `alpine` | Σ |x_i sin x_i + 0.1 x_i| | [0, 10] | 0 at 0 | multimodal, separable, non-smooth | Jamil & Yang (source) |
| `dixonprice` | (x₁ − 1)² + Σ_{i≥2} i(2x_i² − x_{i−1})² | [−10, 10] | 0 at x_i = 2^{−(2^i − 2)/2^i} | unimodal, non-separable, scaled | Jamil & Yang (source) |
| `styblinskitang` | ½ Σ (x_i⁴ − 16x_i² + 5x_i) | [−5, 5] | −39.16616·n at x_i ≈ −2.903534 → `theoreticalOptimum: null` (depends on n) | multimodal, non-separable | `10.1016/0893-6080(90)90029-K` (original, Styblinski & Tang 1990) |
| `step` | Σ (⌊x_i⌋ + 0.5)² | [−100, 100] | 0 for \|x_i\| < 0.5 | unimodal, separable, **plateaus** (tests step-size adaptation) | `10.1109/4235.771163` (source, Yao et al. 1999) |
| `schwefel222` | Σ\|x_i\| + Π\|x_i\| | [−100, 100] | 0 at 0 | unimodal, non-separable (product term) | `10.1007/978-3-0348-5927-1` (original, Schwefel 1977) + Yao (source) |
| `schwefel221` | max_i \|x_i\| | [−100, 100] | 0 at 0 | unimodal, non-smooth | Schwefel (original) + Yao (source) |
| `ellipsoid` | Σ_{i=1}^n Σ_{j≤i} x_j² (axis-parallel hyper-ellipsoid) | [−65.536, 65.536] | 0 at 0 | unimodal, non-separable, ill-conditioned → separates full from diagonal CMA-ES | Jamil & Yang (source) |
| `sumdiffpowers` | Σ \|x_i\|^{i+1} | [−1, 1] | 0 at 0 | unimodal, separable, extremely flat near the optimum | Jamil & Yang (source) |
| `trid` | Σ (x_i − 1)² − Σ_{i≥2} x_i x_{i−1} | [−n², n²] (derived from `dimensions`) | −n(n+4)(n−1)/6 at x_i = i(n + 1 − i) → `null` | unimodal, non-separable, quadratic | Jamil & Yang (source) |
| `powellsingular` | Σ_{k=1}^{n/4} [(x_{a} + 10x_{b})² + 5(x_{c} − x_{d})² + (x_{b} − 2x_{c})⁴ + 10(x_{a} − x_{d})⁴], a,b,c,d = 4k−3…4k | [−4, 5] | 0 at 0 | unimodal, non-separable, quartic; `dimensions` must be a multiple of 4 (round up) | `10.1093/comjnl/5.2.147` (original, Powell 1962) |
| `perm` | Σ_{j=1}^n [Σ_{i=1}^n (i^j + β)((x_i/i)^j − 1)]², β = 0.5 | [−n, n] | 0 at x_i = i | unimodal, high-degree polynomial | Yao (source) |

**Two-dimensional** (`subcategory: "nonlinear-2d"`, `dimensions: 2`; they appear automatically in the visualiser's first tab):

| id | Definition | Bounds | Optimum | Properties | Reference (role) |
|---|---|---|---|---|---|
| `branin` | (x₂ − 5.1x₁²/(4π²) + 5x₁/π − 6)² + 10(1 − 1/(8π))cos x₁ + 10 | x₁∈[−5, 10], x₂∈[0, 15] (per-dimension limits) | 0.397887 at (−π, 12.275), (π, 2.275), (9.42478, 2.475) | 3 global minima, smooth | `10.1147/rd.165.0504` (original, Branin 1972) |
| `eggholder` | −(x₂ + 47) sin √\|x₂ + x₁/2 + 47\| − x₁ sin √\|x₁ − (x₂ + 47)\| | [−512, 512]² | −959.6407 at (512, 404.2319) | highly multimodal, deceptive, optimum on the boundary | Jamil & Yang (source) |
| `holdertable` | −\|sin x₁ cos x₂ exp(\|1 − ‖x‖₂/π\|)\| | [−10, 10]² | −19.2085 at (±8.05502, ±9.66459) | 4 global minima | Jamil & Yang (source) |
| `crossintray` | −0.0001(\|sin x₁ sin x₂ exp(\|100 − ‖x‖₂/π\|)\| + 1)^{0.1} | [−10, 10]² | −2.0626 at (±1.3491, ±1.3491) | 4 global minima | Jamil & Yang (source) |
| `dropwave` | −(1 + cos 12‖x‖₂)/(0.5‖x‖₂² + 2) | [−5.12, 5.12]² | −1 at (0, 0) | highly multimodal, radially symmetric | Jamil & Yang (source) |
| `bohachevsky1` | x₁² + 2x₂² − 0.3cos(3πx₁) − 0.4cos(4πx₂) + 0.7 | [−100, 100]² | 0 at (0, 0) | bowl with ripples | `10.1080/00401706.1986.10488128` (original, Bohachevsky et al. 1986) |
| `bohachevsky2` | x₁² + 2x₂² − 0.3cos(3πx₁)cos(4πx₂) + 0.3 | [−100, 100]² | 0 at (0, 0) | bowl with ripples | Bohachevsky (original) |
| `hump` | 4x₁² − 2.1x₁⁴ + x₁⁶/3 + x₁x₂ − 4x₂² + 4x₂⁴ | [−5, 5]² | 0 at (0.0898, −0.7126), (−0.0898, 0.7126) | 2 global minima | Jamil & Yang (source) |
| `threehumpcamel` | 2x₁² − 1.05x₁⁴ + x₁⁶/6 + x₁x₂ + x₂² | [−5, 5]² | 0 at (0, 0) | 3 local minima | Jamil & Yang (source) |
| `beale` | (1.5 − x₁ + x₁x₂)² + (2.25 − x₁ + x₁x₂²)² + (2.625 − x₁ + x₁x₂³)² | [−4.5, 4.5]² | 0 at (3, 0.5) | multimodal, sharp narrow valley | Jamil & Yang (source) |
| `matyas` | 0.26(x₁² + x₂²) − 0.48x₁x₂ | [−10, 10]² | 0 at (0, 0) | unimodal, flat | Jamil & Yang (source) |
| `booth` | (x₁ + 2x₂ − 7)² + (2x₁ + x₂ − 5)² | [−10, 10]² | 0 at (1, 3) | unimodal, quadratic | Jamil & Yang (source) |
| `levy13` | sin²(3πx₁) + (x₁ − 1)²(1 + sin²(3πx₂)) + (x₂ − 1)²(1 + sin²(2πx₂)) | [−10, 10]² | 0 at (1, 1) | multimodal | Jamil & Yang (source) |
| `schaffer2` | 0.5 + (sin²(x₁² − x₂²) − 0.5)/(1 + 0.001(x₁² + x₂²))² | [−100, 100]² | 0 at (0, 0) | unimodal basin with concentric ripples far away | Yao (source) |

**Fixed-dimension** (`dimensions` fixed; the helper already supports `fixedDims`):

| id | Definition | Bounds | Optimum | Reference (role) |
|---|---|---|---|---|
| `hartmann3d` | −Σ_{i=1}^4 α_i exp(−Σ_j A_ij (x_j − P_ij)²), standard α, A, P | [0, 1]³ | −3.86278 at (0.114614, 0.555649, 0.852547) | `10.1002/nav.3800200316` (original, Hartman 1973) |
| `hartmann6d` | same with the 6-dimensional constants | [0, 1]⁶ | −3.32237 at (0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573) | Hartman (original) |
| `shekel` | −Σ_{i=1}^m ((x − a_i)(x − a_i)ᵀ + c_i)⁻¹, m = 5, 7 or 10 (parameter `m`) | [0, 10]⁴ | −10.1532 (m = 5), −10.4029 (m = 7), −10.5364 (m = 10) → `null` unless `m` is fixed | Yao (source) |

**Helper enhancement — shifted optima.** Add an optional `shift` to `createNonlinearBenchmarkImpl` (default `0` = off): the objective evaluates `f(x − s)` with `s = shift·(ub − lb)` per coordinate (scalar or array), so the optimum moves away from the centre of the box while the optimum value and the algorithm-visible bounds stay the same. Expose it as a `problem` parameter (`shift`, float, default 0, range [−0.5, 0.5], step 0.05) in every benchmark's `parameters.json`. Motivation: Ma et al. 2023 (`10.1016/j.swevo.2023.101248`) measured the centre bias of 15 algorithms; a shifted sphere separates GWO/WOA/HHO-like methods from DE/CMA-ES immediately. A `rotation` option (orthogonal matrix from the seed) is the next step, but it needs a rotation generator (Gram–Schmidt on a Gaussian matrix — 20 lines in `linalg.ts`).

**Parameters for every benchmark** (`group: "problem"`): `dimensions` (existing), `shift` (new), and for `shekel` `m`. `meta.json` fields: `dimensions`, `optimizationType: "min"`, `theoreticalOptimum` (number or `null`), `defaultLimits`, `references` as in the tables (role `source` for Jamil & Yang, `original` for the primary papers), tags `["gold-standard", "benchmark", "nonlinear", "nd"|"2d", "real", "minimization", "shifted"?]`.

### 8.2 New NP-hard gold standards

These give `ga-permutation`, `acs`, `bpso`, `sa-categorical` and the existing `genetic` something real to optimise, and (through the real-encoded variants) enrich the trajectory tab, which today only has `partition-real` and `subset-real`.

**Categorical / permutation encodings** (`domain: "categorical"`):

| id | Encoding | `ndims` / `categorics` | Objective | Type | Known optimum | Parameters (group `problem`) | References (role) |
|---|---|---|---|---|---|---|---|
| `nqueens` | row-wise column indices | n (default 8); each dimension `1…n` | number of attacking pairs (same column, diagonals) | min | 0 (92 solutions for n = 8) | `n` (4–50) | `10.1016/j.disc.2007.12.043` (source, Bell & Stevens 2009) |
| `tsp` | permutation = closed tour | n cities (default 20); categories `0…n−1`; `representation: "permutation"`, `distances` | Σ d(π_k, π_{k+1}) + d(π_{n−1}, π_0), Euclidean over seeded random coordinates in [0, 100]² | min | `null` (random instance); expose a 2-opt value for tests | `n`, `seed`, `cities` (array, nullable), `distances` (matrix, nullable) | `10.1287/opre.2.4.393` (original), `10.1287/ijoc.3.4.376` (related, TSPLIB), `10.1214/aoms/1177706098` (related, random graphs) |
| `qap` | permutation | n (default 12); flows and distances seeded | Σ_{i,j} f_ij · d_{π(i)π(j)} | min | `null` | `n`, `seed`, `flows`, `distances` | `10.2307/1907742` (original, Koopmans & Beckmann 1957), `10.1007/978-1-4613-0303-9_27` (source, survey), `10.1023/A:1008293323270` (related, QAPLIB) |
| `flowshop` | permutation of jobs | n jobs (default 20), m machines (default 5) | makespan of the permutation flow shop with seeded processing times in [1, 20] | min | `null` | `n`, `m`, `seed`, `processingTimes` (matrix) | `10.1002/nav.3800010110` (original, Johnson 1954), `10.1016/0377-2217(93)90182-M` (related, Taillard 1993) |
| `graphcoloring` | colour per vertex | \|V\| (default 30); categories `1…k` (default 3) | number of monochromatic edges of a seeded G(n, p) graph | min | 0 when k ≥ χ(G) (not guaranteed) | `n`, `k`, `p` (0.1), `seed`, `edges` | `10.1090/dimacs/026` (source, DIMACS), `10.1016/0304-3975(76)90059-1` (original, NP-completeness) |
| `maxcut` | binary colour per vertex | \|V\| (default 30); categories `["0", "1"]` | Σ_{(u,v)∈E} [c_u ≠ c_v] (weighted option) | **max** | `null` | `n`, `p`, `seed`, `edges`, `weights` | `10.1016/0304-3975(76)90059-1` (original), `10.1002/j.1538-7305.1970.tb01770.x` (related, Kernighan–Lin 1970) |
| `maxsat` | truth assignment | number of variables (default 50); categories `["0", "1"]` | number of unsatisfied clauses of a seeded random 3-CNF **with a planted satisfying assignment** | min | 0 (guaranteed by construction) | `numVariables`, `numClauses` (4.3 × variables ≈ threshold), `k` (3), `seed`, `clauses` (matrix) | `10.1145/800157.805047` (original, Cook 1971), `10.1016/S0022-0000(74)80044-9` (related, Johnson 1974), `10.1090/dimacs/026/25` (related, GSAT/WalkSAT) |
| `binpacking` | bin index per item | n items (default 20); categories `1…bins` (default 8) | number of used bins when every bin respects the capacity, `false` otherwise | min | lower bound ⌈Σ sizes / capacity⌉ (informational; `null`) | `n`, `bins`, `capacity`, `seed`, `sizes` | `10.1007/978-0-387-30162-4_49` (source), `10.1007/978-1-4684-2001-2_9` (related, Karp 1972) |
| `setcover` | binary per set | n sets (default 40); categories `["0", "1"]` | Σ cost_i·x_i when every element is covered, `false` otherwise | min | `null` | `n`, `universe`, `seed` | Karp 1972 (original) |
| `labs` | ±1 sequence | n (default 32); categories `["-1", "1"]` | merit factor n² / (2 Σ_{k=1}^{n−1} C_k²), C_k = Σ x_i x_{i+k} | **max** | known for n ≤ 60 in the literature → `null` | `n` | `10.1109/TIT.1977.1055653` (original, Golay 1977) |
| `qknapsack` | binary | n (default 20); categories `["is", "not"]` | Σ_{i,j} q_ij x_i x_j when Σ w_i x_i ≤ capacity, `false` otherwise | **max** | `null` | `n`, `capacity`, `seed` | `10.1007/BFB0120892` (original, Gallo et al. 1980) |
| `mknap` (multi-knapsack) | binary | n items (default 20), m capacities (default 3) | Σ v_i x_i when all m capacity constraints hold, `false` otherwise | **max** | `null` | `n`, `m`, `capacities`, `seed` | `10.1007/978-3-540-24777-7` (related, Kellerer et al.; already in the repo) |
| `partition-k` | categorical group index | n numbers (default 10), k groups (default 3) | max group sum − min group sum | min | 0 | `k`, `numDims`, `seed`, `data` | `10.1016/S0004-3702(98)00086-1` (related, Korf 1998); Karp 1972 (original, already in repo) |

**Real-encoded variants** (`domain: "real"`, `subcategory: "nphard-real"`, shown in the trajectory tab): the vector is decoded into a permutation by `argsortPermutation(x)` (random keys, Bean 1994 `10.1287/ijoc.6.2.154`) or into a binary vector by thresholding at the box midpoint / by the two-step binarization of the existing `src/utils/binarization*` files (review and experimental studies: `10.3390/math13193129`, `10.1016/j.swevo.2018.08.006`, `10.3390/math9222887`). Proposed ids: `tsp-real`, `qap-real`, `flowshop-real`, `binpacking-real` (keys → sorted order → first-fit), `nqueens-real` (x_i → column ⌊x_i⌋), `partition-k-real`, `maxcut-real`, `labs-real`. Every real-domain metaheuristic (the 12 existing + all new ones) can then be compared on combinatorial problems without any change, which is exactly what the trajectory tab needs.

Implementation pattern for all of them: extend `src/core/PartitionSubsetBase.ts`'s ideas (seeded instance generation, permutation repair in `repairFunction`, `isValid`) in a new `src/core/PermutationProblemBase.ts`; expose `representation`, `distances`, `weights` (Section 5.5); `theoreticalOptimum: null` where unknown; `meta.json` with `dimensions: "n"`.

### 8.3 Core enhancements (small, backwards-compatible, high leverage)

| # | Change | Where | Why | Breaking? |
|---|---|---|---|---|
| 1 | **`select` parameter type** with `options: { value, label: LocalizedText }[]` | `types.ts`, `validation.ts` (both validators), `scripts/rollup-plugin-discover-plugins.mjs`, `app.js` (`renderParamField`) | DE strategies, SA neighbourhoods, ACO variants, PSO topologies are enumerations; a text box invites typos | no (new type only) |
| 2 | **Evaluation budget `maxEvaluations`** (optional common parameter) + `RunResult.evaluations` + early stop in the canonical loop | skeleton (5.8), `types.ts` | fair comparisons: firefly costs O(N²) evaluations per iteration, PSO N; ILS/memetic spend extra evaluations in local search | no |
| 3 | **Problem hints** `representation`, `distances`, `weights`, extra-field pass-through | `types.ts`, `validation.ts` (`normalizeProblemConfig`) | permutation-aware algorithms (5.5) | no |
| 4 | **`withLeap` / `StagnationDetector`** | `src/core/leap.ts` | new `-with-leap` variants without duplicated loops (5.4) | no |
| 5 | **Base-class helpers** `evaluate`, `isBetter`, `randomPoint`, `evals`, `afterIteration` hook | `src/core/IMetaheuristic.ts` | removes the `!fitness` pitfall and repeated code | no |
| 6 | **RNG additions** `nextCauchy`, `nextExponential`, `nextIntInclusive`, `pickDistinct`; document half-open `nextInt` | `src/utils/random.ts` | L-SHADE, FEP, ES, DE | no |
| 7 | **`shift` / `rotation` in `createNonlinearBenchmarkImpl`** | `src/core/nonlinearHelper.ts` | centre-bias detection (8.1) | no |
| 8 | **Per-dimension limits** for algorithms: optional `lower: number[]`, `upper: number[]` in `NormalizedMetaheuristicProblem` (default filled with `minValue`/`maxValue`) | `types.ts`, `validation.ts` | Branin, Hartmann-like boxes; DIRECT and CMA-ES penalties | no |
| 9 | **`history` in `run()` result** (optional array of `{iteration, bestFitness}`) and `stats: { evaluations, iterations }` | `types.ts` | convergence plots without `runYielded` | no |
| 10 | **Richer optimizer result** (`number \| { value, iterations, converged, evaluations }`) | `types.ts` `OptimizerPlugin` | 8.9 methods need convergence information | yes for consumers that compare the return value strictly → minor release with a note |
| 11 | **Multi-objective objective** (`objectiveFunction` may return `number[]`) | core | Section 8.4 | yes → major release |
| 12 | **Niches in the result** (`RunResult.niches?: { point, fitness }[]`) | `types.ts` | Section 8.4 | no |

### 8.4 Multi-objective and niching tracks (need item 11/12 of 8.3)

**Multi-objective.** Today `objectiveFunction` returns `number | false` and everything is scalar. The smallest consistent extension: `objectiveFunction: (point) => number | number[] | false`; `meta.optimizationType: "min" | "max" | "multi"`; `RunResult.fitness: number | number[]`; `runYielded` yields `points`/`fitnesses` of the current Pareto archive. Gold standards: ZDT (Zitzler, Deb & Thiele 2000 `10.1162/106365600568202`), DTLZ, WFG families. Algorithms (Table C): NSGA-II (`10.1109/4235.996017`, 57.8k cites), MOEA/D (`10.1109/TEVC.2007.892759`), MOPSO (`10.1109/TEVC.2004.826067`), SPEA2 (`10.1109/4235.797969` for SPEA), SMS-EMOA (`10.1016/j.ejor.2006.08.008`), NSGA-III (`10.1109/TEVC.2013.2281535`), DEMO (`10.1007/978-3-540-31880-4_36`); survey/book: Coello Coello, Van Veldhuizen & Lamont (`10.1007/978-1-4757-5184-0`). Visualiser: a Pareto-front scatter tab + hypervolume curve. Recommended order: NSGA-II (reuses `ga-real` operators), MOPSO (reuses PSO), MOEA/D.

**Niching / multimodal.** The library already has two 2-D functions with several global optima (`shubert` with 18, `camelback`, `pshubert*`), but every plugin returns a single best. Extension: `RunResult.niches` (list of local optima found with their fitness) and `runYielded` marking niche membership. Algorithms: niche PSO (Brits, Engelbrecht & van den Bergh 2007 `10.1016/j.amc.2006.12.066`), crowding-based DE (Thomsen 2004 `10.1109/CEC.2004.1331058`), glowworm swarm optimisation (Krishnanand & Ghose 2009 `10.1007/s11721-008-0021-5`), opt-aiNet (de Castro & Timmis 2002 `10.1109/CEC.2002.1007011`), Hill-Valley EA (GECCO 2018 niching benchmark, arXiv:1807.00188); general reference: Sareni & Krähenbühl (1998) `10.1109/4235.735432`.

### 8.5 Hyper-heuristics, algorithm selection and LLM-assisted design (offline, not plugins)

- **Hyper-heuristics** (selection/generation of heuristics): Burke et al. 2013 `10.1057/jors.2013.71`; **algorithm selection problem**: Rice 1976 `10.1016/S0065-2458(08)60520-3`; **exploratory landscape analysis** to pick an algorithm from cheap samples: Mersmann et al. 2011 `10.1145/2001576.2001690`, Kerschke & Trautmann 2019 `10.1162/evco_a_00236`, Malan & Engelbrecht 2013 `10.1016/j.ins.2013.04.015`. A small `landscape-features` utility (conditioning, multimodality via random-sampling, separability index, fitness–distance correlation) would let the visualiser *recommend* plugins per problem.
- **Automatic parameter tuning**: irace `10.1016/j.orp.2016.09.002`, SMAC `10.1007/978-3-642-25566-3_40`, racing. The harness of 8.6 should emit the budget table that irace consumes, so default parameter values in `parameters.json` can be tuned instead of copied from papers.
- **LLM-assisted algorithm design**: FunSearch (Romera-Paredes et al. 2024, `10.1038/s41586-023-06924-6`) evolves programs with an LLM; LLaMEA (van Stein & Bäck, arXiv:2405.20132), ReEvo (Ye et al., arXiv:2402.01145) and AlphaEvolve (Novikov et al., arXiv:2506.13131) apply the same idea to optimisation algorithms; the 2026 tutorial arXiv:2609.31649 classifies LLM-based variation operators; "Metaphor-free" alternatives such as BMR/BWR (Rao, arXiv:2407.11149) are also worth a Tier 3 card. Use them **offline** to propose operators for ANMetaL plugins, then validate with the harness; never ship an LLM call inside the browser bundle.

### 8.6 Testing and evaluation infrastructure

| Component | Specification | References |
|---|---|---|
| `scripts/benchmark.ts` | runs `plugin × problem × seeds` with a fixed **evaluation budget** (`maxEvaluations`), records best-so-far curves, writes `results/<date>/<plugin>_<problem>.json` and a Markdown summary (median, IQR, mean evaluations-to-target, success rate) | IOHprofiler `10.1145/3377929.3389879`, COCO `10.1080/10556788.2020.1808977`, OPFUNU `10.5334/jors.508` |
| statistics | Wilcoxon signed-rank (pairwise, Holm correction) and Friedman ranks; report **IQM** of normalised scores over ≥ 10 seeds, never single runs | García et al. 2009 `10.1007/s10732-008-9080-4`; Veček et al. 2014 `10.1016/j.ins.2014.02.154` (chess rating); Agarwal et al. 2021 arXiv:2108.13264 (IQM, stratified bootstrap) |
| methodology checklist | same budget for all algorithms, ≥ 10 seeds, state hardware, separate tuning from test instances, publish the raw data | Hooker 1995 `10.1007/BF02430364`; Johnson 2002 `10.1090/dimacs/059/11`; Eiben & Jelasity 2002 `10.1109/CEC.2002.1006991`; Bartz-Beielstein et al. 2010 `10.1007/978-3-642-02538-9` |
| large-scale set | `partition-real` with `numDims` 50/500/2000, `sphere`/`rastrigin`/`ackley` at n = 100/500/1000, `cso`, `coev` | Omidvar, Li & Yao 2022 `10.1109/TEVC.2021.3130838`, `10.1109/TEVC.2021.3130835` |
| regression pins | every plugin test stores `best fitness` for `(problem, seed, budget)` and asserts equality at 1e-12 — the seed makes runs deterministic | — |
| performance guard | each plugin runs 100 iterations × population 30 × 10-D under 300 ms in Node; CMA-ES full covariance under 1 s for n = 30 | — |

### 8.7 `-with-leap` variants for new plugins

With the `afterIteration` hook every Tier 1/2 plugin can get a leap variant in ~25 lines. Recommended (in order): `de-with-leap`, `gwo-with-leap`, `woa-with-leap`, `cmaes-with-leap` (restart-like behaviour), `sa-with-leap` (reheating), `umda-with-leap`. Each: `hasLeap: true`, tag `leap`, base parameters + the three leap parameters, `references` of the base with role `source`. Remember the test counts (`tag: "leap"` → 4 today).

### 8.8 Visualiser follow-ups (optional, not part of the plugin work)

1. **N-D convergence tab**: algorithms × N-D benchmarks (`sphere`, `ackley`, `levy`, …) with log-scale convergence and IQM bands — uses the 8.6 data format.
2. **Evaluation-budget slider** instead of/in addition to iterations once `maxEvaluations` exists.
3. **Permutation view** in the categorical tab: tour drawn on the 2-D city map for `tsp`, board view for `nqueens`, graph view for `maxcut`/`graphcoloring`.
4. **`select` widget** for enumeration parameters (8.3 #1).
5. **Simplex / annealing overlays**: triangle for Nelder–Mead, temperature curve for SA — both are plain `points` consumers, so they work today.
6. **Pareto tab** when the multi-objective track lands.

### 8.9 Numeric methods for the `optimizer` category (optional additions)

The `optimizer` category (scalar numeric methods; today Euler and Newton–Raphson) can absorb a few classics with tiny implementations. DOIs verified in this research are marked ✓.

| id | Method | Inputs | Output | Reference |
|---|---|---|---|---|
| `bisection` | bisection for root finding | `func`, `xStart` (a), `xEnd` (b), `nIterations`/`tolerance` | root | classical (no DOI) |
| `secant` | secant method | `func`, two starts | root | classical (no DOI; Newton's *Method of fluxions* is cited by `newton`) |
| `brent` | Brent's method (bisection + secant + inverse quadratic interpolation) | `func`, bracket | root | Brent, *Algorithms for Minimization Without Derivatives* (Prentice-Hall 1973): no DOI at Crossref; cite as `related` ✓ `10.1137/1.9781611971200` (Dennis & Schnabel, *Numerical Methods for Unconstrained Optimization and Nonlinear Equations*, SIAM) |
| `halley` | Halley's cubic-convergence root finder | `func`, `derivativeFunc`, `secondDerivativeFunc`, `xStart` | root | classical (no DOI verified) |
| `rk4` | classical Runge–Kutta 4 | `dyTimesDxFunc`, `xStart`, `xEnd`, `y0`, `nSteps` | y(xEnd) | ✓ `10.1007/BF01446807` (Runge 1895) |
| `dopri5` | Dormand–Prince embedded RK 5(4) with adaptive step | same as `rk4` + `tolerance` | y(xEnd) | ✓ `10.1016/0771-050X(80)90013-3` (Dormand & Prince 1980) |
| `heun` | Heun's RK2 | same as `rk4` | y(xEnd) | ✓ `10.1007/978-3-540-78862-1` (Hairer, Nørsett & Wanner as source) |
| `simpson` | composite Simpson integration | `func`, `xStart`, `xEnd`, `nSteps` | integral | classical (no DOI verified) |
| `trapezoid` | composite trapezoidal rule | same | integral | classical (no DOI verified) |

(For the methods without a DOI, omit `references` — the schema allows it — or cite Butcher's textbook `10.1002/9781119121534`, already used by the `euler` plugin, as `related`.)

---

## 9. Roadmap

Work is organised in phases; each phase ends with a green `npm test`, updated counts, an updated README and a minor version bump. Pull requests should contain 2–4 plugins plus their tests, never a whole phase at once.

| Phase | Version | Deliverables | Depends on | Test-count changes (`tests/plugins.test.ts`) | Size |
|---|---|---|---|---|---|
| **0 — Foundations** | 2.1.0 | `src/utils/{bounds,selection,crossover,mutation,permutation,localSearch,linalg,levy,samplers,neighbourhoods,rngExtras}.ts`; base-class helpers `evaluate`/`isBetter`/`afterIteration`/`evals`; `src/core/leap.ts`; problem hints + pass-through (5.5); `maxEvaluations` + `RunResult.evaluations`; optional `select` parameter type (8.3 #1) incl. visualiser widget; `shift` in `createNonlinearBenchmarkImpl`; `scripts/benchmark.ts` + stats (8.6); unit tests for every utility (SBX distribution, Jacobi eigendecomposition on random symmetric matrices, permutation operators validity, Hooke–Jeeves on sphere) | — | none (no plugins) | ~1 500 lines + tests |
| **1 — Tier 1 real-domain** | 2.2.0 | in this order: `random-search` → `de` → `gwo` → `woa` → `umda` → `pso-lbest` → `bpso` → `sa` → `es` → `ga-real` → `lshade` → `cmaes` | Phase 0 | total 42 → 54; metaheuristics 14 → 26; real 12 → 23; categorical 2 → 3; with references 39 → 51 | ~2 300 lines |
| **2 — Tier 2** | 2.3.0 | `pso-cf`, `bbpso`, `qpso`, `clpso` (PSO family) · `salp`, `sca`, `hho`, `tlbo`, `fpa`, `gsa`, `bbbc`, `bbo`, `cso` · `emna`, `cem`, `one-plus-one-es` · `hc`, `ils`, `tabu`, `nelder-mead`, `hooke-jeeves`, `sa-categorical` · `memetic`, `scatter` | Phase 1 (`ga-real`, `sa`, local search) | total 54 → 78; metaheuristics 26 → 50; real 23 → 46; categorical 3 → 4; with references 51 → 75 | ~3 600 lines |
| **3 — Problems** | 2.4.0 | 8.1 benchmarks (14 N-D, 14 two-dimensional, 3 fixed-dimension) with `shift`; 8.2 categorical/permutation NP-hard problems (`nqueens`, `tsp`, `qap`, `flowshop`, `graphcoloring`, `maxcut`, `maxsat`, `binpacking`, `setcover`, `labs`, `qknapsack`, `mknap`, `partition-k`); real-encoded variants (`*-real`); **then** `ga-permutation` and `acs` (they need these problems to be meaningful) | Phase 1/2 for the algorithms | total 78 → 132 (2 metaheuristics + 52 gold standards: 14 N-D, 14 two-dimensional, 3 fixed-dimension, 13 categorical NP-hard, 8 real-encoded); metaheuristics 50 → 52; categorical 4 → 6; with references 75 → 77 (+ the new problems that declare references) | ~40 packages, mostly small |
| **4 — Tier 3 (optional)** | 2.5.0+ | suggested order by value/effort: `code`, `jde`, `chc`, `jaya`, `mfo`, `alo`, `bfo`, `clonal`, `sos`, `kh`, `fss`, `bees`, `sfla`, `iwo`, `eo`, `dragonfly`, `goa`, `mvo`, `mpa`, `boa`, `slime`, `sparrow`, then the 2019–2024 metaphor wave (`aquila`, `vultures`, `reptile`, `gorilla`, `porcupine`, `snowball`, `parrot`, `goshawk`, …) only if a user asks; never in the same PR as a Tier 1/2 plugin | Phases 1–3 | +1 per plugin (metaheuristics and real/categorical counts) | 75 plugins, S–L each |
| **5 — Core extensions** | 3.0.0 | multi-objective objective (8.3 #11): NSGA-II, MOPSO, MOEA/D, SPEA2, SMS-EMOA, NSGA-III, DEMO + ZDT/DTLZ/WFG benchmarks + Pareto tab; niching result (8.3 #12): niche PSO, crowding DE, glowworm, opt-aiNet; richer optimizer result (8.3 #10) + 8.9 numeric methods | Phases 0–3 | new categories/domains in the tests | breaking → major |

Sequencing rules: (1) utilities before algorithms; (2) a plugin that needs a shared utility is merged after the utility; (3) permutation algorithms after the permutation problems; (4) every `-with-leap` variant is a separate, tiny PR after its base plugin has a regression pin; (5) README and test counts are updated in the same PR as the plugin that changes them.

Expected catalogue after Phases 1–3: **52 metaheuristics** (12 existing + 38 new + `ga-permutation` + `acs`), **2 optimizers**, **78 gold standards** (26 existing + 52 new), 11 shared utilities, 1 benchmark harness — 132 plugins in total.

---

## 10. Definition of done for every new plugin

- [ ] Files exist: `src/plugins/metaheuristics/<id>/meta.json`, `parameters.json`, `index.ts` (auto-discovered; no registration elsewhere).
- [ ] `meta.json`: `id` equals the folder name and is unique; `version` `"1.0.0"`; `category` `"metaheuristic"`; `subcategory` from Section 3; `domain` `real` or `categorical`; `shortName` ≤ 10 ASCII chars; `name` and `description` in `en` **and** `es`; `author`; `tags` from the controlled vocabulary (5.6); `references` with **DOI-bearing** entries (verify each DOI with Crossref `https://api.crossref.org/works/<doi>` on the day of the PR; check `https://api.crossref.org/works?filter=updates:<doi>` for retraction notices), roles `original`/`source`/`alternative`/`related`, no duplicated DOI; `supportsYielded: true`; `hasLeap` only for `-with-leap` plugins.
- [ ] `parameters.json`: the common block (5.2) with the right `population` default/minimum, then `algorithm` parameters — each one read by the code, each with `en`/`es` label and description, numeric ranges and step; enumerations documented in the description (or `select` type when available).
- [ ] `index.ts`: extends `IMetaheuristic`; options object (no positional parameters); canonical frame contract (5.1); evaluation only through `evaluate()` (`fitness === false` rule); boundary handling as in the card; `verbose` logs only when enabled; throws descriptive errors on invalid options (`population` too small, unknown enum, wrong problem type).
- [ ] Frame invariants tested: `frames === iterations + 1`; `bestFitness` monotone; `points.length === population` (or the algorithm's declared size); every real point inside `[minValue, maxValue]` for WRAP/CLAMP/REFLECT strategies.
- [ ] Determinism: two runs with the same seed and options return bitwise-identical `fitness`.
- [ ] Regression pin: `fitness` for `(problem, dimensions, population, iterations, seed)` recorded in the test with tolerance 1e-12.
- [ ] Sanity threshold from the card (non-blocking comparisons are marked as such in the test comments).
- [ ] Works on a `toMax` problem when the domain allows it (knapsack-categorical, maxcut).
- [ ] Performance guard of 8.6.
- [ ] `tests/plugins.test.ts` counts updated; README headline counts and lists updated; `npm test` green (it rebuilds `dist/`).
- [ ] Visual check in the visualiser: run the plugin in the relevant tab with 50 iterations; no console errors; frames render (including shrinking populations for L-SHADE).
- [ ] References copied from Section 11 (never typed from memory).

---

## 11. Verified reference catalog

All DOIs below were resolved with the Crossref REST API on 2026-12-26 (`GET https://api.crossref.org/works/{doi}`); metadata (authors, year, venue, volume, issue, pages) comes from Crossref. Citation counts are OpenAlex `cited_by_count` on the same date. "Update notices" lists Crossref `updates` entries pointing at the DOI (retraction or expression-of-concern notices): **none of the catalogued DOIs carries one**, except the Handbook of Metaheuristics 2019 whose entry is a chapter erratum, not a retraction. A ✓ marks the references that are used directly in Tables A/C; the others are cited in the narrative (Sections 2, 5, 7, 8).

| Key | DOI | Type | Authors | Year | Venue | ≈ cites | Update notices |
|---|---|---|---|---|---|---|---|
| `abc.gabc` | `10.1016/j.cor.2011.06.007` | journal-article | Wei-feng Gao; San-yang Liu | 2012 | Computers & Operations Research 39(3):687-697 | 646 | — |
| `abc.orig` | `10.1007/s10898-007-9149-x` | journal-article | Dervis Karaboga; Bahriye Basturk | 2007 | Journal of Global Optimization 39(3):459-471 | 8574 | — |
| `abc.survey` | `10.1007/s10462-009-9127-4` | journal-article | Dervis Karaboga; Bahriye Akay | 2009 | Artificial Intelligence Review 31(1-4):61-85 | 732 | — |
| `aco.acs`✓ | `10.1109/4235.585892` | journal-article | M. Dorigo; L.M. Gambardella | 1997 | IEEE Transactions on Evolutionary Computation 1(1):53-66 | 9145 | — |
| `aco.book` | `10.7551/mitpress/1290.001.0001` | monograph | Marco Dorigo; Thomas Stützle | 2004 | The MIT Press | 5568 | — |
| `aco.cor` | `10.1016/j.ejor.2006.06.046` | journal-article | Krzysztof Socha; Marco Dorigo | 2008 | European Journal of Operational Research 185(3):1155-1173 | 1622 | — |
| `aco.mmas` | `10.1016/S0167-739X(00)00043-1` | journal-article | Thomas Stützle; Holger H. Hoos | 2000 | Future Generation Computer Systems 16(8):889-914 | 3046 | — |
| `aco.orig` | `10.1109/3477.484436` | journal-article | M. Dorigo; V. Maniezzo; A. Colorni | 1996 | IEEE Transactions on Systems, Man, and Cybernetics, Part B (Cybernetics) 26(1):29-41 | 13855 | — |
| `aco.theory` | `10.1016/j.tcs.2005.05.020` | journal-article | Marco Dorigo; Christian Blum | 2005 | Theoretical Computer Science 344(2-3):243-278 | 2723 | — |
| `afsa.orig` | `10.1007/s10462-012-9342-2` | journal-article | Mehdi Neshat; Ghodrat Sepidnam; Mehdi Sargolzaei et al. | 2014 | Artificial Intelligence Review 42(4):965-997 | 465 | — |
| `ainet`✓ | `10.1109/CEC.2002.1007011` | proceedings-article | L.N. de Castro; J. Timmis | 2002 | Proceedings of the 2002 Congress on Evolutionary Computation. CEC'02 (Cat. No.02TH8600):699-704 vol.1 | 636 | — |
| `alo`✓ | `10.1016/j.advengsoft.2015.01.010` | journal-article | Seyedali Mirjalili | 2015 | Advances in Engineering Software 83:80-98 | 3628 | — |
| `ao`✓ | `10.1016/j.cie.2021.107250` | journal-article | Laith Abualigah; Dalia Yousri; Mohamed Abd Elaziz et al. | 2021 | Computers & Industrial Engineering 157:107250 | 2476 | — |
| `aranha2022` | `10.1007/s11721-021-00202-9` | journal-article | Claus Aranha; Christian L. Camacho Villalón; Felipe Campelo et al. | 2022 | Swarm Intelligence 16(1):1-6 | 262 | — |
| `asa.practice` | `10.1016/0895-7177(93)90204-C` | journal-article | L. Ingber | 1993 | Mathematical and Computer Modelling 18(11):29-57 | 1467 | — |
| `asa.vfsr`✓ | `10.1016/0895-7177(89)90202-1` | journal-article | L. Ingber | 1989 | Mathematical and Computer Modelling 12(8):967-973 | 1504 | — |
| `avoa`✓ | `10.1016/j.cie.2021.107408` | journal-article | Benyamin Abdollahzadeh; Farhad Soleimanian Gharehchopogh; Seyedali Mirjalili | 2021 | Computers & Industrial Engineering 158:107408 | 1600 | — |
| `ba.engcomp` | `10.1108/02644401211235834` | journal-article | Xin‐She Yang; Amir Hossein Gandomi | 2012 | Engineering Computations 29(5):464-483 | 2094 | — |
| `ba.orig` | `10.1007/978-3-642-12538-6_6` | book-chapter | Xin-She Yang | 2010 | Studies in Computational Intelligence:65-74 | 5921 | — |
| `backhandbook` | `10.1201/9780367802486` | book | Thomas Bäck; David B. Fogel; Zbigniew Michalewicz | 1997 | Taylor & Francis / CRC Press | 2325 | — |
| `bartz2010` | `10.1007/978-3-642-02538-9` | book | Thomas Bartz-Beielstein; Marco Chiarandini; Luca Paquette et al. | 2010 | Springer | 197 | — |
| `bbbc`✓ | `10.1016/j.advengsoft.2005.04.005` | journal-article | Osman K. Erol; Ibrahim Eksin | 2006 | Advances in Engineering Software 37(2):106-111 | 1741 | — |
| `bbo`✓ | `10.1109/TEVC.2008.919004` | journal-article | D. Simon | 2008 | IEEE Transactions on Evolutionary Computation 12(6):702-713 | 4592 | — |
| `bees`✓ | `10.1243/09544062JMES1494` | journal-article | D T Pham; M Castellani | 2009 | Proceedings of the Institution of Mechanical Engineers, Part C: Journal of Mechanical Engineering Science 223(12):2919-2938 | 279 | — |
| `bf.ackley` | `10.1007/978-1-4613-1997-9` | book | David H. Ackley | 1987 | The Kluwer International Series in Engineering and Computer Science | 761 | — |
| `bf.bbob` | `10.1145/1830761.1830790` | proceedings-article | Nikolaus Hansen; Anne Auger; Raymond Ros et al. | 2010 | Proceedings of the 12th annual conference companion on Genetic and evolutionary computation:1689-1696 | 567 | — |
| `bf.bohachevsky` | `10.1080/00401706.1986.10488128` | journal-article | Ihor O. Bohachevsky; Mark E. Johnson; Myron L. Stein | 1986 | Technometrics 28(3):209-217 | 667 | — |
| `bf.branin` | `10.1147/rd.165.0504` | journal-article | F. H. Branin | 1972 | IBM Journal of Research and Development 16(5):504-522 | 428 | — |
| `bf.crs` | `10.1093/comjnl/20.4.367` | journal-article | W. L. Price | 1977 | The Computer Journal 20(4):367-370 | 441 | — |
| `bf.hartmann` | `10.1002/nav.3800200316` | journal-article | James K. Hartman | 1973 | Naval Research Logistics Quarterly 20(3):569-576 | 56 | — |
| `bf.ioh` | `10.1145/3377929.3389879` | proceedings-article | Hao Wang; Carola Doerr; Ofer M. Shir et al. | 2020 | Proceedings of the 2020 Genetic and Evolutionary Computation Conference Companion:1043-1054 | 0 | — |
| `bf.jamil` | `10.1504/IJMMNO.2013.055204` | journal-article | Momin Jamil; Xin She Yang | 2013 | International Journal of Mathematical Modelling and Numerical Optimisation 4(2):150 | 1819 | — |
| `bf.opfunu` | `10.5334/jors.508` | journal-article | Nguyen Van Thieu | 2024 | Journal of Open Research Software 12 | 55 | — |
| `bf.powell` | `10.1093/comjnl/5.2.147` | journal-article | M. J. D. Powell | 1962 | The Computer Journal 5(2):147-151 | 249 | — |
| `bf.styblinski` | `10.1016/0893-6080(90)90029-K` | journal-article | M.A. Styblinski; T.-S. Tang | 1990 | Neural Networks 3(4):467-483 | 264 | — |
| `bfo.chemotaxis` | `10.1109/4235.985689` | journal-article | S.D. Muller; J. Marchetto; S. Airaghi et al. | 2002 | IEEE Transactions on Evolutionary Computation 6(1):16-29 | 343 | — |
| `bfoa`✓ | `10.1109/MCS.2002.1004010` | journal-article | Kevin M. Passino | 2002 | IEEE Control Systems Magazine 22(3):52-67 | 3356 | — |
| `bh.orig` | `10.1016/j.ins.2012.08.023` | journal-article | Abdolreza Hatamlou | 2013 | Information Sciences 222:175-184 | 1498 | — |
| `binarization.crawford` | `10.3390/math13193129` | journal-article | Broderick Crawford; Ricardo Soto; Hugo Caballero et al. | 2025 | Mathematics 13(19):3129 | 7 | — |
| `binarization.garcia` | `10.1016/j.swevo.2018.08.006` | journal-article | José García; Broderick Crawford; Ricardo Soto et al. | 2019 | Swarm and Evolutionary Computation 44:646-664 | 71 | — |
| `binarization.lemus` | `10.3390/math9222887` | journal-article | José Lemus-Romani; Marcelo Becerra-Rozas; Broderick Crawford et al. | 2021 | Mathematics 9(22):2887 | 24 | — |
| `blumroli` | `10.1145/937503.937505` | journal-article | Christian Blum; Andrea Roli | 2003 | ACM Computing Surveys 35(3):268-308 | 4900 | — |
| `boa`✓ | `10.1007/s00500-018-3102-4` | journal-article | Sankalap Arora; Satvir Singh | 2019 | Soft Computing 23(3):715-734 | 1923 | — |
| `book.back1996` | `10.1093/oso/9780195099713.001.0001` | edited-book | Thomas Bäck | 1996 | Oxford University Press | 5461 | — |
| `boussaid` | `10.1016/j.ins.2013.02.041` | journal-article | Ilhem Boussaïd; Julien Lepagnot; Patrick Siarry | 2013 | Information Sciences 237:82-117 | 2087 | — |
| `brown.orig` | `10.1016/B978-0-12-148950-2.50013-4` | book-chapter | Kenneth M. Brown | 1973 | Numerical Solution of Systems of Nonlinear Algebraic Equations:281-348 | 29 | — |
| `bso`✓ | `10.1007/978-3-642-21515-5_36` | book-chapter | Yuhui Shi | 2011 | Lecture Notes in Computer Science:303-309 | 892 | — |
| `burke2013` | `10.1057/jors.2013.71` | journal-article | Edmund K Burke; Michel Gendreau; Matthew Hyde et al. | 2013 | Journal of the Operational Research Society 64(12):1695-1724 | 1506 | — |
| `caco`✓ | `10.1007/3-540-58484-6_269` | book-chapter | Mitchell A. Potter; Kenneth A. Jong | 1994 | Lecture Notes in Computer Science:249-257 | 1726 | — |
| `cem.97`✓ | `10.1016/S0377-2217(96)00385-2` | journal-article | Reuven Y. Rubinstein | 1997 | European Journal of Operational Research 99(1):89-112 | 922 | — |
| `cem.99` | `10.1023/A:1010091220143` | journal-article | Reuven Rubinstein | 1999 | Methodology And Computing In Applied Probability 1(2):127-190 | 1407 | — |
| `cem.book` | `10.1007/978-1-4757-4321-0` | book | Reuven Y. Rubinstein; Dirk P. Kroese | 2004 | Springer (Information Science and Statistics) | 994 | — |
| `cfo`✓ | `10.2528/PIER07082403` | journal-article | Richard A. Formato | 2007 | Progress In Electromagnetics Research 77:425-491 | 585 | — |
| `ch.coello2002` | `10.1016/S0045-7825(01)00323-1` | journal-article | Carlos A Coello Coello | 2002 | Computer Methods in Applied Mechanics and Engineering 191(11-12):1245-1287 | 2719 | — |
| `ch.deb2000` | `10.1016/S0045-7825(99)00389-8` | journal-article | Kalyanmoy Deb | 2000 | Computer Methods in Applied Mechanics and Engineering 186(2-4):311-338 | 4469 | — |
| `ch.echt` | `10.1109/TEVC.2009.2033582` | journal-article | R Mallipeddi; Ponnuthurai N Suganthan | 2010 | IEEE Transactions on Evolutionary Computation 14(4):561-579 | 495 | — |
| `ch.epscon` | `10.1109/CEC.2006.1688283` | proceedings-article | T. Takahama; S. Sakai | 2006 | 2006 IEEE International Conference on Evolutionary Computation:1-8 | 581 | — |
| `ch.lemonge` | `10.1002/nme.899` | journal-article | Afonso C. C. Lemonge; Helio J. C. Barbosa | 2004 | International Journal for Numerical Methods in Engineering 59(5):703-736 | 208 | — |
| `ch.mezura` | `10.1109/TEVC.2004.836819` | journal-article | E. Mezura-Montes; C.A.C. Coello | 2005 | IEEE Transactions on Evolutionary Computation 9(1):1-17 | 616 | — |
| `ch.runarsson` | `10.1109/4235.873238` | journal-article | T.P. Runarsson; Xin Yao | 2000 | IEEE Transactions on Evolutionary Computation 4(3):284-294 | 1962 | — |
| `ch.survey2011` | `10.1016/j.swevo.2011.10.001` | journal-article | Efrén Mezura-Montes; Carlos A. Coello Coello | 2011 | Swarm and Evolutionary Computation 1(4):173-194 | 1262 | — |
| `clonal`✓ | `10.1109/TEVC.2002.1011539` | journal-article | L.N. de Castro; F.J. Von Zuben | 2002 | IEEE Transactions on Evolutionary Computation 6(3):239-251 | 2438 | — |
| `cma.1994` | `10.1162/evco.1994.2.4.369` | journal-article | Andreas Ostermeier; Andreas Gawelczyk; Nikolaus Hansen | 1994 | Evolutionary Computation 2(4):369-380 | 228 | — |
| `cma.2001`✓ | `10.1162/106365601750190398` | journal-article | Nikolaus Hansen; Andreas Ostermeier | 2001 | Evolutionary Computation 9(2):159-195 | 6045 | — |
| `cma.2003` | `10.1162/106365603321828970` | journal-article | Nikolaus Hansen; Sibylle D. Müller; Petros Koumoutsakos | 2003 | Evolutionary Computation 11(1):1-18 | 3205 | — |
| `cma.bbob31` | `10.1145/1830761.1830790` | proceedings-article | Nikolaus Hansen; Anne Auger; Raymond Ros et al. | 2010 | Proceedings of the 12th annual conference companion on Genetic and evolutionary computation:1689-1696 | 567 | — |
| `cma.bipop` | `10.1145/1570256.1570333` | proceedings-article | Nikolaus Hansen | 2009 | Proceedings of the 11th Annual Conference Companion on Genetic and Evolutionary Computation Conference: Late Breaking Papers:2389-2396 | 415 | — |
| `cma.cmsa` | `10.1007/978-3-540-87700-4_13` | book-chapter | Hans-Georg Beyer; Bernhard Sendhoff | 2008 | Parallel Problem Solving from Nature - PPSN X, Lecture Notes in Computer Science 5199:123-132 | 164 | — |
| `cma.coco` | `10.1080/10556788.2020.1808977` | journal-article | Nikolaus Hansen; Anne Auger; Raymond Ros et al. | 2021 | Optimization Methods and Software 36(1):114-144 | 881 | — |
| `cma.ipop` | `10.1109/CEC.2005.1554902` | proceedings-article | A. Auger; N. Hansen | 2005 | 2005 IEEE Congress on Evolutionary Computation 2:1769-1776 | 1237 | — |
| `cma.sep` | `10.1007/978-3-540-87700-4_30` | book-chapter | Raymond Ros; Nikolaus Hansen | 2008 | Parallel Problem Solving from Nature - PPSN X, Lecture Notes in Computer Science 5199:296-305 | 397 | — |
| `cma.sep2017` | `10.1109/TEVC.2017.2680320` | journal-article | Hans-Georg Beyer; Bernhard Sendhoff | 2017 | IEEE Transactions on Evolutionary Computation 21(5):746-759 | 134 | — |
| `cpo`✓ | `10.1016/j.knosys.2023.111257` | journal-article | Mohamed Abdel-Basset; Reda Mohamed; Mohamed Abouhawwash | 2024 | Knowledge-Based Systems 284:111257 | 772 | — |
| `cs.advances` | `10.1007/s00521-013-1367-1` | journal-article | Xin-She Yang; Suash Deb | 2014 | Neural Computing and Applications 24(1):169-174 | 1191 | — |
| `cs.orig` | `10.1109/NABIC.2009.5393690` | proceedings-article | Xin-She Yang; Suash Deb | 2009 | 2009 World Congress on Nature & Biologically Inspired Computing (NaBIC):210-214 | 7113 | — |
| `cso`✓ | `10.1109/TCYB.2014.2322602` | journal-article | Ran Cheng; Yaochu Jin | 2015 | IEEE Transactions on Cybernetics 45(2):191-204 | 1120 | — |
| `css`✓ | `10.1007/s00707-009-0270-4` | journal-article | A. Kaveh; S. Talatahari | 2010 | Acta Mechanica 213(3-4):267-289 | 1470 | — |
| `cultural` | `10.1002/9781119403111` | edited-book | Robert G. Reynolds | 2020 | Wiley (Cultural Algorithms: Principles and Applications, 2020) | 10 | — |
| `da`✓ | `10.1007/s00521-015-1920-1` | journal-article | Seyedali Mirjalili | 2016 | Neural Computing and Applications 27(4):1053-1073 | 3011 | — |
| `de`✓ | `10.1023/A:1008202821328` | journal-article | Rainer Storn; Kenneth Price | 1997 | Journal of Global Optimization 11(4):341-359 | 33589 | — |
| `de.book` | `10.1007/3-540-31306-0` | book | Kenneth V. Price; Rainer M. Storn; Jouni A. Lampinen | 2005 | Springer (Natural Computing Series) | 231 | — |
| `de.code`✓ | `10.1109/TEVC.2010.2087271` | journal-article | Yong Wang; Zixing Cai; Qingfu Zhang | 2011 | IEEE Transactions on Evolutionary Computation 15(1):55-66 | 1524 | — |
| `de.crowding`✓ | `10.1109/CEC.2004.1331058` | proceedings-article | R. Thomsen | 2004 | Proceedings of the 2004 Congress on Evolutionary Computation (IEEE Cat. No.04TH8753):1382-1389 | 526 | — |
| `de.das1` | `10.1109/TEVC.2010.2059031` | journal-article | Swagatam Das; Ponnuthurai Nagaratnam Suganthan | 2011 | IEEE Transactions on Evolutionary Computation 15(1):4-31 | 5944 | — |
| `de.das2` | `10.1016/j.swevo.2016.01.004` | journal-article | Swagatam Das; Sankha Subhra Mullick; P.N. Suganthan | 2016 | Swarm and Evolutionary Computation 27:1-30 | 1784 | — |
| `de.epsde`✓ | `10.1016/j.asoc.2010.04.024` | journal-article | R. Mallipeddi; P.N. Suganthan; Q.K. Pan et al. | 2011 | Applied Soft Computing 11(2):1679-1696 | 1447 | — |
| `de.jade`✓ | `10.1109/TEVC.2009.2014613` | journal-article | Jingqiao Zhang; A.C. Sanderson | 2009 | IEEE Transactions on Evolutionary Computation 13(5):945-958 | 4110 | — |
| `de.jde`✓ | `10.1109/TEVC.2006.872133` | journal-article | Janez Brest; Sao Greiner; Borko Boskovic et al. | 2006 | IEEE Transactions on Evolutionary Computation 10(6):646-657 | 3363 | — |
| `de.lshade`✓ | `10.1109/CEC.2014.6900380` | proceedings-article | Ryoji Tanabe; Alex S. Fukunaga | 2014 | 2014 IEEE Congress on Evolutionary Computation (CEC):1658-1665 | 2362 | — |
| `de.mdepbx`✓ | `10.1109/TSMCB.2011.2167966` | journal-article | S. M. Islam; S. Das; S. Ghosh et al. | 2012 | IEEE Transactions on Systems, Man, and Cybernetics, Part B (Cybernetics) 42(2):482-500 | 642 | — |
| `de.mezura2006` | `10.1145/1143997.1144086` | proceedings-article | Efrñn Mezura-Montes; Jesús Velázquez-Reyes; Carlos A. Coello Coello | 2006 | Proceedings of the 8th annual conference on Genetic and evolutionary computation:485-492 | 653 | — |
| `de.nafips` | `10.1109/NAFIPS.1996.534789` | proceedings-article | R. Storn | 1996 | Proceedings of North American Fuzzy Information Processing:519-523 | 1086 | — |
| `de.neri` | `10.1007/s10462-009-9137-2` | journal-article | Ferrante Neri; Ville Tirronen | 2010 | Artificial Intelligence Review 33(1-2):61-106 | 1022 | — |
| `de.ronkkonen` | `10.1109/CEC.2005.1554725` | proceedings-article | J. Ronkkonen; S. Kukkonen; K.V. Price | 2005 | 2005 IEEE Congress on Evolutionary Computation 1:506-513 | 623 | — |
| `de.sade`✓ | `10.1109/TEVC.2008.927706` | journal-article | A.K. Qin; V.L. Huang; P.N. Suganthan | 2009 | IEEE Transactions on Evolutionary Computation 13(2):398-417 | 3904 | — |
| `de.shade`✓ | `10.1109/CEC.2013.6557555` | proceedings-article | Ryoji Tanabe; Alex Fukunaga | 2013 | 2013 IEEE Congress on Evolutionary Computation:71-78 | 1961 | — |
| `direct`✓ | `10.1007/BF00941892` | journal-article | D. R. Jones; C. D. Perttunen; B. E. Stuckman | 1993 | Journal of Optimization Theory and Applications 79(1):157-181 | 2448 | — |
| `eda.boa`✓ | `10.1162/106365600750078808` | journal-article | Martin Pelikan; David E. Goldberg; Erick Cantú-Paz | 2000 | Evolutionary Computation 8(3):311-340 | 315 | — |
| `eda.book`✓ | `10.1007/978-1-4615-1539-5` | book | Pedro Larrañaga; Jose A. Lozano | 2002 | Kluwer Academic Publishers | 1114 | — |
| `eda.cga`✓ | `10.1109/4235.797971` | journal-article | G.R. Harik; F.G. Lobo; D.E. Goldberg | 1999 | IEEE Transactions on Evolutionary Computation 3(4):287-297 | 1025 | — |
| `eda.pp1` | `10.1007/3-540-61723-X_982` | book-chapter | H. Mühlenbein; G. Paaß | 1996 | Parallel Problem Solving from Nature - PPSN IV, Lecture Notes in Computer Science 1141:178-187 | 1336 | — |
| `eda.pp2`✓ | `10.1007/3-540-61723-X_983` | book-chapter | H. Mühlenbein; J. Bendisch; H. -M. Voigt | 1996 | Parallel Problem Solving from Nature - PPSN IV, Lecture Notes in Computer Science 1141:188-197 | 56 | — |
| `eda.survey`✓ | `10.1023/A:1013500812258` | journal-article | Martin Pelikan; David E. Goldberg; Fernando G. Lobo | 2002 | Computational Optimization and Applications 21(1):5-20 | 692 | — |
| `eda.umda` | `10.1162/evco.1997.5.3.303` | journal-article | Heinz Mühlenbein | 1997 | Evolutionary Computation 5(3):303-346 | 555 | — |
| `eho`✓ | `10.1504/IJBIC.2016.081335` | journal-article | Gai Ge Wang; Suash Deb; Xiao Zhi Gao et al. | 2016 | International Journal of Bio-Inspired Computation 8(6):394 | 338 | — |
| `eiben2002` | `10.1109/CEC.2002.1006991` | proceedings-article | A.E. Eiben; M. Jelasity | 2002 | Proceedings of the 2002 Congress on Evolutionary Computation. CEC'02 (Cat. No.02TH8600):582-587 vol.1 | 135 | — |
| `ela2011` | `10.1145/2001576.2001690` | proceedings-article | Olaf Mersmann; Bernd Bischl; Heike Trautmann et al. | 2011 | Proceedings of the 13th annual conference on Genetic and evolutionary computation:829-836 | 551 | — |
| `em`✓ | `10.1023/A:1022452626305` | journal-article | Ş İlker Birbil; Shu-Chering Fang | 2003 | Journal of Global Optimization 25(3):263-282 | 836 | — |
| `engelbrecht` | `10.1002/9780470512517` | monograph | Andries P. Engelbrecht | 2007 | Wiley (2nd ed.) | 2701 | — |
| `eo`✓ | `10.1016/j.knosys.2019.105190` | journal-article | Afshin Faramarzi; Mohammad Heidarinejad; Brent Stephens et al. | 2020 | Knowledge-Based Systems 191:105190 | 2546 | — |
| `ep.fep`✓ | `10.1109/4235.771163` | journal-article | Xin Yao; Yong Liu; Guangming Lin | 1999 | IEEE Transactions on Evolutionary Computation 3(2):82-102 | 4194 | — |
| `epo`✓ | `10.1016/j.knosys.2018.06.001` | journal-article | Gaurav Dhiman; Vijay Kumar | 2018 | Knowledge-Based Systems 159:20-50 | 751 | — |
| `es.back`✓ | `10.1162/evco.1993.1.1.1` | journal-article | Thomas Bäck; Hans-Paul Schwefel | 1993 | Evolutionary Computation 1(1):1-23 | 2561 | — |
| `es.beyer`✓ | `10.1023/A:1015059928466` | journal-article | Hans-Georg Beyer; Hans-Paul Schwefel | 2002 | Natural Computing 1(1):3-52 | 3590 | — |
| `es.schwefel1977` | `10.1007/978-3-0348-5927-1` | book | Hans-Paul Schwefel | 1977 | Birkhäuser Basel (Interdisciplinary Systems Research, vol. 26) | 616 | — |
| `fa.ijbic` | `10.1504/IJBIC.2010.032124` | journal-article | Xin She Yang | 2010 | International Journal of Bio-Inspired Computation 2(2):78 | 3087 | — |
| `fa.levy` | `10.1007/978-1-84882-983-1_15` | book-chapter | Xin-She Yang | 2010 | Research and Development in Intelligent Systems XXVI:209-218 | 1084 | — |
| `fa.orig` | `10.1007/978-3-642-04944-6_14` | book-chapter | Xin-She Yang | 2009 | Lecture Notes in Computer Science:169-178 | 4955 | — |
| `fep.orig` | `10.1109/4235.771163` | journal-article | Xin Yao; Yong Liu; Guangming Lin | 1999 | IEEE Transactions on Evolutionary Computation 3(2):82-102 | 4194 | — |
| `fpa`✓ | `10.1007/978-3-642-32894-7_27` | book-chapter | Xin-She Yang | 2012 | Unconventional Computation and Natural Computation (UCNC 2012), Lecture Notes in Computer Science 7445:240-249 | 2599 | — |
| `freesearch`✓ | `10.1016/j.ins.2004.09.001` | journal-article | Kalin Penev; Guy Littlefair | 2005 | Information Sciences 172(1-2):173-193 | 99 | — |
| `fss`✓ | `10.1109/ICSMC.2008.4811695` | proceedings-article | Carmelo J. A. Bastos Filho; Fernando B. de Lima Neto; Anthony J. C. C. Lins et al. | 2008 | 2008 IEEE International Conference on Systems, Man and Cybernetics:2646-2651 | 272 | — |
| `ga.aga`✓ | `10.1109/21.286385` | journal-article | M. Srinivas; L.M. Patnaik | 1994 | IEEE Transactions on Systems, Man, and Cybernetics 24(4):656-667 | 2805 | — |
| `ga.blx`✓ | `10.1016/B978-0-08-094832-4.50018-0` | book-chapter | Larry J. Eshelman; J. David Schaffer | 1993 | Foundations of Genetic Algorithms:187-202 | 1935 | — |
| `ga.cellular`✓ | `10.1007/978-0-387-77610-1` | book | Enrique Alba; Bernabé Dorronsoro | 2008 | Springer US | 196 | — |
| `ga.chc`✓ | `10.1016/B978-0-08-050684-5.50020-3` | book-chapter | Larry J. Eshelman | 1991 | Foundations of Genetic Algorithms:265-283 | 1130 | — |
| `ga.eiben` | `10.1007/978-3-662-44874-8` | book | A.E. Eiben; J.E. Smith | 2015 | Springer (Natural Computing Series, 2nd ed.) | 1565 | — |
| `ga.herrera` | `10.1002/int.10091` | journal-article | F. Herrera; M. Lozano; A. M. Sánchez | 2003 | International Journal of Intelligent Systems 18(3):309-338 | 438 | — |
| `ga.holland` | `10.7551/mitpress/1090.001.0001` | monograph | John H. Holland | 1992 | The MIT Press | 20816 | — |
| `ga.holland.orig` | `10.7551/mitpress/1090.001.0001` | monograph | John H. Holland | 1992 | The MIT Press | 20816 | — |
| `ga.island`✓ | `10.1007/978-1-4615-4369-5` | book | Erick Cantú-Paz | 2000 | Springer US | 827 | — |
| `ga.koza`✓ | `10.1007/BF00175355` | journal-article | JohnR. Koza | 1994 | Statistics and Computing 4(2):87-112 | 2258 | — |
| `ga.michalewicz` | `10.1007/978-3-662-03315-9` | book | Zbigniew Michalewicz | 1996 | Springer (3rd ed.) | 7359 | — |
| `ga.nsga2`✓ | `10.1109/4235.996017` | journal-article | K. Deb; A. Pratap; S. Agarwal et al. | 2002 | IEEE Transactions on Evolutionary Computation 6(2):182-197 | 57777 | — |
| `ga.sareni` | `10.1109/4235.735432` | journal-article | B. Sareni; L. Krahenbuhl | 1998 | IEEE Transactions on Evolutionary Computation 2(3):97-106 | 657 | — |
| `ga.sb2007` | `10.1145/1276958.1277190` | proceedings-article | Kalyanmoy Deb; Karthik Sindhya; Tatsuya Okabe | 2007 | Proceedings of the 9th annual conference on Genetic and evolutionary computation:1187-1194 | 466 | — |
| `ga.sbasa` | `10.1162/106365601750190406` | journal-article | Kalyanmoy Deb; Hans-Georg Beyer | 2001 | Evolutionary Computation 9(2):197-221 | 458 | — |
| `ga.select` | `10.1016/B978-0-08-050684-5.50008-2` | book-chapter | David E. Goldberg; Kalyanmoy Deb | 1991 | Foundations of Genetic Algorithms:69-93 | 3204 | — |
| `ga.tsp`✓ | `10.1023/A:1006529012972` | journal-article | P. Larrañaga; C.M.H. Kuijpers; R.H. Murga et al. | 1999 | Artificial Intelligence Review 13(2):129-170 | 1061 | — |
| `ga.undx` | `10.1007/978-3-642-18965-4_8` | book-chapter | Isao Ono; Hajime Kita; Shigenobu Kobayashi | 2003 | Natural Computing Series (Springer), Real-Coded Genetic Algorithms:213-237 | 96 | — |
| `garcia2009` | `10.1007/s10732-008-9080-4` | journal-article | Salvador García; Daniel Molina; Manuel Lozano et al. | 2009 | Journal of Heuristics 15(6):617-644 | 1873 | — |
| `gls`✓ | `10.1016/S0377-2217(98)00099-X` | journal-article | Christos Voudouris; Edward Tsang | 1999 | European Journal of Operational Research 113(2):469-499 | 546 | — |
| `goa`✓ | `10.1016/j.advengsoft.2017.01.004` | journal-article | Shahrzad Saremi; Seyedali Mirjalili; Andrew Lewis | 2017 | Advances in Engineering Software 105:30-47 | 2968 | — |
| `gp.goldstein` | `10.1090/S0025-5718-1971-0312365-X` | journal-article | A. A. Goldstein; J. F. Price | 1971 | Mathematics of Computation 25(115):569-574 | 188 | — |
| `grasp`✓ | `10.1007/BF01096763` | journal-article | Thomas A. Feo; Mauricio G. C. Resende | 1995 | Journal of Global Optimization 6(2):109-133 | 3431 | — |
| `griewank.orig` | `10.1007/BF00933356` | journal-article | A. O. Griewank | 1981 | Journal of Optimization Theory and Applications 34(1):11-39 | 464 | — |
| `gsa`✓ | `10.1016/j.ins.2009.03.004` | journal-article | Esmat Rashedi; Hossein Nezamabadi-pour; Saeid Saryazdi | 2009 | Information Sciences 179(13):2232-2248 | 8079 | — |
| `gsa.binary` | `10.1007/s11047-009-9175-3` | journal-article | Esmat Rashedi; Hossein Nezamabadi-pour; Saeid Saryazdi | 2010 | Natural Computing 9(3):727-745 | 784 | — |
| `gsat` | `10.1090/dimacs/026/25` | book-chapter | Bart Selman; Henry Kautz; Bram Cohen | 1996 | DIMACS Series in Discrete Mathematics and Theoretical Computer Science:521-531 | 530 | — |
| `gso`✓ | `10.1007/s11721-008-0021-5` | journal-article | K. N. Krishnanand; D. Ghose | 2009 | Swarm Intelligence 3(2):87-124 | 495 | — |
| `gto`✓ | `10.1002/int.22535` | journal-article | Benyamin Abdollahzadeh; Farhad Soleimanian Gharehchopogh; Seyedali Mirjalili | 2021 | International Journal of Intelligent Systems 36(10):5887-5958 | 1168 | — |
| `gwo`✓ | `10.1016/j.advengsoft.2013.12.007` | journal-article | Seyedali Mirjalili; Seyed Mohammad Mirjalili; Andrew Lewis | 2014 | Advances in Engineering Software 69:46-61 | 22964 | — |
| `handbook2010` | `10.1007/978-1-4419-1665-5` | book | Michel Gendreau; Jean-Yves Potvin | 2010 | Springer | 1277 | — |
| `handbook2019` | `10.1007/978-3-319-91086-4` | book | Michel Gendreau; Jean-Yves Potvin | 2019 | Springer | 267 | `10.1007/978-3-319-91086-4_19` (book-chapter) |
| `hbo`✓ | `10.1016/j.eswa.2020.113702` | journal-article | Qamar Askari; Mehreen Saeed; Irfan Younas | 2020 | Expert Systems with Applications 161:113702 | 399 | — |
| `hho`✓ | `10.1016/j.future.2019.02.028` | journal-article | Ali Asghar Heidari; Seyedali Mirjalili; Hossam Faris et al. | 2019 | Future Generation Computer Systems 97:849-872 | 7122 | — |
| `hooke`✓ | `10.1145/321062.321069` | journal-article | Robert Hooke; T. A. Jeeves | 1961 | Journal of the ACM 8(2):212-229 | 5141 | — |
| `hooker1995` | `10.1007/BF02430364` | journal-article | J. N. Hooker | 1995 | Journal of Heuristics 1(1):33-42 | 560 | — |
| `hs.orig` | `10.1177/003754970107600201` | journal-article | Zong Woo Geem; Joong Hoon Kim; G.V. Loganathan | 2001 | SIMULATION 76(2):60-68 | 6914 | — |
| `ica`✓ | `10.1109/CEC.2007.4425083` | proceedings-article | Esmaeil Atashpaz-Gargari; Caro Lucas | 2007 | 2007 IEEE Congress on Evolutionary Computation:4661-4667 | 2962 | — |
| `ils.2003`✓ | `10.1007/0-306-48056-5_11` | book-chapter | Helena R. Lourenço; Olivier C. Martin; Thomas Stützle | 2003 | Handbook of Metaheuristics (Springer), International Series in Operations Research & Management Science 57:320-353 | 747 | — |
| `ils.2010` | `10.1007/978-1-4419-1665-5_12` | book-chapter | Helena R. Lourenço; Olivier C. Martin; Thomas Stützle | 2010 | Handbook of Metaheuristics, 2nd ed. (Springer):363-397 | 658 | — |
| `irace` | `10.1016/j.orp.2016.09.002` | journal-article | Manuel López-Ibáñez; Jérémie Dubois-Lacoste; Leslie Pérez Cáceres et al. | 2016 | Operations Research Perspectives 3:43-58 | 2220 | — |
| `iwd`✓ | `10.1108/17563780810874717` | journal-article | Hamed Shah‐Hosseini | 2008 | International Journal of Intelligent Computing and Cybernetics 1(2):193-212 | 195 | — |
| `iwo`✓ | `10.1016/j.ecoinf.2006.07.003` | journal-article | A.R. Mehrabian; C. Lucas | 2006 | Ecological Informatics 1(4):355-366 | 1537 | — |
| `jaya`✓ | `10.5267/j.ijiec.2015.8.004` | journal-article | R. Venkata Rao | 2016 | International Journal of Industrial Engineering Computations 7(1):19-34 | 2528 | — |
| `johnson2002` | `10.1090/dimacs/059/11` | book-chapter | David Johnson | 2002 | DIMACS Series in Discrete Mathematics and Theoretical Computer Science:215-250 | 245 | — |
| `kerschke2019` | `10.1162/evco_a_00236` | journal-article | Pascal Kerschke; Heike Trautmann | 2019 | Evolutionary Computation 27(1):99-127 | 243 | — |
| `kh`✓ | `10.1016/j.cnsns.2012.05.010` | journal-article | Amir Hossein Gandomi; Amir Hossein Alavi | 2012 | Communications in Nonlinear Science and Numerical Simulation 17(12):4831-4845 | 2033 | — |
| `knapsack.book` | `10.1007/978-3-540-24777-7` | book | Hans Kellerer; Ulrich Pferschy; David Pisinger | 2004 | Springer | 2312 | — |
| `knapsack.dantzig` | `10.1287/opre.5.2.266` | journal-article | George B. Dantzig | 1957 | Operations Research 5(2):266-288 | 1244 | — |
| `levy.mantegna` | `10.1103/PhysRevE.49.4677` | journal-article | Rosario Nunzio Mantegna | 1994 | Physical Review E 49(5):4677-4683 | 1021 | — |
| `levy.pav` | `10.1016/j.jcp.2007.06.008` | journal-article | Ilya Pavlyukevich | 2007 | Journal of Computational Physics 226(2):1830-1844 | 739 | — |
| `lhs` | `10.1080/00401706.1979.10489755` | journal-article | M. D. McKay; R. J. Beckman; W. J. Conover | 1979 | Technometrics 21(2):239-245 | 10708 | — |
| `llm.funsearch` | `10.1038/s41586-023-06924-6` | journal-article | Bernardino Romera-Paredes; Mohammadamin Barekatain; Alexander Novikov et al. | 2024 | Nature 625(7995):468-475 | 2947 | — |
| `lobo2007` | `10.1007/978-3-540-69432-8` | book | Fernando G. Lobo; Cláudio F. Lima; Zbigniew Michalewicz | 2007 | Springer | 311 | — |
| `lones2020` | `10.1007/s42979-019-0050-8` | journal-article | Michael A. Lones | 2020 | SN Computer Science 1(1) | 105 | — |
| `ma.2010` | `10.1007/978-1-4419-1665-5_6` | book-chapter | Pablo Moscato; Carlos Cotta | 2010 | Handbook of Metaheuristics, 2nd ed. (Springer):141-183 | 163 | — |
| `ma.kerasnogor2005` | `10.1109/TEVC.2005.850260` | journal-article | N. Krasnogor; J. Smith | 2005 | IEEE Transactions on Evolutionary Computation 9(5):474-488 | 831 | — |
| `ma.neri2012`✓ | `10.1016/j.swevo.2011.11.003` | journal-article | Ferrante Neri; Carlos Cotta | 2012 | Swarm and Evolutionary Computation 2:1-14 | 817 | — |
| `ma.ong2010` | `10.1109/MCI.2010.936309` | journal-article | Yew-Soon Ong; Meng Lim; Xianshun Chen | 2010 | IEEE Computational Intelligence Magazine 5(2):24-31 | 472 | — |
| `ma500` | `10.1016/j.swevo.2023.101248` | journal-article | Zhongqiang Ma; Guohua Wu; Ponnuthurai Nagaratnam Suganthan et al. | 2023 | Swarm and Evolutionary Computation 77:101248 | 257 | — |
| `malan2013` | `10.1016/j.ins.2013.04.015` | journal-article | Katherine M. Malan; Andries P. Engelbrecht | 2013 | Information Sciences 241:148-163 | 350 | — |
| `mfo`✓ | `10.1016/j.knosys.2015.07.006` | journal-article | Seyedali Mirjalili | 2015 | Knowledge-Based Systems 89:228-249 | 4960 | — |
| `mo.coellobook` | `10.1007/978-1-4757-5184-0` | book | Carlos A. Coello Coello; David A. Van Veldhuizen; Gary B. Lamont | 2002 | Genetic Algorithms and Evolutionary Computation | 2745 | — |
| `mo.demo`✓ | `10.1007/978-3-540-31880-4_36` | book-chapter | Tea Robič; Bogdan Filipič | 2005 | Parallel Problem Solving from Nature - PPSN VIII, Lecture Notes in Computer Science 3242:520-533 | 653 | — |
| `mo.ibea` | `10.1007/978-3-540-30217-9_84` | book-chapter | Eckart Zitzler; Simon Künzli | 2004 | Parallel Problem Solving from Nature - PPSN VIII, Lecture Notes in Computer Science 3242:832-842 | 2777 | — |
| `mo.moead`✓ | `10.1109/TEVC.2007.892759` | journal-article | Qingfu Zhang; Hui Li | 2007 | IEEE Transactions on Evolutionary Computation 11(6):712-731 | 11341 | — |
| `mo.mopso`✓ | `10.1109/TEVC.2004.826067` | journal-article | C.A.C. Coello; G.T. Pulido; M.S. Lechuga | 2004 | IEEE Transactions on Evolutionary Computation 8(3):256-279 | 4897 | — |
| `mo.nsga3`✓ | `10.1109/TEVC.2013.2281535` | journal-article | Kalyanmoy Deb; Himanshu Jain | 2014 | IEEE Transactions on Evolutionary Computation 18(4):577-601 | 8340 | — |
| `mo.smsemoa`✓ | `10.1016/j.ejor.2006.08.008` | journal-article | Nicola Beume; Boris Naujoks; Michael Emmerich | 2007 | European Journal of Operational Research 181(3):1653-1669 | 2418 | — |
| `mo.spea`✓ | `10.1109/4235.797969` | journal-article | E. Zitzler; L. Thiele | 1999 | IEEE Transactions on Evolutionary Computation 3(4):257-271 | 10154 | — |
| `mo.zdt2000` | `10.1162/106365600568202` | journal-article | Eckart Zitzler; Kalyanmoy Deb; Lothar Thiele | 2000 | Evolutionary Computation 8(2):173-195 | 6547 | — |
| `mpa`✓ | `10.1016/j.eswa.2020.113377` | journal-article | Afshin Faramarzi; Mohammad Heidarinejad; Seyedali Mirjalili et al. | 2020 | Expert Systems with Applications 152:113377 | 2681 | — |
| `multistart` | `10.1016/j.ejor.2012.10.012` | journal-article | Rafael Martí; Mauricio G.C. Resende; Celso C. Ribeiro | 2013 | European Journal of Operational Research 226(1):1-8 | 243 | — |
| `mvo`✓ | `10.1007/s00521-015-1870-7` | journal-article | Seyedali Mirjalili; Seyed Mohammad Mirjalili; Abdolreza Hatamlou | 2016 | Neural Computing and Applications 27(2):495-513 | 3185 | — |
| `neldermead`✓ | `10.1093/comjnl/7.4.308` | journal-article | J. A. Nelder; R. Mead | 1965 | The Computer Journal 7(4):308-313 | 35125 | — |
| `nes.cec08` | `10.1109/CEC.2008.4631255` | proceedings-article | Daan Wierstra; Tom Schaul; Jan Peters et al. | 2008 | 2008 IEEE Congress on Evolutionary Computation (IEEE World Congress on Computational Intelligence):3381-3387 | 420 | — |
| `nes.schaul` | `10.1145/2001576.2001692` | proceedings-article | Tom Schaul; Tobias Glasmachers; Jürgen Schmidhuber | 2011 | Proceedings of the 13th annual conference on Genetic and evolutionary computation:845-852 | 223 | — |
| `nes.sepnas` | `10.1145/1569901.1569976` | proceedings-article | Yi Sun; Daan Wierstra; Tom Schaul et al. | 2009 | Proceedings of the 11th Annual conference on Genetic and evolutionary computation:539-546 | 148 | — |
| `nes.xnes`✓ | `10.1145/1830483.1830557` | proceedings-article | Tobias Glasmachers; Tom Schaul; Sun Yi et al. | 2010 | Proceedings of the 12th annual conference on Genetic and evolutionary computation:393-400 | 277 | — |
| `nfl` | `10.1109/4235.585893` | journal-article | D.H. Wolpert; W.G. Macready | 1997 | IEEE Transactions on Evolutionary Computation 1(1):67-82 | 17372 | — |
| `ngo`✓ | `10.1038/s41598-022-14225-7` | journal-article | Mohammad Dehghani; Eva Trojovská; Pavel Trojovský | 2022 | Scientific Reports 12(1) | 308 | — |
| `np.adams` | `10.1287/mnsc.34.3.391` | journal-article | Joseph Adams; Egon Balas; Daniel Zawack | 1988 | Management Science 34(3):391-401 | 1892 | — |
| `np.binpacking` | `10.1007/978-0-387-30162-4_49` | book-chapter | David S. Johnson | 2008 | Encyclopedia of Algorithms (Springer):1-99 | 2 | — |
| `np.bui` | `10.1016/0020-0190(92)90140-Q` | journal-article | Thang Nguyen Bui; Curt Jones | 1992 | Information Processing Letters 42(3):153-159 | 430 | — |
| `np.cook` | `10.1145/800157.805047` | proceedings-article | Stephen A. Cook | 1971 | Proceedings of the third annual ACM symposium on Theory of computing  - STOC '71:151-158 | 9325 | — |
| `np.croes` | `10.1287/opre.6.6.791` | journal-article | G. A. Croes | 1958 | Operations Research 6(6):791-812 | 2143 | — |
| `np.dimacs26` | `10.1090/dimacs/026` | monograph | David S. Johnson; Michael A. Trick | 1996 | AMS (DIMACS Series in Discrete Mathematics and Theoretical Computer Science, vol. 26) | 667 | — |
| `np.flowshop` | `10.1002/nav.3800010110` | journal-article | S. M. Johnson | 1954 | Naval Research Logistics Quarterly 1(1):61-68 | 3910 | — |
| `np.gilbert` | `10.1214/aoms/1177706098` | journal-article | E. N. Gilbert | 1959 | The Annals of Mathematical Statistics 30(4):1141-1144 | 2046 | — |
| `np.jobshop` | `10.1287/moor.1.2.117` | journal-article | M. R. Garey; D. S. Johnson; Ravi Sethi | 1976 | Mathematics of Operations Research 1(2):117-129 | 3196 | — |
| `np.johnson1974` | `10.1016/S0022-0000(74)80044-9` | journal-article | David S. Johnson | 1974 | Journal of Computer and System Sciences 9(3):256-278 | 2452 | — |
| `np.karp1972` | `10.1007/978-1-4684-2001-2_9` | book-chapter | Richard M. Karp | 1972 | Complexity of Computer Computations:85-103 | 16276 | — |
| `np.kl` | `10.1002/j.1538-7305.1970.tb01770.x` | journal-article | B. W. Kernighan; S. Lin | 1970 | Bell System Technical Journal 49(2):291-307 | 6178 | — |
| `np.korf` | `10.1016/S0004-3702(98)00086-1` | journal-article | Richard E. Korf | 1998 | Artificial Intelligence 106(2):181-203 | 283 | — |
| `np.labs` | `10.1109/TIT.1977.1055653` | journal-article | M. Golay | 1977 | IEEE Transactions on Information Theory 23(1):43-51 | 248 | — |
| `np.lk` | `10.1287/opre.21.2.498` | journal-article | S. Lin; B. W. Kernighan | 1973 | Operations Research 21(2):498-516 | 4768 | — |
| `np.lkh` | `10.1016/S0377-2217(99)00284-2` | journal-article | Keld Helsgaun | 2000 | European Journal of Operational Research 126(1):106-130 | 2172 | — |
| `np.maxcut` | `10.1016/0304-3975(76)90059-1` | journal-article | M.R. Garey; D.S. Johnson; L. Stockmeyer | 1976 | Theoretical Computer Science 1(3):237-267 | 2700 | — |
| `np.maxsat` | `10.1016/S1571-0661(04)80663-7` | journal-article | Hantao Zhang; Haiou Shen; Felip Manyà | 2003 | Electronic Notes in Theoretical Computer Science 86(1):190-203 | 48 | — |
| `np.nqueens` | `10.1016/j.disc.2007.12.043` | journal-article | Jordan Bell; Brett Stevens | 2009 | Discrete Mathematics 309(1):1-31 | 255 | — |
| `np.qap` | `10.2307/1907742` | journal-article | Tjalling C. Koopmans; Martin Beckmann | 1957 | Econometrica 25(1):53 | 2843 | — |
| `np.qaplib` | `10.1023/A:1008293323270` | journal-article | Rainer E. Burkard; Stefan E. Karisch; Franz Rendl | 1997 | Journal of Global Optimization 10(4):391-403 | 755 | — |
| `np.qapsurvey` | `10.1007/978-1-4613-0303-9_27` | book-chapter | Rainer E. Burkard; Eranda Çela; Panos M. Pardalos et al. | 1998 | Handbook of Combinatorial Optimization (Springer):1713-1809 | 320 | — |
| `np.qkp` | `10.1007/BFB0120892` | book-chapter | G. Gallo; P. L. Hammer; B. Simeone | 1980 | Mathematical Programming Studies 12 (Springer):132-149 | 348 | — |
| `np.randomkeys` | `10.1287/ijoc.6.2.154` | journal-article | James C. Bean | 1994 | ORSA Journal on Computing 6(2):154-160 | 1769 | — |
| `np.sched` | `10.1016/S0927-0507(05)80189-6` | book-chapter | Eugene L. Lawler; Jan Karel Lenstra; Alexander H.G. Rinnooy Kan et al. | 1993 | Handbooks in Operations Research and Management Science:445-522 | 1248 | — |
| `np.taillard` | `10.1016/0377-2217(93)90182-M` | journal-article | E. Taillard | 1993 | European Journal of Operational Research 64(2):278-285 | 2935 | — |
| `np.tsp` | `10.1287/opre.2.4.393` | journal-article | G. Dantzig; R. Fulkerson; S. Johnson | 1954 | Journal of the Operations Research Society of America 2(4):393-410 | 2823 | — |
| `np.tsplib` | `10.1287/ijoc.3.4.376` | journal-article | Gerhard Reinelt | 1991 | ORSA Journal on Computing 3(4):376-384 | 3362 | — |
| `np.vrp` | `10.1287/mnsc.6.1.80` | journal-article | G. B. Dantzig; J. H. Ramser | 1959 | Management Science 6(1):80-91 | 7049 | — |
| `num.dennisschnabel` | `10.1137/1.9781611971200` | monograph | J. E. Dennis; Robert B. Schnabel | 1996 | SIAM (reprint of the Prentice-Hall 1983 edition) | 3508 | — |
| `num.dopri5` | `10.1016/0771-050X(80)90013-3` | journal-article | J.R. Dormand; P.J. Prince | 1980 | Journal of Computational and Applied Mathematics 6(1):19-26 | 4998 | — |
| `num.gaussquad` | `10.1007/BF01447341` | journal-article | Pinchas Tamir | 1993 | Interchange 24(1-2):73-86 | 5 | — |
| `num.halley` | `10.1098/rstl.1694.0009` | journal-article | William Cowper | 1694 | Philosophical Transactions of the Royal Society of London 18(208):42-44 | 2 | — |
| `num.hnw` | `10.1007/978-3-540-78862-1` | book | Ernst Hairer; Syvert P. Nørsett; Gerhard Wanner | 1993 | Springer Series in Computational Mathematics | 1319 | — |
| `num.runge1895` | `10.1007/BF01446807` | journal-article | C. Runge | 1895 | Mathematische Annalen 46(2):167-178 | 1184 | — |
| `omidvar2014` | `10.1109/TEVC.2013.2281543` | journal-article | Mohammad Nabi Omidvar; Xiaodong Li; Yi Mei et al. | 2014 | IEEE Transactions on Evolutionary Computation 18(3):378-393 | 794 | — |
| `omidvar2022a` | `10.1109/TEVC.2021.3130838` | journal-article | Mohammad Nabi Omidvar; Xiaodong Li; Xin Yao | 2022 | IEEE Transactions on Evolutionary Computation 26(5):802-822 | 195 | — |
| `omidvar2022b` | `10.1109/TEVC.2021.3130835` | journal-article | Mohammad Nabi Omidvar; Xiaodong Li; Xin Yao | 2022 | IEEE Transactions on Evolutionary Computation 26(5):823-843 | 110 | — |
| `opt.boundps`✓ | `10.1137/S1052623496300507` | journal-article | Robert Michael Lewis; Virginia Torczon | 1999 | SIAM Journal on Optimization 9(4):1082-1099 | 582 | — |
| `opt.mads2006`✓ | `10.1137/040603371` | journal-article | Charles Audet; J. E. Dennis | 2006 | SIAM Journal on Optimization 17(1):188-217 | 1573 | — |
| `opt.powell1998` | `10.1017/S0962492900002841` | journal-article | M. J. D. Powell | 1998 | Acta Numerica 7:287-336 | 727 | — |
| `osman1996` | `10.1007/BF02125421` | journal-article | Ibrahim H. Osman; Gilbert Laporte | 1996 | Annals of Operations Research 63(5):511-623 | 994 | — |
| `par.karafotias` | `10.1109/TEVC.2014.2308294` | journal-article | Giorgos Karafotias; Mark Hoogendoorn; A. E. Eiben | 2015 | IEEE Transactions on Evolutionary Computation 19(2):167-187 | 626 | — |
| `parcontrol1999` | `10.1109/4235.771166` | journal-article | A.E. Eiben; R. Hinterding; Z. Michalewicz | 1999 | IEEE Transactions on Evolutionary Computation 3(2):124-141 | 2333 | — |
| `parrot`✓ | `10.1016/j.compbiomed.2024.108064` | journal-article | Junbo Lian; Guohua Hui; Ling Ma et al. | 2024 | Computers in Biology and Medicine 172:108064 | 555 | — |
| `political`✓ | `10.1016/j.knosys.2020.105709` | journal-article | Qamar Askari; Irfan Younas; Mehreen Saeed | 2020 | Knowledge-Based Systems 195:105709 | 676 | — |
| `powell1964` | `10.1093/comjnl/7.2.155` | journal-article | M. J. D. Powell | 1964 | The Computer Journal 7(2):155-162 | 5621 | — |
| `pso.1999` | `10.1109/CEC.1999.785511` | proceedings-article | Y. Shi; R.C. Eberhart | 1999 | Proceedings of the 1999 Congress on Evolutionary Computation-CEC99 (Cat. No. 99TH8406):1945-1950 | 3284 | — |
| `pso.apso`✓ | `10.1109/TSMCB.2009.2015956` | journal-article | Zhi-Hui Zhan; Jun Zhang; Yun Li et al. | 2009 | IEEE Transactions on Systems, Man, and Cybernetics, Part B (Cybernetics) 39(6):1362-1381 | 2252 | — |
| `pso.bb`✓ | `10.1109/SIS.2003.1202251` | proceedings-article | J. Kennedy | 2003 | Proceedings of the 2003 IEEE Swarm Intelligence Symposium. SIS'03 (Cat. No.03EX706):80-87 | 804 | — |
| `pso.binary`✓ | `10.1109/ICSMC.1997.637339` | proceedings-article | J. Kennedy; R.C. Eberhart | 1997 | 1997 IEEE International Conference on Systems, Man, and Cybernetics. Computational Cybernetics and Simulation 5:4104-4108 | 4439 | — |
| `pso.clerc`✓ | `10.1109/4235.985692` | journal-article | M. Clerc; J. Kennedy | 2002 | IEEE Transactions on Evolutionary Computation 6(1):58-73 | 10011 | — |
| `pso.clercbook` | `10.1002/9780470612163` | monograph | Maurice Clerc | 2006 | Wiley-ISTE | 1564 | — |
| `pso.clpso`✓ | `10.1109/TEVC.2005.857610` | journal-article | J.J. Liang; A.K. Qin; P.N. Suganthan et al. | 2006 | IEEE Transactions on Evolutionary Computation 10(3):281-295 | 3943 | — |
| `pso.cps`✓ | `10.1109/TEVC.2004.826069` | journal-article | F. vandenBergh; A.P. Engelbrecht | 2004 | IEEE Transactions on Evolutionary Computation 8(3):225-239 | 2237 | — |
| `pso.delvalle` | `10.1109/TEVC.2007.896686` | journal-article | Y. del Valle; G.K. Venayagamoorthy; S. Mohagheghi et al. | 2008 | IEEE Transactions on Evolutionary Computation 12(2):171-195 | 2541 | — |
| `pso.fdr`✓ | `10.1109/SIS.2003.1202264` | proceedings-article | T. Peram; K. Veeramachaneni; C.K. Mohan | 2003 | Proceedings of the 2003 IEEE Swarm Intelligence Symposium. SIS'03 (Cat. No.03EX706):174-181 | 537 | — |
| `pso.fips`✓ | `10.1109/TEVC.2004.826074` | journal-article | R. Mendes; J. Kennedy; J. Neves | 2004 | IEEE Transactions on Evolutionary Computation 8(3):204-210 | 1848 | — |
| `pso.inertia` | `10.1109/ICEC.1998.699146` | proceedings-article | Y. Shi; R. Eberhart | 1998 | 1998 IEEE International Conference on Evolutionary Computation Proceedings. IEEE World Congress on Computational Intelligence (Cat. No.98TH8360):69-73 | 9957 | — |
| `pso.lbest`✓ | `10.1109/CEC.2002.1004493` | proceedings-article | J. Kennedy; R. Mendes | 2002 | Proceedings of the 2002 Congress on Evolutionary Computation. CEC'02 (Cat. No.02TH8600):1671-1676 vol.2 | 1699 | — |
| `pso.niche`✓ | `10.1016/j.amc.2006.12.066` | journal-article | R. Brits; A.P. Engelbrecht; F. van den Bergh | 2007 | Applied Mathematics and Computation 189(2):1859-1883 | 251 | — |
| `pso.orig` | `10.1109/ICNN.1995.488968` | proceedings-article | J. Kennedy; R. Eberhart | 2002 | Proceedings of ICNN'95 - International Conference on Neural Networks 4:1942-1948 | 65182 | — |
| `pso.poli` | `10.1007/s11721-007-0002-0` | journal-article | Riccardo Poli; James Kennedy; Tim Blackwell | 2007 | Swarm Intelligence 1(1):33-57 | 8321 | — |
| `pso.qpso.cec`✓ | `10.1109/CEC.2004.1330875` | proceedings-article | Jun Sun; Bin Feng; Wenbo Xu | 2004 | Proceedings of the 2004 Congress on Evolutionary Computation (IEEE Cat. No.04TH8753):325-331 | 1547 | — |
| `pso.qpso.ec` | `10.1162/EVCO_a_00049` | journal-article | Jun Sun; Wei Fang; Xiaojun Wu et al. | 2012 | Evolutionary Computation 20(3):349-393 | 430 | — |
| `pso.smallworld` | `10.1109/CEC.1999.785509` | proceedings-article | J. Kennedy | 1999 | Proceedings of the 1999 Congress on Evolutionary Computation-CEC99 (Cat. No. 99TH8406):1931-1938 | 1010 | — |
| `pso.standard` | `10.1109/SIS.2007.368035` | proceedings-article | Daniel Bratton; James Kennedy | 2007 | 2007 IEEE Swarm Intelligence Symposium:120-127 | 1573 | — |
| `pt.earl` | `10.1039/B509983H` | journal-article | David J. Earl; Michael W. Deem | 2005 | Physical Chemistry Chemical Physics 7(23):3910 | 1927 | — |
| `pt.swendsen`✓ | `10.1103/PhysRevLett.57.2607` | journal-article | Robert H. Swendsen; Jian-Sheng Wang | 1986 | Physical Review Letters 57(21):2607-2609 | 2555 | — |
| `randsearch.brooks`✓ | `10.1287/opre.6.2.244` | journal-article | Samuel H. Brooks | 1958 | Operations Research 6(2):244-251 | 414 | — |
| `rbf.bjorkman` | `10.1023/A:1011584207202` | journal-article | Mattias Björkman; Kenneth Holmström | 2000 | Optimization and Engineering 1(4):373-397 | 209 | — |
| `rice1976` | `10.1016/S0065-2458(08)60520-3` | book-chapter | John R. Rice | 1976 | Advances in Computers:65-118 | 1774 | — |
| `rosen.orig` | `10.1093/comjnl/3.3.175` | journal-article | H. H. Rosenbrock | 1960 | The Computer Journal 3(3):175-184 | 3741 | — |
| `rsa`✓ | `10.1016/j.eswa.2021.116158` | journal-article | Laith Abualigah; Mohamed Abd Elaziz; Putra Sumari et al. | 2022 | Expert Systems with Applications 191:116158 | 1633 | — |
| `sa.cerny` | `10.1007/BF00940812` | journal-article | V. Černý | 1985 | Journal of Optimization Theory and Applications 45(1):41-51 | 4319 | — |
| `sa.cooling` | `10.1088/0305-4470/31/41/011` | journal-article | Yaghout Nourani; Bjarne Andresen | 1998 | Journal of Physics A: Mathematical and General 31(41):8373-8385 | 345 | — |
| `sa.kirkpatrick`✓ | `10.1126/science.220.4598.671` | journal-article | S. Kirkpatrick; C. D. Gelatt; M. P. Vecchi | 1983 | Science 220(4598):671-680 | 54627 | — |
| `salp`✓ | `10.1016/j.advengsoft.2017.07.002` | journal-article | Seyedali Mirjalili; Amir H. Gandomi; Seyedeh Zahra Mirjalili et al. | 2017 | Advances in Engineering Software 114:163-191 | 5480 | — |
| `sao`✓ | `10.1016/j.eswa.2023.120069` | journal-article | Lingyun Deng; Sanyang Liu | 2023 | Expert Systems with Applications 225:120069 | 534 | — |
| `sca`✓ | `10.1016/j.knosys.2015.12.022` | journal-article | Seyedali Mirjalili | 2016 | Knowledge-Based Systems 96:120-133 | 6225 | — |
| `sfla`✓ | `10.1080/03052150500384759` | journal-article | Muzaffar Eusuff; Kevin Lansey; Fayzul Pasha | 2006 | Engineering Optimization 38(2):129-154 | 1275 | — |
| `sho`✓ | `10.1016/j.advengsoft.2017.05.014` | journal-article | Gaurav Dhiman; Vijay Kumar | 2017 | Advances in Engineering Software 114:48-70 | 1115 | — |
| `shubert.orig` | `10.1137/0709036` | journal-article | Bruno O. Shubert | 1972 | SIAM Journal on Numerical Analysis 9(3):379-388 | 484 | — |
| `smac` | `10.1007/978-3-642-25566-3_40` | book-chapter | Frank Hutter; Holger H. Hoos; Kevin Leyton-Brown | 2011 | Lecture Notes in Computer Science:507-523 | 3604 | — |
| `smo`✓ | `10.1016/j.future.2020.03.055` | journal-article | Shimin Li; Huiling Chen; Mingjing Wang et al. | 2020 | Future Generation Computer Systems 111:300-323 | 3297 | — |
| `soa`✓ | `10.1016/j.knosys.2018.11.024` | journal-article | Gaurav Dhiman; Vijay Kumar | 2019 | Knowledge-Based Systems 165:169-196 | 1289 | — |
| `sobol` | `10.1016/0041-5553(67)90144-9` | journal-article | I.M Sobol' | 1967 | USSR Computational Mathematics and Mathematical Physics 7(4):86-112 | 3837 | — |
| `soliswets` | `10.1287/moor.6.1.19` | journal-article | Francisco J. Solis; Roger J.-B. Wets | 1981 | Mathematics of Operations Research 6(1):19-30 | 1931 | — |
| `soma`✓ | `10.1007/978-3-319-28161-2_1` | book-chapter | Ivan Zelinka | 2016 | Self-Organizing Migrating Algorithm, Studies in Computational Intelligence 826 (Springer):3-49 | 66 | — |
| `sorensen2015` | `10.1111/itor.12001` | journal-article | Kenneth Sörensen | 2015 | International Transactions in Operational Research 22(1):3-18 | 1382 | — |
| `sorensen2018` | `10.1007/978-3-319-07124-4_4` | book-chapter | Kenneth Sörensen; Marc Sevaux; Fred Glover | 2018 | Handbook of Heuristics:791-808 | 148 | — |
| `sos`✓ | `10.1016/j.compstruc.2014.03.007` | journal-article | Min-Yuan Cheng; Doddy Prayogo | 2014 | Computers & Structures 139:98-112 | 1736 | — |
| `sparrow`✓ | `10.1080/21642583.2019.1708830` | journal-article | Jiankai Xue; Bo Shen | 2020 | Systems Science & Control Engineering 8(1):22-34 | 4277 | — |
| `spiral`✓ | `10.1109/ICSMC.2011.6083926` | proceedings-article | Kenichi Tamura; Keiichiro Yasuda | 2011 | 2011 IEEE International Conference on Systems, Man, and Cybernetics:1759-1764 | 47 | — |
| `ss.2004` | `10.1007/978-3-540-39930-8_4` | book-chapter | Fred Glover; Manuel Laguna; Rafael Martí | 2004 | New Ideas in Optimization, Studies in Fuzziness and Soft Computing 141 (Springer):87-99 | 59 | — |
| `ss.2010` | `10.1007/978-1-4419-1665-5_4` | book-chapter | Mauricio G.C. Resende; Celso C. Ribeiro; Fred Glover et al. | 2010 | Handbook of Metaheuristics, 2nd ed. (Springer):87-107 | 167 | — |
| `ss.book`✓ | `10.1007/978-1-4615-0337-8` | book | Manuel Laguna; Rafael Martí | 2003 | Springer US | 350 | — |
| `ssa.social`✓ | `10.1016/j.asoc.2015.02.014` | journal-article | James J.Q. Yu; Victor O.K. Li | 2015 | Applied Soft Computing 30:614-627 | 469 | — |
| `sso`✓ | `10.1016/j.eswa.2013.05.041` | journal-article | Erik Cuevas; Miguel Cienfuegos; Daniel Zaldívar et al. | 2013 | Expert Systems with Applications 40(16):6374-6384 | 632 | — |
| `sudoku.lewis` | `10.1007/s10732-007-9012-8` | journal-article | Rhyd Lewis | 2007 | Journal of Heuristics 13(4):387-401 | 160 | — |
| `swarm.blum` | `10.1007/978-3-540-74089-6_2` | book-chapter | Christian Blum; Xiaodong Li | 2008 | Natural Computing Series:43-85 | 464 | — |
| `swarm.bonabeau` | `10.1093/oso/9780195131581.001.0001` | edited-book | Eric Bonabeau; Marco Dorigo; Guy Theraulaz | 1999 | Oxford University Press | 7845 | — |
| `swarm.garnier` | `10.1007/s11721-007-0004-y` | journal-article | Simon Garnier; Jacques Gautrais; Guy Theraulaz | 2007 | Swarm Intelligence 1(1):3-31 | 743 | — |
| `ta.dueck`✓ | `10.1016/0021-9991(90)90201-B` | journal-article | Gunter Dueck; Tobias Scheuer | 1990 | Journal of Computational Physics 90(1):161-175 | 1482 | — |
| `talbi` | `10.1002/9780470496916` | monograph | El‐Ghazali Talbi | 2009 | Wiley | 4987 | — |
| `tlbo`✓ | `10.1016/j.cad.2010.12.015` | journal-article | R.V. Rao; V.J. Savsani; D.P. Vakharia | 2011 | Computer-Aided Design 43(3):303-315 | 5702 | — |
| `torczon` | `10.1137/S1052623493250780` | journal-article | Virginia Torczon | 1997 | SIAM Journal on Optimization 7(1):1-25 | 1621 | — |
| `ts.1` | `10.1287/ijoc.1.3.190` | journal-article | Fred Glover | 1989 | ORSA Journal on Computing 1(3):190-206 | 7830 | — |
| `ts.1986`✓ | `10.1016/0305-0548(86)90048-1` | journal-article | Fred Glover | 1986 | Computers & Operations Research 13(5):533-549 | 5783 | — |
| `ts.2` | `10.1287/ijoc.2.1.4` | journal-article | Fred Glover | 1990 | ORSA Journal on Computing 2(1):4-32 | 4967 | — |
| `ts.book` | `10.1007/978-1-4615-6089-0` | book | Fred Glover; Manuel Laguna | 1997 | Springer (Kluwer International Series in Operations Research & Management Science, vol. 40) | 5168 | — |
| `ts.reactive` | `10.1287/ijoc.6.2.126` | journal-article | Roberto Battiti; Giampietro Tecchiolli | 1994 | ORSA Journal on Computing 6(2):126-140 | 985 | — |
| `ts.science` | `10.1126/science.267.5198.664` | journal-article | Djurdje Cvijović; Jacek Klinowski | 1995 | Science 267(5198):664-666 | 444 | — |
| `vecek2014` | `10.1016/j.ins.2014.02.154` | journal-article | Niki Veček; Marjan Mernik; Matej Črepinšek | 2014 | Information Sciences 277:656-679 | 158 | — |
| `vns.1997`✓ | `10.1016/S0305-0548(97)00031-2` | journal-article | N. Mladenović; P. Hansen | 1997 | Computers & Operations Research 24(11):1097-1100 | 5392 | — |
| `vns.2001` | `10.1016/S0377-2217(00)00100-4` | journal-article | Pierre Hansen; Nenad Mladenović | 2001 | European Journal of Operational Research 130(3):449-467 | 2300 | — |
| `wca`✓ | `10.1016/j.compstruc.2012.07.010` | journal-article | Hadi Eskandar; Ali Sadollah; Ardeshir Bahreininejad et al. | 2012 | Computers & Structures 110-111:151-166 | 1786 | — |
| `woa`✓ | `10.1016/j.advengsoft.2016.01.008` | journal-article | Seyedali Mirjalili; Andrew Lewis | 2016 | Advances in Engineering Software 95:51-67 | 16465 | — |
| `zhang.mcs` | `10.1007/s00521-017-3088-3` | journal-article | Xinming Zhang; Qian Wan; Youhua Fan | 2019 | Neural Computing and Applications 31(2):553-576 | 36 | — |
### 12. Appendix

#### 12.1 Not recommended (and why)

| Item | Reason |
|---|---|
| Genetic Programming (`gp`) | Tree representation, typed nodes and expression evaluation do not fit `IMetaheuristic` (vector in → fitness out). Worth a separate library. |
| Bayesian Optimization Algorithm / hBOA / EBNA (`boa`) | Bayesian-network structure learning per generation is far too heavy for a zero-dependency browser bundle; `umda`, `emna`, `cem` cover the EDA idea. |
| CEC 2005/2013/2017/2022 competition suites | Composed of shifted/rotated versions of the functions of 8.1 whose shift vectors and rotation matrices are distributed as data files (megabytes) in technical reports without DOI. Implement the closed-form functions with the `shift`/`rotation` parameters instead. |
| BBOB/COCO noiseless & noisy sets | Same data-file problem; use COCO as the *methodology* reference (`10.1080/10556788.2020.1808977`). |
| Surrogate-assisted / Bayesian optimization (RBF, EGO, GP) | Needs an evaluation-budget-centric contract and a surrogate model (Cholesky of a growing kernel matrix). Valuable for expensive objectives; schedule as a separate track after `maxEvaluations` exists (RBF reference: Björkman & Holmström `10.1023/A:1011584207202`). |
| LLM calls inside plugins | Non-deterministic, needs network and keys; use LLMs offline to design operators (8.5). |
| Multi-objective plugins before the core change | `objectiveFunction` returns a scalar today; NSGA-II etc. would need a parallel contract (8.4). |
| 2023–2026 "novel metaphor" algorithms as performance plugins | Snow Ablation, Crested Porcupine, Parrot, Northern Goshawk, … have hundreds of citations but no independent fair comparison against L-SHADE/CMA-ES; implement only for completeness (Tier 3), never as a recommended default. |

#### 12.2 Glossary

| Term | Meaning |
|---|---|
| **EA / ES / EP / EDA** | evolutionary algorithm / evolution strategy / evolutionary programming / estimation-of-distribution algorithm |
| **NP, n, N** | DE population size / problem dimensions / population size (used interchangeably with NP) |
| **F, CR** | DE scale factor of the difference vector / crossover rate |
| **λ, μ** | ES offspring number per generation / number of parents |
| **σ (sigma)** | mutation standard deviation (step size); per-coordinate in self-adaptive ES, global in CMA-ES |
| **ω, φ1 (phiP), φ2 (phiG)** | PSO inertia weight, cognitive and social acceleration coefficients |
| **χ (chi)** | PSO constriction factor (Clerc–Kennedy) |
| **η_c, η_m** | distribution indices of simulated binary crossover and polynomial mutation |
| **SBX, BLX, UNDX** | simulated binary crossover, blend crossover, unimodal normal distribution crossover (real-coded operators) |
| **PMX, OX, CX, ERX** | partially mapped, order, cycle, edge recombination crossover (permutation operators) |
| **Lévy flight** | random walk with heavy-tailed step lengths (Mantegna's algorithm generates them) |
| **Markov chain / Metropolis acceptance** | sequence of states where the next state depends only on the current one; acceptance of worsening moves with probability `exp(−Δ/T)` |
| **pheromone, heuristic desirability** | learned edge weight / `1/distance` used by ant colony optimization |
| **elitism** | copying the best individual(s) unchanged into the next generation |
| **truncation / tournament / rank selection** | keep the best fraction / best of k random individuals / sampling proportional to fitness rank |
| **S-shaped / V-shaped transfer function** | maps a continuous velocity to a probability (sigmoid family) or a value used by a binarization rule (tanh family) in binary PSO |
| **makespan** | completion time of the last job (scheduling objective) |
| **merit factor** | quality measure of a low-autocorrelation binary sequence |
| **frame** | one `yield` of `runYielded` (`iteration`, `bestFitness`, `bestBinPoint`, `points`, `fitnesses`) |
| **× width** | multiplied by `maxValue − minValue` (the algorithm-visible domain width) |

#### 12.3 Sources without DOI used in this document (arXiv)

| arXiv ID | What | Used in |
|---|---|---|
| 1604.00772 | Hansen, *The CMA Evolution Strategy: A Tutorial* (2016) | 6.3 equations and defaults (`λ = 4 + ⌊3 ln n⌋`, `σ0 = 0.5` in the reference code, boundary penalty in Appendix B.5) |
| 1106.4487 | Wierstra et al., *Natural Evolution Strategies* (2011) | 4 Table A `nes-xnes` |
| 1806.05392, 1111.2221, 2206.11198 | theory of EDAs; scaling up continuous EDAs; general univariate EDA | 8.4 notes, `umda` |
| 2010.01035 | review and benchmarking of parameter-control methods in DE | 2.3 (4), `jde`/`jade`/`shade` |
| 2404.16280 | reconstructed DE variant with current state-of-the-art strategies | 2.3 (4) |
| 2212.09479 | Ma et al., performance assessment of 500+ nature-inspired metaheuristics (journal version `10.1016/j.swevo.2023.101248`) | 2.3 (3), 8.1 |
| 1902.08001 | Lones, *Mitigating Metaphors* (journal version `10.1007/s42979-019-0050-8`) | 2.3 (2) |
| 2407.11149 | Rao, BMR and BWR: two metaphor-free optimization algorithms | 8.5 |
| 2405.20132, 2402.01145, 2506.13131, 2609.31649 | LLaMEA; ReEvo; AlphaEvolve; tutorial on LLM-based variation operators (2026) | 2.3 (9), 8.5 |
| 1810.05281 | IOHprofiler: a benchmarking and profiling tool for iterative optimization heuristics | 8.6 |
| 2108.13264 | Agarwal et al., IQM and stratified bootstrap for reliable evaluation | 8.6 |
| 1807.00188 | Hill-Valley EA on the CEC 2013 niching benchmark | 8.4 |

#### 12.4 Reproducibility of this research

- **Date of all lookups:** 2026-12-26. **Crossref** endpoints: `GET /works/{doi}` (metadata), `GET /works?query.bibliographic=…&rows=4` (DOI discovery), `GET /works?filter=updates:{doi}&rows=10` (retraction / expression-of-concern notices). **OpenAlex:** `GET /works/doi:{doi}` (`cited_by_count`, `is_retracted`). **arXiv:** `export.arxiv.org/api/query?id_list=…`. Web searches with Tavily and DuckDuckGo confirmed parameter defaults (SCA `a = 2`, WOA `b = 1`, GSA `G0 = 100, α = 20`, L-SHADE `H = 6, p = 0.11, archive 1.4·NP, N_min = 4`, JADE `p = 0.05, c = 0.1`, CLPSO `g = 7, w 0.9 → 0.4`, BFOA `C = 0.1`, BBO `p_mutate = 0.005`).
- **Unavailable tool:** the `alphaxiv` MCP server failed its version handshake on every call; arXiv + Crossref + OpenAlex replaced it.
- **DOI hygiene:** of 168 DOIs typed from memory in a first pass, 99 were correct, 38 do not exist and 30 resolve to unrelated articles (41 % unusable). Every DOI in Section 11 was therefore discovered by bibliographic search and re-verified; repeat the two Crossref calls of Section 10 before committing a `meta.json`.
- **Working files** (outside the repository, in `/tmp/opencode/anmetal-research/`): `crossref_check.py`, `crossref_find.py`, `final_verify.py` (DOI + retraction + OpenAlex), `gen_tables.py` (catalog → Tables A/B/C), `refdb.json` (322 verified references). They are scratch material; the document is self-contained without them.
