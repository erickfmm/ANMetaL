import { describe, it, expect } from "vitest";
import * as ANMetaL from "anmetal";

const sphere10 = () => ANMetaL.plugins.getGoldStandard("sphere").create({ dimensions: 10 });

function verifyCanonicalContract(
  id: string,
  problem: ANMetaL.GoldStandardInstance,
  params: Record<string, unknown>,
  checkBounds = true
) {
  const plugin = ANMetaL.plugins.getMetaheuristic(id);
  const iters = Number(params.iterations ?? 25);
  const frames: ANMetaL.YieldResult[] = [];
  for (const f of plugin.runYielded(problem, params)) {
    frames.push(f);
  }
  expect(frames.length).toBe(iters + 1);
  expect(frames[0].iteration).toBe(0);
  expect(frames[iters].iteration).toBe(iters);

  for (let i = 1; i < frames.length; i++) {
    if (problem.toMax) {
      expect(frames[i].bestFitness).toBeGreaterThanOrEqual(frames[i - 1].bestFitness - 1e-12);
    } else {
      expect(frames[i].bestFitness).toBeLessThanOrEqual(frames[i - 1].bestFitness + 1e-12);
    }
  }

  if (checkBounds && problem.domain === "real") {
    const lo = problem.minValue ?? -Infinity;
    const hi = problem.maxValue ?? Infinity;
    for (const f of frames) {
      for (const pt of f.points) {
        for (const v of pt as number[]) {
          expect(v).toBeGreaterThanOrEqual(lo - 1e-9);
          expect(v).toBeLessThanOrEqual(hi + 1e-9);
        }
      }
    }
  }

  const r1 = plugin.run(problem, params);
  const r2 = plugin.run(problem, params);
  expect(r1.fitness).toBe(r2.fitness);
  expect(r1.fitness).toBe(frames[frames.length - 1].bestFitness);
  return { frames, result: r1 };
}

describe("Tier 1 Metaheuristic Plugins (14 plugins)", () => {
  it("random-search: contract, exact N evals per iteration, beaten by DE", () => {
    let evalCount = 0;
    const prob: ANMetaL.MetaheuristicProblemConfig = {
      minValue: -10,
      maxValue: 10,
      ndims: 5,
      toMax: false,
      objectiveFunction: (x: number[]) => {
        evalCount++;
        return x.reduce((s, v) => s + v * v, 0);
      },
    };
    const rs = ANMetaL.plugins.getMetaheuristic("random-search");
    const res = rs.run(prob, { iterations: 20, population: 15, seed: 42 });
    expect(evalCount).toBe(21 * 15);

    const s10 = sphere10();
    const rsRes = rs.run(s10, { iterations: 100, population: 30, seed: 42 });
    const deRes = ANMetaL.plugins.getMetaheuristic("de").run(s10, { iterations: 100, population: 30, seed: 42 });
    expect(deRes.fitness).toBeLessThan(rsRes.fitness);
    expect(res.fitness).toBeGreaterThanOrEqual(0);
  });

  it("de: all 5 strategies, contract, sphere 10-D <= 1e-6, throws on invalid strategy", () => {
    const s10 = sphere10();
    const { result } = verifyCanonicalContract("de", s10, {
      iterations: 200,
      population: 30,
      seed: 42,
      strategy: "rand/1/bin",
    });
    expect(result.fitness).toBeLessThanOrEqual(1e-6);

    const de = ANMetaL.plugins.getMetaheuristic("de");
    for (const strategy of ["best/1/bin", "current-to-best/1/bin", "rand/2/bin", "best/2/bin"]) {
      const r = de.run(s10, { iterations: 20, population: 12, seed: 7, strategy, dither: true });
      expect(Number.isFinite(r.fitness)).toBe(true);
    }
    expect(() => de.run(s10, { strategy: "typo" })).toThrow(/Unknown DE strategy/);
    expect(() => de.run(s10, { strategy: "rand/2/bin", population: 5 })).toThrow(/population >= 6/);
  });

  it("lshade: contract, shrinking population to nMin, sphere 10-D <= 1e-10", () => {
    const s10 = sphere10();
    const { frames, result } = verifyCanonicalContract("lshade", s10, {
      iterations: 300,
      population: 60,
      nMin: 4,
      seed: 42,
    });
    expect(frames[0].points.length).toBe(60);
    expect(frames[frames.length - 1].points.length).toBe(4);
    expect(result.fitness).toBeLessThanOrEqual(1e-10);
  });

  it("cmaes: contract, sphere 10-D <= 1e-12, ellipsoid full beats diagonal", () => {
    const s10 = sphere10();
    const { result } = verifyCanonicalContract("cmaes", s10, {
      iterations: 250,
      population: 12,
      seed: 42,
    });
    expect(result.fitness).toBeLessThanOrEqual(1e-12);

    const ellip20 = ANMetaL.plugins.getGoldStandard("ellipsoid").create({ dimensions: 20 });
    const cma = ANMetaL.plugins.getMetaheuristic("cmaes");
    const full = cma.run(ellip20, { iterations: 250, population: 16, seed: 42, covariance: "full" });
    const diag = cma.run(ellip20, { iterations: 250, population: 16, seed: 42, covariance: "diagonal" });
    expect(full.fitness).toBeLessThan(diag.fitness * 1e-2);
  });

  it("es: contract, sphere 10-D <= 1e-6, throws when mu > population", () => {
    const s10 = sphere10();
    const { result } = verifyCanonicalContract("es", s10, {
      iterations: 300,
      population: 30,
      mu: 5,
      seed: 42,
    });
    expect(result.fitness).toBeLessThanOrEqual(1e-6);

    const es = ANMetaL.plugins.getMetaheuristic("es");
    expect(() => es.run(s10, { population: 20, mu: 25 })).toThrow(/mu <= population/);
  });

  it("ga-real: contract, all 4 crossovers, sphere 10-D strong convergence", () => {
    const s10 = sphere10();
    const { frames, result } = verifyCanonicalContract("ga-real", s10, {
      iterations: 300,
      population: 30,
      seed: 42,
      crossover: "sbx",
    });
    expect(result.fitness).toBeLessThan(frames[0].bestFitness * 1e-4);
    expect(result.fitness).toBeLessThan(0.5);

    const ga = ANMetaL.plugins.getMetaheuristic("ga-real");
    for (const crossover of ["blxAlpha", "uniform", "arithmetic"]) {
      const r = ga.run(s10, { iterations: 20, population: 16, seed: 1, crossover, selection: "rank" });
      expect(Number.isFinite(r.fitness)).toBe(true);
    }
  });

  it("ga-permutation: throws on non-permutation, solves 8-Queens and improves 20-city TSP", () => {
    const gaPerm = ANMetaL.plugins.getMetaheuristic("ga-permutation");
    const knap = ANMetaL.plugins.getGoldStandard("knapsack-categorical").create();
    expect(() => gaPerm.create(knap)).toThrow(/permutation problem/);

    const nq = ANMetaL.plugins.getGoldStandard("nqueens").create({ n: 8 });
    const { frames, result } = verifyCanonicalContract(
      "ga-permutation",
      nq,
      { iterations: 100, population: 50, seed: 42 },
      false
    );
    expect(result.fitness).toBe(0);
    // Every point is a valid permutation
    for (const pt of frames[frames.length - 1].points) {
      expect(new Set(pt).size).toBe(8);
    }

    const tsp = ANMetaL.plugins.getGoldStandard("tsp").create({ n: 20, seed: 0 });
    const tspRes = verifyCanonicalContract(
      "ga-permutation",
      tsp,
      { iterations: 80, population: 40, seed: 42, crossover: "ox", mutation: "invert" },
      false
    );
    expect(tspRes.result.fitness).toBeLessThan(tspRes.frames[0].bestFitness * 0.75);
  });

  it("umda: contract, sphere 10-D <= 1e-8", () => {
    const s10 = sphere10();
    const { result } = verifyCanonicalContract("umda", s10, {
      iterations: 100,
      population: 100,
      seed: 42,
    });
    expect(result.fitness).toBeLessThanOrEqual(1e-8);
  });

  it("pso-lbest: contract across all 4 topologies", () => {
    const s10 = sphere10();
    for (const topology of ["ring", "vonNeumann", "random", "star"]) {
      const { result } = verifyCanonicalContract("pso-lbest", s10, {
        iterations: 40,
        population: 20,
        seed: 42,
        topology,
      });
      expect(Number.isFinite(result.fitness)).toBe(true);
    }
  });

  it("bpso: throws on non-binary, solves knapsack-categorical (toMax) and maxcut", () => {
    const bpso = ANMetaL.plugins.getMetaheuristic("bpso");
    const sudoku = ANMetaL.plugins.getGoldStandard("sudoku").create();
    expect(() => bpso.create(sudoku)).toThrow(/binary problems/);

    const knap = ANMetaL.plugins.getGoldStandard("knapsack-categorical").create({
      knapsackCapacity: 50,
      totalPossibleElements: 20,
      seed: 0,
    });
    const { result: knapRes } = verifyCanonicalContract(
      "bpso",
      knap,
      { iterations: 50, population: 30, seed: 42 },
      false
    );
    expect(knapRes.fitness).toBeGreaterThan(0);

    const maxcut = ANMetaL.plugins.getGoldStandard("maxcut").create({ n: 20, p: 0.3, seed: 0 });
    const { frames: mcFrames, result: mcRes } = verifyCanonicalContract(
      "bpso",
      maxcut,
      { iterations: 30, population: 25, seed: 42, transfer: "vShape2", binarizationRule: "complement" },
      false
    );
    expect(mcRes.fitness).toBeGreaterThanOrEqual(mcFrames[0].bestFitness);
  });

  it("gwo: contract, sphere 10-D <= 1e-10, shifted sphere converges, throws on pop < 3", () => {
    const s10 = sphere10();
    const { result } = verifyCanonicalContract("gwo", s10, {
      iterations: 120,
      population: 30,
      seed: 42,
    });
    expect(result.fitness).toBeLessThanOrEqual(1e-10);

    const shifted = ANMetaL.plugins.getGoldStandard("sphere").create({ dimensions: 10, shift: 0.3 });
    const gwo = ANMetaL.plugins.getMetaheuristic("gwo");
    const shiftedRes = gwo.run(shifted, { iterations: 200, population: 30, seed: 42 });
    expect(shiftedRes.fitness).toBeLessThan(100);
    expect(() => gwo.run(s10, { population: 2 })).toThrow(/population >= 3/);
  });

  it("woa: contract, sphere 10-D <= 1e-10", () => {
    const s10 = sphere10();
    const { result } = verifyCanonicalContract("woa", s10, {
      iterations: 100,
      population: 30,
      seed: 42,
    });
    expect(result.fitness).toBeLessThanOrEqual(1e-10);
  });

  it("sa: contract, sphere 10-D <= 1e-3, works with all neighborhoods", () => {
    const s10 = sphere10();
    const { result } = verifyCanonicalContract("sa", s10, {
      iterations: 400,
      population: 5,
      stepsPerTemperature: 10,
      seed: 42,
    });
    expect(result.fitness).toBeLessThanOrEqual(1e-3);

    const sa = ANMetaL.plugins.getMetaheuristic("sa");
    for (const neighborhood of ["uniform", "coordinate"]) {
      const r = sa.run(s10, { iterations: 20, population: 3, stepsPerTemperature: 5, seed: 7, neighborhood });
      expect(Number.isFinite(r.fitness)).toBe(true);
    }
  });

  it("acs: throws without distances, solves 20-city TSP across ACS/AS/MMAS", () => {
    const acs = ANMetaL.plugins.getMetaheuristic("acs");
    const nq = ANMetaL.plugins.getGoldStandard("nqueens").create({ n: 8 });
    expect(() => acs.create(nq)).toThrow(/distances matrix/);

    const tsp = ANMetaL.plugins.getGoldStandard("tsp").create({ n: 20, seed: 0 });
    for (const variant of ["acs", "as", "mmas"]) {
      const { frames, result } = verifyCanonicalContract(
        "acs",
        tsp,
        { iterations: 30, population: 15, seed: 42, variant },
        false
      );
      expect(result.fitness).toBeLessThan(frames[0].bestFitness);
      for (const pt of frames[frames.length - 1].points) {
        expect(new Set(pt).size).toBe(20);
      }
    }
  });

  it("performance guard: real Tier 1 plugins finish 100 iters x 30 pop x 10-D swiftly", () => {
    const s10 = sphere10();
    const ids = ["random-search", "de", "gwo", "woa", "umda", "pso-lbest", "es", "ga-real", "lshade", "cmaes"];
    for (const id of ids) {
      const t0 = performance.now();
      ANMetaL.plugins.getMetaheuristic(id).run(s10, { iterations: 100, population: 30, seed: 42 });
      const elapsed = performance.now() - t0;
      expect(elapsed).toBeLessThan(1000);
    }
  });
});
