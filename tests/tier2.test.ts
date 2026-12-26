import { describe, it, expect } from "vitest";
import * as ANMetaL from "anmetal";

describe("Tier 2 Metaheuristics (24 plugins) & 6 Leap Variants", () => {
  const sphere5 = ANMetaL.plugins.getGoldStandard("sphere").create({ dimensions: 5 });

  const realTier2Ids = [
    "pso-cf",
    "bbpso",
    "qpso",
    "clpso",
    "salp",
    "sca",
    "hho",
    "tlbo",
    "fpa",
    "gsa",
    "bbbc",
    "bbo",
    "cso",
    "emna",
    "cem",
    "one-plus-one-es",
    "hc",
    "ils",
    "tabu",
    "nelder-mead",
    "hooke-jeeves",
    "memetic",
    "scatter",
  ];

  for (const id of realTier2Ids) {
    it(`${id}: canonical frame contract, determinism, bounds, and convergence on 5-D sphere`, () => {
      const plugin = ANMetaL.plugins.getMetaheuristic(id);
      const iters = 30;
      const params: Record<string, unknown> = { iterations: iters, population: 16, seed: 42 };
      const frames: ANMetaL.YieldResult[] = [];
      for (const f of plugin.runYielded(sphere5, params)) {
        frames.push(f);
      }
      expect(frames.length).toBe(iters + 1);
      expect(frames[0].iteration).toBe(0);
      expect(frames[iters].iteration).toBe(iters);

      // Monotonic bestFitness & points inside bounds
      for (let i = 1; i < frames.length; i++) {
        expect(frames[i].bestFitness).toBeLessThanOrEqual(frames[i - 1].bestFitness + 1e-12);
      }
      for (const pt of frames[iters].points) {
        for (const v of pt as number[]) {
          expect(v).toBeGreaterThanOrEqual(-100 - 1e-9);
          expect(v).toBeLessThanOrEqual(100 + 1e-9);
        }
      }

      // Determinism
      const r1 = plugin.run(sphere5, params);
      const r2 = plugin.run(sphere5, params);
      expect(r1.fitness).toBe(r2.fitness);
      expect(r1.fitness).toBeLessThan(frames[0].bestFitness);
    });
  }

  it("sa-categorical: solves 8-Queens and optimizes TSP & knapsack (toMax)", () => {
    const saCat = ANMetaL.plugins.getMetaheuristic("sa-categorical");
    const nq = ANMetaL.plugins.getGoldStandard("nqueens").create({ n: 8 });
    const resNq = saCat.run(nq, { iterations: 100, population: 10, seed: 42 });
    expect(resNq.fitness).toBe(0);

    const tsp = ANMetaL.plugins.getGoldStandard("tsp").create({ n: 20, seed: 0 });
    const frames = Array.from(saCat.runYielded(tsp, { iterations: 60, population: 8, seed: 42 }));
    expect(frames.length).toBe(61);
    expect(frames[60].bestFitness).toBeLessThan(frames[0].bestFitness * 0.85);

    const knap = ANMetaL.plugins.getGoldStandard("knapsack-categorical").create({
      knapsackCapacity: 50,
      totalPossibleElements: 15,
      seed: 0,
    });
    const resKnap = saCat.run(knap, { iterations: 40, population: 8, seed: 42 });
    expect(resKnap.fitness).toBeGreaterThan(0);
  });

  it("memetic improves over ga-real under matched evaluation budget on 5-D Sphere", () => {
    const s5 = ANMetaL.plugins.getGoldStandard("sphere").create({ dimensions: 5 });
    const mem = ANMetaL.plugins.getMetaheuristic("memetic").run(s5, {
      iterations: 200,
      population: 20,
      seed: 42,
      lsProbability: 0.25,
      lsMaxEvals: 80,
      maxEvaluations: 3000,
    });
    const ga = ANMetaL.plugins.getMetaheuristic("ga-real").run(s5, {
      iterations: 200,
      population: 20,
      seed: 42,
      maxEvaluations: 3000,
    });
    expect(mem.fitness).toBeLessThan(ga.fitness);
  });

  const leapVariants = [
    "de-with-leap",
    "gwo-with-leap",
    "woa-with-leap",
    "cmaes-with-leap",
    "sa-with-leap",
    "umda-with-leap",
  ];

  for (const id of leapVariants) {
    it(`${id}: runs deterministically with leap stagnation detection`, () => {
      const plugin = ANMetaL.plugins.getMetaheuristic(id);
      expect(plugin.meta.hasLeap).toBe(true);
      expect(plugin.meta.tags).toContain("leap");
      const r1 = plugin.run(sphere5, {
        iterations: 30,
        population: 20,
        seed: 42,
        itsStagnation: 5,
        stagnationVariation: 0.2,
        leapPercentage: 0.5,
      });
      const r2 = plugin.run(sphere5, {
        iterations: 30,
        population: 20,
        seed: 42,
        itsStagnation: 5,
        stagnationVariation: 0.2,
        leapPercentage: 0.5,
      });
      expect(r1.fitness).toBe(r2.fitness);
      expect(Number.isFinite(r1.fitness)).toBe(true);
    });
  }
});
