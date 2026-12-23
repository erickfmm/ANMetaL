import { describe, it, expect } from "vitest";
import * as ANMetaL from "anmetal";

const goldstein = ANMetaL.plugins.getGoldStandard("goldsteinprice").create();

function expectValidResult(result: ANMetaL.RunResult, ndims: number) {
  expect(result).toHaveProperty("fitness");
  expect(result).toHaveProperty("point");
  expect(typeof result.fitness).toBe("number");
  expect(Number.isFinite(result.fitness)).toBe(true);
  expect(Array.isArray(result.point)).toBe(true);
  expect(result.point.length).toBe(ndims);
}

describe("Real-domain Metaheuristic Plugins", () => {
  const realConfigs: Array<[string, Record<string, unknown>]> = [
    ["pso", { iterations: 10, population: 15, seed: 42, omega: 0.8, phiP: 0.5, phiG: 0.5 }],
    [
      "pso-with-leap",
      {
        iterations: 10,
        population: 15,
        seed: 42,
        omega: 0.8,
        phiP: 0.5,
        phiG: 0.5,
        stagnationVariation: 0.2,
        itsStagnation: 5,
        leapPercentage: 0.5,
      },
    ],
    ["greedy", { iterations: 10, population: 15, seed: 42 }],
    [
      "greedy-with-leap",
      {
        iterations: 10,
        population: 15,
        seed: 42,
        stagnationVariation: 0.2,
        itsStagnation: 5,
        leapPercentage: 0.5,
      },
    ],
    [
      "afsa",
      {
        iterations: 10,
        population: 15,
        verbose: false,
        stagnationVariation: 0.2,
        itsStagnation: 5,
        leapPercentage: 0.5,
        velocityPercentage: 0.3,
        nPointsToChoose: 1,
        crowdedPercentage: 0.9,
        visualDistancePercentage: 0.1,
        seed: 42,
      },
    ],
    ["abc", { iterations: 10, population: 20, limit: 5, seed: 42 }],
    ["aco", { iterations: 10, population: 15, evaporationRate: 0.1, alpha: 1.0, beta: 2.0, seed: 42 }],
    ["bat", { iterations: 10, population: 15, fmin: 0, fmax: 2, A: 0.5, r0: 0.5, seed: 42 }],
    ["blackhole", { iterations: 10, population: 15, seed: 42 }],
    ["cuckoo", { iterations: 10, population: 15, pa: 0.25, seed: 42 }],
    ["firefly", { iterations: 10, population: 15, alpha: 0.5, beta0: 1.0, gamma: 1.0, seed: 42 }],
    ["harmony", { iterations: 10, population: 15, hmcr: 0.9, par: 0.3, bw: 0.2, seed: 42 }],
  ];

  for (const [id, params] of realConfigs) {
    describe(id, () => {
      it("creates an instance without throwing", () => {
        const plugin = ANMetaL.plugins.getMetaheuristic(id);
        expect(() => plugin.create(goldstein)).not.toThrow();
      });

      it("returns a valid result from run()", () => {
        const plugin = ANMetaL.plugins.getMetaheuristic(id);
        const result = plugin.run(goldstein, params);
        expectValidResult(result, 2);
      });
    });
  }
});

describe("Categorical Metaheuristic Plugins", () => {
  const categorics: (string | number)[][] = Array.from({ length: 5 }, () => ["is", "not"]);
  const problem: ANMetaL.MetaheuristicProblemConfig = {
    categorics,
    ndims: 5,
    toMax: true,
    objectiveFunction: (p: any[]) => (p as string[]).filter((x) => x === "is").length,
    repairFunction: (p: any[]) => p,
    preprocessFunction: (p: any[]) => p,
  };

  it("genetic plugin returns a valid result", () => {
    const genetic = ANMetaL.plugins.getMetaheuristic("genetic");
    const result = genetic.run(problem, {
      iterations: 10,
      population: 15,
      elitistPercentage: 0.3,
      mutability: 0.1,
      fidelity: true,
      mutationInParents: true,
      seed: 42,
    });
    expectValidResult(result, 5);
  });

  it("genetic-with-leap plugin returns a valid result", () => {
    const geneticWL = ANMetaL.plugins.getMetaheuristic("genetic-with-leap");
    const result = geneticWL.run(problem, {
      iterations: 10,
      population: 15,
      elitistPercentage: 0.3,
      mutability: 0.1,
      fidelity: true,
      mutationInParents: true,
      seed: 42,
      verbose: false,
      stagnationVariation: 0.2,
      itsStagnation: 5,
      leapPercentage: 0.5,
    });
    expectValidResult(result, 5);
  });

  it("genetic plugin directly solves knapsack-categorical gold standard plugin", () => {
    const knapsack = ANMetaL.plugins.getGoldStandard("knapsack-categorical").create({
      knapsackCapacity: 50,
      totalPossibleElements: 10,
      seed: 42,
      maxCost: 10,
      maxValue: 10,
    });
    const genetic = ANMetaL.plugins.getMetaheuristic("genetic");
    const result = genetic.run(knapsack, { iterations: 10, population: 15, seed: 42 });
    expectValidResult(result, 10);
  });
});

describe("runYielded", () => {
  it("pso plugin with iterations=5 yields 7 times", () => {
    const pso = ANMetaL.plugins.getMetaheuristic("pso");
    const results: ANMetaL.YieldResult[] = [];
    for (const state of pso.runYielded(goldstein, {
      iterations: 5,
      population: 15,
      seed: 42,
      omega: 0.8,
      phiP: 0.5,
      phiG: 0.5,
    })) {
      results.push(state);
    }
    expect(results.length).toBe(7);
  });
});
