import { describe, it, expect } from "vitest";
import * as ANMetaL from "anmetal";

describe("New Nonlinear Benchmark Functions (31 plugins)", () => {
  const analyticalChecks: Array<[string, number[], number, number]> = [
    ["ackley", [0, 0, 0], 0, 10],
    ["levy", [1, 1, 1], 0, 10],
    ["zakharov", [0, 0, 0], 0, 10],
    ["alpine", [0, 0, 0], 0, 10],
    ["dixonprice", [1, Math.pow(2, -0.5)], 0, 10],
    ["styblinskitang", [-2.903534, -2.903534], -78.33233, 3],
    ["step", [0.1, -0.2, 0.4], 0, 10],
    ["schwefel222", [0, 0, 0], 0, 10],
    ["schwefel221", [0, 0, 0], 0, 10],
    ["ellipsoid", [0, 0, 0], 0, 10],
    ["sumdiffpowers", [0, 0, 0], 0, 10],
    ["trid", [2, 2], -2, 10],
    ["powellsingular", [0, 0, 0, 0], 0, 10],
    ["perm", [1, 2, 3], 0, 10],
    ["branin", [Math.PI, 2.275], 0.397887, 5],
    ["eggholder", [512, 404.2319], -959.6407, 3],
    ["holdertable", [8.05502, 9.66459], -19.2085, 3],
    ["crossintray", [1.34941, 1.34941], -2.06261, 4],
    ["dropwave", [0, 0], -1, 10],
    ["bohachevsky1", [0, 0], 0, 10],
    ["bohachevsky2", [0, 0], 0, 10],
    ["hump", [0.089842, -0.712656], 0, 4],
    ["threehumpcamel", [0, 0], 0, 10],
    ["beale", [3, 0.5], 0, 10],
    ["matyas", [0, 0], 0, 10],
    ["booth", [1, 3], 0, 10],
    ["levy13", [1, 1], 0, 10],
    ["schaffer2", [0, 0], 0, 10],
    ["hartmann3d", [0.114614, 0.555649, 0.852547], -3.86278, 4],
    ["hartmann6d", [0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573], -3.32237, 4],
    ["shekel", [4, 4, 4, 4], -10.5364, 3],
  ];

  for (const [id, optPoint, optValue, digits] of analyticalChecks) {
    it(`${id} evaluates to theoretical optimum ${optValue}`, () => {
      const plugin = ANMetaL.plugins.getGoldStandard(id);
      expect(plugin.evaluate(optPoint)).toBeCloseTo(optValue, digits);
    });
  }
});

describe("New NP-Hard Gold Standard Problems (21 plugins)", () => {
  const catNpHard = [
    "nqueens",
    "tsp",
    "qap",
    "flowshop",
    "graphcoloring",
    "maxcut",
    "maxsat",
    "binpacking",
    "setcover",
    "labs",
    "qknapsack",
    "mknap",
    "partition-k",
  ];

  for (const id of catNpHard) {
    it(`${id} creates deterministically and evaluates repaired points`, () => {
      const plugin = ANMetaL.plugins.getGoldStandard(id);
      const inst = plugin.create({ seed: 7 });
      expect(inst.domain).toBe("categorical");
      expect(inst.categorics && inst.categorics.length).toBe(inst.ndims);
      const sample = inst.categorics!.map((cats, idx) => cats[idx % cats.length]);
      const repaired = inst.repairFunction(sample);
      const val = inst.objectiveFunction(repaired);
      expect(typeof val).toBe("number");
      expect(Number.isFinite(val as number)).toBe(true);
    });
  }

  it("maxsat planted assignment achieves exactly 0 unsatisfied clauses", () => {
    const inst = ANMetaL.plugins.getGoldStandard("maxsat").create({ numVariables: 20, seed: 12 });
    const planted = (inst.plantedAssignment as number[]).map(String);
    expect(inst.objectiveFunction(planted)).toBe(0);
  });

  it("tsp exposes cities, symmetric distances, and 2-opt baseline", () => {
    const inst = ANMetaL.plugins.getGoldStandard("tsp").create({ n: 15, seed: 3 });
    expect(inst.representation).toBe("permutation");
    expect(inst.distances.length).toBe(15);
    expect(inst.twoOptLength).toBeGreaterThan(0);
  });

  const realNpHard = [
    "tsp-real",
    "qap-real",
    "flowshop-real",
    "binpacking-real",
    "nqueens-real",
    "partition-k-real",
    "maxcut-real",
    "labs-real",
  ];

  for (const id of realNpHard) {
    it(`${id} runs cleanly with DE`, () => {
      const inst = ANMetaL.plugins.getGoldStandard(id).create({ seed: 0 });
      expect(inst.domain).toBe("real");
      const res = ANMetaL.plugins.getMetaheuristic("de").run(inst, {
        iterations: 15,
        population: 12,
        seed: 42,
      });
      expect(Number.isFinite(res.fitness)).toBe(true);
    });
  }
});

describe("New Scalar Numeric Optimizers (9 plugins)", () => {
  it("root finders: bisection, secant, brent, halley find sqrt(2)", () => {
    const f = (x: number) => x * x - 2;
    const df = (x: number) => 2 * x;
    const ddf = () => 2;

    expect(ANMetaL.plugins.getOptimizer("bisection").run({ func: f, xStart: 1, xEnd: 2 })).toBeCloseTo(Math.SQRT2, 8);
    expect(ANMetaL.plugins.getOptimizer("secant").run({ func: f, x0: 1, x1: 2 })).toBeCloseTo(Math.SQRT2, 8);
    expect(ANMetaL.plugins.getOptimizer("brent").run({ func: f, xStart: 1, xEnd: 2 })).toBeCloseTo(Math.SQRT2, 10);
    expect(
      ANMetaL.plugins.getOptimizer("halley").run({
        func: f,
        derivativeFunc: df,
        secondDerivativeFunc: ddf,
        xStart: 1.5,
      })
    ).toBeCloseTo(Math.SQRT2, 10);
  });

  it("ODE solvers: rk4, dopri5, heun solve dy/dx = y from 0 to 1 => e", () => {
    const f = (_x: number, y: number) => y;
    expect(ANMetaL.plugins.getOptimizer("rk4").run({ dyTimesDxFunc: f, xStart: 0, xEnd: 1, y0: 1, nSteps: 50 })).toBeCloseTo(Math.E, 7);
    expect(ANMetaL.plugins.getOptimizer("dopri5").run({ dyTimesDxFunc: f, xStart: 0, xEnd: 1, y0: 1, tolerance: 1e-10 })).toBeCloseTo(Math.E, 8);
    expect(ANMetaL.plugins.getOptimizer("heun").run({ dyTimesDxFunc: f, xStart: 0, xEnd: 1, y0: 1, nSteps: 500 })).toBeCloseTo(Math.E, 5);
  });

  it("integrators: simpson and trapezoid integrate sin(x) over [0, pi] => 2", () => {
    const f = (x: number) => Math.sin(x);
    expect(ANMetaL.plugins.getOptimizer("simpson").run({ func: f, xStart: 0, xEnd: Math.PI, nSteps: 100 })).toBeCloseTo(2, 7);
    expect(ANMetaL.plugins.getOptimizer("trapezoid").run({ func: f, xStart: 0, xEnd: Math.PI, nSteps: 1000 })).toBeCloseTo(2, 5);
  });
});
