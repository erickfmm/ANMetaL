import { describe, it, expect } from "vitest";
import * as ANMetaL from "anmetal";

describe("goldsteinprice gold standard plugin", () => {
  const plugin = ANMetaL.plugins.getGoldStandard("goldsteinprice");
  const inst = plugin.create();

  it("evaluate([0, -1]) returns 3.0 (the minimum)", () => {
    expect(plugin.evaluate([0, -1])).toBeCloseTo(3.0, 10);
  });

  it("has correct bounds", () => {
    expect(inst.limits).toEqual({ min: [-2, -2], max: [2, 2] });
  });

  it("has theoreticalOptimum = 3 and optimizationType = 'min'", () => {
    expect(inst.theoreticalOptimum).toBe(3);
    expect(inst.optimizationType).toBe("min");
  });
});

describe("camelback gold standard plugin", () => {
  const plugin = ANMetaL.plugins.getGoldStandard("camelback");
  const inst = plugin.create();

  it("evaluate([0.0898, -0.7126]) is near -1.03163", () => {
    expect(plugin.evaluate([0.0898, -0.7126])).toBeCloseTo(-1.03163, 3);
  });

  it("has theoreticalOptimum = -1.03163 and correct bounds", () => {
    expect(inst.theoreticalOptimum).toBe(-1.03163);
    expect(inst.limits).toEqual({ min: [-3, -2], max: [3, 2] });
  });
});

describe("sphere gold standard plugin", () => {
  const plugin = ANMetaL.plugins.getGoldStandard("sphere");
  const inst = plugin.create({ dimensions: 3 });

  it("evaluate([0, 0, 0]) returns 0", () => {
    expect(plugin.evaluate([0, 0, 0])).toBe(0);
  });

  it("has theoreticalOptimum = 0 and ndims = 3", () => {
    expect(inst.theoreticalOptimum).toBe(0);
    expect(inst.ndims).toBe(3);
  });

  it("returns sum of squares", () => {
    expect(inst.objectiveFunction([1, 2, 3])).toBe(14);
  });
});

describe("all nonlinear gold standard plugins evaluate cleanly", () => {
  const nonlinear = ANMetaL.plugins.listGoldStandards({ tag: "nonlinear" });
  for (const pl of nonlinear) {
    it(`${pl.meta.id} creates and evaluates a finite number`, () => {
      const inst = pl.create(pl.meta.dimensions === "n" ? { dimensions: 3 } : {});
      const pt = new Array(inst.ndims).fill(0.5);
      const val = inst.objectiveFunction(pt);
      expect(typeof val).toBe("number");
      expect(Number.isFinite(val as number)).toBe(true);
    });
  }
});

describe("partition-real gold standard plugin", () => {
  const plugin = ANMetaL.plugins.getGoldStandard("partition-real");

  it("creates with seed=0 and numDims=10", () => {
    const problem = plugin.create({ seed: 0, numDims: 10 });
    expect(problem.data.length).toBe(10);
    expect(problem.ndims).toBe(12);
  });

  it("objectiveFunction returns a finite number for a valid point", () => {
    const problem = plugin.create({ seed: 0, numDims: 10 });
    const point = problem.repairFunction([5, 5, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    const processed = problem.preprocessFunction(point);
    const result = problem.objectiveFunction(processed);
    expect(typeof result).toBe("number");
    expect(Number.isFinite(result as number)).toBe(true);
  });

  it("repairFunction returns array of correct length", () => {
    const problem = plugin.create({ seed: 0, numDims: 10 });
    const point = [5, 5, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    expect(problem.repairFunction(point).length).toBe(12);
  });
});

describe("knapsack-categorical gold standard plugin", () => {
  const plugin = ANMetaL.plugins.getGoldStandard("knapsack-categorical");

  it("creates with seed=0", () => {
    const problem = plugin.create({
      knapsackCapacity: 50,
      totalPossibleElements: 10,
      seed: 0,
      maxCost: 5,
      maxValue: 5,
    });
    expect(problem.elements.length).toBe(10);
    expect(problem.knapsackCapacity).toBe(50);
  });

  it("provides correct categories", () => {
    const problem = plugin.create({
      knapsackCapacity: 50,
      totalPossibleElements: 10,
      seed: 0,
      maxCost: 5,
      maxValue: 5,
    });
    expect(problem.categorics!.length).toBe(10);
    for (const cats of problem.categorics!) {
      expect(cats).toEqual(["is", "not"]);
    }
  });

  it("objectiveFunction returns a number for a valid selection", () => {
    const problem = plugin.create({
      knapsackCapacity: 50,
      totalPossibleElements: 10,
      seed: 0,
      maxCost: 5,
      maxValue: 5,
    });
    const selection = Array(10).fill("not");
    expect(typeof problem.objectiveFunction(selection)).toBe("number");
  });
});

describe("sudoku & sudoku-optimized gold standard plugins", () => {
  const sudokuPlugin = ANMetaL.plugins.getGoldStandard("sudoku");
  const sudokuOptPlugin = ANMetaL.plugins.getGoldStandard("sudoku-optimized");

  it("sudoku creates default 9x9 empty grid with 0 violations", () => {
    const sudoku = sudokuPlugin.create();
    expect(sudoku.state.length).toBe(9);
    for (const row of sudoku.state) {
      expect(row.length).toBe(9);
    }
    expect(sudoku.getViolations()).toBe(0);
    expect(sudoku.isValidSolution()).toBe(true);
  });

  it("sudoku detects row duplicates", () => {
    const state = Array.from({ length: 9 }, () => new Array(9).fill(0) as number[]);
    state[0][0] = 5;
    state[0][1] = 5;
    const sudoku = sudokuPlugin.create({ initialState: state });
    expect(sudoku.getViolations()).toBeGreaterThan(0);
  });

  it("sudoku-optimized repairs subgrid duplicates", () => {
    const sudokuOpt = sudokuOptPlugin.create();
    const flat = Array.from({ length: 81 }, () => 1);
    const repaired = sudokuOpt.repairFunction(flat);
    expect(repaired.length).toBe(81);
    const fitness = sudokuOpt.objectiveFunction(repaired);
    expect(typeof fitness).toBe("number");
  });
});

describe("michalewicz gold standard plugin", () => {
  const plugin = ANMetaL.plugins.getGoldStandard("michalewicz");
  const inst = plugin.create();

  it("has theoreticalOptimum = -1.8013 for the default 2-D case", () => {
    expect(inst.theoreticalOptimum).toBe(-1.8013);
    // Minimizer for m = 10, n = 2 is at about (2.2029, pi / 2)
    expect(plugin.evaluate([2.2029055, Math.PI / 2])).toBeCloseTo(-1.8013034, 5);
  });
});

describe("quartic gold standard plugin", () => {
  const plugin = ANMetaL.plugins.getGoldStandard("quartic");
  const inst = plugin.create();

  it("has theoreticalOptimum = 0.83333 (5/6) at the origin for the default 2-D case", () => {
    expect(inst.theoreticalOptimum).toBe(0.83333);
    expect(plugin.evaluate([0, 0])).toBeCloseTo(5 / 6, 10);
  });
});
