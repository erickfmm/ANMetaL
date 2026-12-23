import { describe, it, expect } from "vitest";
import * as ANMetaL from "anmetal";

describe("euler optimizer plugin", () => {
  it("approximates e for dy/dx=y with y(0)=1", () => {
    const euler = ANMetaL.plugins.getOptimizer("euler");
    const result = euler.run({
      dyTimesDxFunc: (_x: number, y: number) => y,
      xStart: 0,
      xEnd: 1,
      y0: 1,
      nSteps: 1000,
    });
    expect(result).toBeCloseTo(Math.E, 1);
    expect(Math.abs(result - Math.E)).toBeLessThan(0.01);
  });
});

describe("newton optimizer plugin", () => {
  it("finds root of x^2 - 4 = 0 starting at x=3", () => {
    const newton = ANMetaL.plugins.getOptimizer("newton");
    const root = newton.run({
      func: (x: number) => x * x - 4,
      derivativeFunc: (x: number) => 2 * x,
      xStart: 3,
      nIterations: 20,
    });
    expect(root).toBeCloseTo(2.0, 3);
    expect(Math.abs(root - 2.0)).toBeLessThan(0.001);
  });

  it("works with multiplicity m=1 (explicit)", () => {
    const newton = ANMetaL.plugins.getOptimizer("newton");
    const root = newton.run({
      func: (x: number) => x * x - 4,
      derivativeFunc: (x: number) => 2 * x,
      xStart: 3,
      nIterations: 10,
      m: 1,
    });
    expect(root).toBeCloseTo(2.0, 3);
  });
});
