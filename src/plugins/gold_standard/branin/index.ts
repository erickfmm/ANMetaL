import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "branin",
  fixedDims: 2,
  limits: {"min":[-5,0],"max":[10,15]},
  theoreticalOptimum: 0.397887,
  func(x: number[]): number {
    const x1 = x[0], x2 = x[1];
    const a = 1, b = 5.1 / (4 * Math.PI * Math.PI), c = 5 / Math.PI, r = 6, s = 10, t = 1 / (8 * Math.PI);
    return a * Math.pow(x2 - b * x1 * x1 + c * x1 - r, 2) + s * (1 - t) * Math.cos(x1) + s;
  },
});
