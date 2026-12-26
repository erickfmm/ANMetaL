import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "beale",
  fixedDims: 2,
  limits: {"min":[-4.5,-4.5],"max":[4.5,4.5]},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    const x1 = x[0], x2 = x[1];
    return Math.pow(1.5 - x1 + x1 * x2, 2) + Math.pow(2.25 - x1 + x1 * x2 * x2, 2) + Math.pow(2.625 - x1 + x1 * x2 * x2 * x2, 2);
  },
});
