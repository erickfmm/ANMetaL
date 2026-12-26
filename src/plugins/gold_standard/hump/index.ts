import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "hump",
  fixedDims: 2,
  limits: {"min":[-5,-5],"max":[5,5]},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    const x1 = x[0], x2 = x[1];
    return 4 * x1 * x1 - 2.1 * Math.pow(x1, 4) + Math.pow(x1, 6) / 3 + x1 * x2 - 4 * x2 * x2 + 4 * Math.pow(x2, 4) + 1.031628453489877;
  },
});
