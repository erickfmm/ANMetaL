import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "booth",
  fixedDims: 2,
  limits: {"min":[-10,-10],"max":[10,10]},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    const x1 = x[0], x2 = x[1];
    return Math.pow(x1 + 2 * x2 - 7, 2) + Math.pow(2 * x1 + x2 - 5, 2);
  },
});
