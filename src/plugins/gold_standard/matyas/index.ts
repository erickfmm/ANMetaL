import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "matyas",
  fixedDims: 2,
  limits: {"min":[-10,-10],"max":[10,10]},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    const x1 = x[0], x2 = x[1];
    return 0.26 * (x1 * x1 + x2 * x2) - 0.48 * x1 * x2;
  },
});
