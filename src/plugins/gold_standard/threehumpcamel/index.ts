import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "threehumpcamel",
  fixedDims: 2,
  limits: {"min":[-5,-5],"max":[5,5]},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    const x1 = x[0], x2 = x[1];
    return 2 * x1 * x1 - 1.05 * Math.pow(x1, 4) + Math.pow(x1, 6) / 6 + x1 * x2 + x2 * x2;
  },
});
