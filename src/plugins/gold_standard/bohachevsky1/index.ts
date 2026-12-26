import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "bohachevsky1",
  fixedDims: 2,
  limits: {"min":[-100,-100],"max":[100,100]},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    const x1 = x[0], x2 = x[1];
    return x1 * x1 + 2 * x2 * x2 - 0.3 * Math.cos(3 * Math.PI * x1) - 0.4 * Math.cos(4 * Math.PI * x2) + 0.7;
  },
});
