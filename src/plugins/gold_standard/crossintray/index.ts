import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "crossintray",
  fixedDims: 2,
  limits: {"min":[-10,-10],"max":[10,10]},
  theoreticalOptimum: -2.06261,
  func(x: number[]): number {
    const x1 = x[0], x2 = x[1];
    const inner = Math.abs(Math.sin(x1) * Math.sin(x2) * Math.exp(Math.abs(100 - Math.sqrt(x1 * x1 + x2 * x2) / Math.PI))) + 1;
    return -0.0001 * Math.pow(inner, 0.1);
  },
});
