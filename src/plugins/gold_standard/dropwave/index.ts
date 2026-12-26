import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "dropwave",
  fixedDims: 2,
  limits: {"min":[-5.12,-5.12],"max":[5.12,5.12]},
  theoreticalOptimum: -1,
  func(x: number[]): number {
    const r2 = x[0] * x[0] + x[1] * x[1];
    return -(1 + Math.cos(12 * Math.sqrt(r2))) / (0.5 * r2 + 2);
  },
});
