import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "holdertable",
  fixedDims: 2,
  limits: {"min":[-10,-10],"max":[10,10]},
  theoreticalOptimum: -19.2085,
  func(x: number[]): number {
    const x1 = x[0], x2 = x[1];
    return -Math.abs(Math.sin(x1) * Math.cos(x2) * Math.exp(Math.abs(1 - Math.sqrt(x1 * x1 + x2 * x2) / Math.PI)));
  },
});
