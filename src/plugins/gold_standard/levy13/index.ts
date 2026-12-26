import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "levy13",
  fixedDims: 2,
  limits: {"min":[-10,-10],"max":[10,10]},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    const x1 = x[0], x2 = x[1];
    return Math.pow(Math.sin(3 * Math.PI * x1), 2) + Math.pow(x1 - 1, 2) * (1 + Math.pow(Math.sin(3 * Math.PI * x2), 2)) + Math.pow(x2 - 1, 2) * (1 + Math.pow(Math.sin(2 * Math.PI * x2), 2));
  },
});
