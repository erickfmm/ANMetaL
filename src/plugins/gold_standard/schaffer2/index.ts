import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "schaffer2",
  fixedDims: 2,
  limits: {"min":[-100,-100],"max":[100,100]},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    const x1 = x[0], x2 = x[1];
    const num = Math.pow(Math.sin(x1 * x1 - x2 * x2), 2) - 0.5;
    const den = Math.pow(1 + 0.001 * (x1 * x1 + x2 * x2), 2);
    return 0.5 + num / den;
  },
});
