import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "alpine",
  limits: {"min":0,"max":10},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    let s = 0;
    for (let i = 0; i < x.length; i++) s += Math.abs(x[i] * Math.sin(x[i]) + 0.1 * x[i]);
    return s;
  },
});
