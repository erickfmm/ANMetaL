import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "schwefel221",
  limits: {"min":-100,"max":100},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    let m = 0;
    for (let i = 0; i < x.length; i++) { const a = Math.abs(x[i]); if (a > m) m = a; }
    return m;
  },
});
