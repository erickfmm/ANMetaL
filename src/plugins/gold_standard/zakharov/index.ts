import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "zakharov",
  limits: {"min":-5,"max":10},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    let s1 = 0, s2 = 0;
    for (let i = 0; i < x.length; i++) { s1 += x[i] * x[i]; s2 += 0.5 * (i + 1) * x[i]; }
    return s1 + s2 * s2 + Math.pow(s2, 4);
  },
});
