import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "styblinskitang",
  limits: {"min":-5,"max":5},
  theoreticalOptimum: null,
  func(x: number[]): number {
    let s = 0;
    for (let i = 0; i < x.length; i++) {
      const v = x[i];
      s += v * v * v * v - 16 * v * v + 5 * v;
    }
    return 0.5 * s;
  },
});
