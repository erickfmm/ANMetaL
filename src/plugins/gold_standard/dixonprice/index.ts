import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "dixonprice",
  limits: {"min":-10,"max":10},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    let s = Math.pow(x[0] - 1, 2);
    for (let i = 1; i < x.length; i++) {
      s += (i + 1) * Math.pow(2 * x[i] * x[i] - x[i - 1], 2);
    }
    return s;
  },
});
