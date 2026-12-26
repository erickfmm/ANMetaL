import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "trid",
  limits: (n) => ({ min: -(n * n), max: n * n }),
  theoreticalOptimum: null,
  func(x: number[]): number {
    let s1 = 0, s2 = 0;
    for (let i = 0; i < x.length; i++) {
      s1 += Math.pow(x[i] - 1, 2);
      if (i > 0) s2 += x[i] * x[i - 1];
    }
    return s1 - s2;
  },
});
