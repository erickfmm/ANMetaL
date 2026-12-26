import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "perm",
  limits: (n) => ({ min: -n, max: n }),
  theoreticalOptimum: 0,
  func(x: number[]): number {
    const n = x.length;
    const beta = 0.5;
    let outer = 0;
    for (let j = 1; j <= n; j++) {
      let inner = 0;
      for (let i = 1; i <= n; i++) {
        inner += (Math.pow(i, j) + beta) * (Math.pow(x[i - 1] / i, j) - 1);
      }
      outer += inner * inner;
    }
    return outer;
  },
});
