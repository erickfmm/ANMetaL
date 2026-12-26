import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "levy",
  limits: {"min":-10,"max":10},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    const n = x.length;
    const w = x.map((v) => 1 + (v - 1) / 4);
    let sum = Math.pow(Math.sin(Math.PI * w[0]), 2);
    for (let i = 0; i < n - 1; i++) {
      sum += Math.pow(w[i] - 1, 2) * (1 + 10 * Math.pow(Math.sin(Math.PI * w[i + 1]), 2));
    }
    const wn = w[n - 1];
    sum += Math.pow(wn - 1, 2) * (1 + Math.pow(Math.sin(2 * Math.PI * wn), 2));
    return sum;
  },
});
