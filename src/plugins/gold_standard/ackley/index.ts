import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "ackley",
  limits: {"min":-32.768,"max":32.768},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    const n = x.length;
    let sumSq = 0, sumCos = 0;
    for (let i = 0; i < n; i++) { sumSq += x[i] * x[i]; sumCos += Math.cos(2 * Math.PI * x[i]); }
    return -20 * Math.exp(-0.2 * Math.sqrt(sumSq / n)) - Math.exp(sumCos / n) + 20 + Math.E;
  },
});
