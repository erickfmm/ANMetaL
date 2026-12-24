import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "michalewicz",
  limits: { min: 0, max: Math.PI },
  theoreticalOptimum: -1.8013,
  func(x: number[]): number {
    const m = 10;
    let result = 0;
    for (let i = 0; i < x.length; i++) {
      result +=
        Math.sin(x[i]) * Math.pow(Math.sin(((i + 1) * x[i] * x[i]) / Math.PI), 2 * m);
    }
    return -result;
  },
});
