import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "brown3",
  limits: { min: -1, max: 4 },
  theoreticalOptimum: 0.0,
  func(x: number[]): number {
    let result = 0;
    for (let i = 0; i < x.length - 1; i++) {
      result += Math.pow(x[i] * x[i], x[i + 1] * x[i + 1] + 1);
      result += Math.pow(x[i + 1] * x[i + 1], x[i] * x[i] + 1);
    }
    return result;
  },
});
