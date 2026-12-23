import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "rosenbrock",
  limits: { min: -30, max: 30 },
  theoreticalOptimum: 0.0,
  func(x: number[]): number {
    let result = 0;
    for (let i = 0; i < x.length - 1; i++) {
      result += 100.0 * Math.pow(x[i + 1] - x[i] * x[i], 2) + Math.pow(x[i] - 1, 2);
    }
    return result;
  },
});
