import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "sumsquares",
  limits: { min: -10, max: 10 },
  theoreticalOptimum: 0.0,
  func(x: number[]): number {
    let result = 0;
    for (let i = 0; i < x.length; i++) {
      result += (i + 1) * x[i] * x[i];
    }
    return result;
  },
});
