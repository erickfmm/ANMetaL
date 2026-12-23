import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "sphere",
  limits: { min: -100, max: 100 },
  theoreticalOptimum: 0.0,
  func(x: number[]): number {
    let result = 0;
    for (const val of x) {
      result += val * val;
    }
    return result;
  },
});
