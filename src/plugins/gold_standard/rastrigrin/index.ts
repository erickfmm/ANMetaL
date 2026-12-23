import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "rastrigrin",
  limits: { min: -5.12, max: 5.12 },
  theoreticalOptimum: 0.0,
  func(x: number[]): number {
    let result = 0;
    for (const val of x) {
      result += val * val - 10 * Math.cos(2 * Math.PI * val) + 10;
    }
    return result;
  },
});
