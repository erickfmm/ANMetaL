import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "schwefel",
  limits: { min: -500, max: 500 },
  theoreticalOptimum: 0.0,
  func(x: number[]): number {
    let result = 0;
    for (const val of x) {
      result += val * Math.sin(Math.sqrt(Math.abs(val)));
    }
    return 418.9829 * x.length - result;
  },
});
