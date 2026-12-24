import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "quartic",
  limits: { min: -1.28, max: 1.28 },
  theoreticalOptimum: 0.83333,
  func(x: number[]): number {
    let result = 0;
    for (let i = 0; i < x.length; i++) {
      result += (i + 1) * Math.pow(x[i], 4) + 1 / (i + 2);
    }
    return result;
  },
});
