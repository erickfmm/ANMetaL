import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "brown1",
  limits: { min: -1, max: 4 },
  theoreticalOptimum: 2.0,
  func(x: number[]): number {
    let result = 0;
    for (const val of x) {
      result += val - 3;
    }
    result = result * result;
    for (let i = 0; i < x.length - 1; i++) {
      result +=
        Math.pow(10, -3) * Math.pow(x[i] - 3, 2) -
        (x[i] - x[i + 1]) +
        Math.exp(20 * (x[i] - x[i + 1]));
    }
    return result;
  },
});
