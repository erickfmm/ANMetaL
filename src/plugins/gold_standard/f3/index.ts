import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "f3",
  fixedDims: 1,
  limits: { min: -10, max: 10 },
  theoreticalOptimum: -12.03125,
  func(x: number[]): number {
    let result = 0;
    for (let j = 1; j <= 5; j++) {
      result += j * Math.sin((j + 1) * x[0] + j);
    }
    return -1 * result;
  },
});
