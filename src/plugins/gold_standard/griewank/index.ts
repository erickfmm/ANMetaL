import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "griewank",
  limits: { min: -600, max: 600 },
  theoreticalOptimum: 0.0,
  func(x: number[]): number {
    let rSum = 0;
    for (const val of x) {
      rSum += val * val;
    }
    let rProd = 1;
    for (let i = 0; i < x.length; i++) {
      rProd *= Math.cos(x[i] / Math.sqrt(i + 1));
    }
    return (1 / 4000.0) * rSum - rProd + 1;
  },
});
