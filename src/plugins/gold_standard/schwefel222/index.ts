import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "schwefel222",
  limits: {"min":-100,"max":100},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    let sum = 0, prod = 1;
    for (let i = 0; i < x.length; i++) { const a = Math.abs(x[i]); sum += a; prod *= a; }
    return sum + prod;
  },
});
