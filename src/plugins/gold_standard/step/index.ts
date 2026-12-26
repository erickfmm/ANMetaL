import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "step",
  limits: {"min":-100,"max":100},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    let s = 0;
    for (let i = 0; i < x.length; i++) {
      const k = Math.floor(x[i] + 0.5);
      s += k * k;
    }
    return s;
  },
});
