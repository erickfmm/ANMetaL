import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "sumdiffpowers",
  limits: {"min":-1,"max":1},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    let s = 0;
    for (let i = 0; i < x.length; i++) s += Math.pow(Math.abs(x[i]), i + 2);
    return s;
  },
});
