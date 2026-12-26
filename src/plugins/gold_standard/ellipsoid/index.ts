import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "ellipsoid",
  limits: {"min":-65.536,"max":65.536},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    let total = 0, running = 0;
    for (let i = 0; i < x.length; i++) { running += x[i]; total += running * running; }
    return total;
  },
});
