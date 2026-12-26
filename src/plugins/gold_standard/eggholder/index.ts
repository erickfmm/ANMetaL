import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "eggholder",
  fixedDims: 2,
  limits: {"min":[-512,-512],"max":[512,512]},
  theoreticalOptimum: -959.6407,
  func(x: number[]): number {
    const x1 = x[0], x2 = x[1];
    return -(x2 + 47) * Math.sin(Math.sqrt(Math.abs(x2 + x1 / 2 + 47))) - x1 * Math.sin(Math.sqrt(Math.abs(x1 - (x2 + 47))));
  },
});
