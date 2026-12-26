import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "powellsingular",
  dimMultiple: 4,
  limits: {"min":-4,"max":5},
  theoreticalOptimum: 0,
  func(x: number[]): number {
    let s = 0;
    for (let k = 0; k + 3 < x.length; k += 4) {
      const a = x[k], b = x[k + 1], c = x[k + 2], d = x[k + 3];
      s += Math.pow(a + 10 * b, 2) + 5 * Math.pow(c - d, 2) + Math.pow(b - 2 * c, 4) + 10 * Math.pow(a - d, 4);
    }
    return s;
  },
});
