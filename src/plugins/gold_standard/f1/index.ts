import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "f1",
  fixedDims: 1,
  limits: { min: 0, max: 1 },
  theoreticalOptimum: -1.12323,
  func(x: number[]): number {
    const xv = x[0];
    let result = 2 * Math.pow(xv - 0.75, 2);
    result += Math.sin(5 * Math.PI * xv - 0.4 * Math.PI);
    result -= 0.125;
    return result;
  },
});
