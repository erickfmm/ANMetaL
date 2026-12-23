import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "camelback",
  fixedDims: 2,
  limits: { min: [-3, -2], max: [3, 2] },
  theoreticalOptimum: -1.03163,
  func(x: number[]): number {
    const xv = x[0];
    const yv = x[1];
    let result = (4 - 2.1 * xv * xv + Math.pow(xv, 4) / 3.0) * (xv * xv);
    result += xv * yv;
    result += (4 * yv * yv - 4) * (yv * yv);
    return result;
  },
});
