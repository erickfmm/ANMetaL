import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "quartic-2d",
  fixedDims: 2,
  limits: { min: [-10, -10], max: [10, 10] },
  theoreticalOptimum: -0.35239,
  func(x: number[]): number {
    const xv = x[0];
    const yv = x[1];
    return Math.pow(xv, 4) / 4 - (xv * xv) / 2 + xv / 10 + (yv * yv) / 2;
  },
});
