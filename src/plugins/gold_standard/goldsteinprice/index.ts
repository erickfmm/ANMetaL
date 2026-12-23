import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "goldsteinprice",
  fixedDims: 2,
  limits: { min: [-2, -2], max: [2, 2] },
  theoreticalOptimum: 3,
  func(x: number[]): number {
    const xv = x[0];
    const yv = x[1];
    let result =
      1 +
      Math.pow(xv + yv + 1, 2) *
        (19 - 14 * xv + 3 * xv * xv - 14 * yv + 6 * xv * yv + 3 * yv * yv);
    result *=
      30 +
      Math.pow(2 * xv - 3 * yv, 2) *
        (18 - 32 * xv + 12 * xv * xv + 48 * yv - 36 * xv * yv + 27 * yv * yv);
    return result;
  },
});
