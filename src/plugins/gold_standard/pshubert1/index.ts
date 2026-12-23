import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "pshubert1",
  fixedDims: 2,
  limits: { min: [-10, -10], max: [10, 10] },
  theoreticalOptimum: -186.73091,
  func(x: number[]): number {
    const xv = x[0];
    const yv = x[1];
    let res1 = 0;
    for (let i = 1; i <= 5; i++) {
      res1 += i * Math.cos((i + 1) * xv + i);
    }
    let res2 = 0;
    for (let i = 1; i <= 5; i++) {
      res2 += i * Math.cos((i + 1) * yv + i);
    }
    const penalty = 0.5 * (Math.pow(xv + 1.42513, 2) + Math.pow(yv + 0.80032, 2));
    return res1 * res2 + penalty;
  },
});
