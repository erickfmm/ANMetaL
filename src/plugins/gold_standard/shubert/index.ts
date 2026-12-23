import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "shubert",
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
    return res1 * res2;
  },
});
