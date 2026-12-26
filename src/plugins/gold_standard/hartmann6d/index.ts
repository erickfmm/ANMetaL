import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "hartmann6d",
  fixedDims: 6,
  limits: {"min":[0,0,0,0,0,0],"max":[1,1,1,1,1,1]},
  theoreticalOptimum: -3.32237,
  func(x: number[]): number {
    const alpha = [1.0, 1.2, 3.0, 3.2];
    const A = [
      [10, 3, 17, 3.5, 1.7, 8],
      [0.05, 10, 17, 0.1, 8, 14],
      [3, 3.5, 1.7, 10, 17, 8],
      [17, 8, 0.05, 10, 0.1, 14]
    ];
    const P = [
      [0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886],
      [0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991],
      [0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650],
      [0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381]
    ];
    let sum = 0;
    for (let i = 0; i < 4; i++) {
      let inner = 0;
      for (let j = 0; j < 6; j++) inner += A[i][j] * Math.pow(x[j] - P[i][j], 2);
      sum -= alpha[i] * Math.exp(-inner);
    }
    return sum;
  },
});
