import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "hartmann3d",
  fixedDims: 3,
  limits: {"min":[0,0,0],"max":[1,1,1]},
  theoreticalOptimum: -3.86278,
  func(x: number[]): number {
    const alpha = [1.0, 1.2, 3.0, 3.2];
    const A = [[3.0, 10, 30], [0.1, 10, 35], [3.0, 10, 30], [0.1, 10, 35]];
    const P = [[0.3689, 0.1170, 0.2673], [0.4699, 0.4387, 0.7470], [0.1091, 0.8732, 0.5547], [0.03815, 0.5743, 0.8828]];
    let sum = 0;
    for (let i = 0; i < 4; i++) {
      let inner = 0;
      for (let j = 0; j < 3; j++) inner += A[i][j] * Math.pow(x[j] - P[i][j], 2);
      sum -= alpha[i] * Math.exp(-inner);
    }
    return sum;
  },
});
