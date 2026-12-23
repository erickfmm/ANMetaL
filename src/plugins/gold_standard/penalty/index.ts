import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

function yi(xi: number): number {
  return 1 + (xi + 1) / 4;
}

function u(xi: number, a: number, k: number, m: number): number {
  if (xi > a) {
    return k * Math.pow(xi - a, m);
  }
  if (xi >= -a) {
    return 0;
  }
  return k * Math.pow(-xi - a, m);
}

export default createNonlinearBenchmarkImpl({
  id: "penalty",
  limits: { min: -50, max: 50 },
  theoreticalOptimum: 0.0,
  func(x: number[]): number {
    let sumU = 0;
    for (const val of x) {
      sumU += u(val, 10, 100, 4);
    }
    let result = 0;
    for (let i = 0; i < x.length - 1; i++) {
      result +=
        Math.pow(yi(x[i]) - 1, 2) *
        (1 + 10 * Math.pow(Math.sin(Math.PI * yi(x[i + 1])), 2));
    }
    result += 10 * Math.sin(Math.PI * yi(x[0]));
    result += Math.pow(yi(x[x.length - 1]) + 1, 2);
    result = (Math.PI / x.length) * result;
    return result + sumU;
  },
});
