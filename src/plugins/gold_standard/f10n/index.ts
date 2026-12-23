import { createNonlinearBenchmarkImpl } from "../../../core/nonlinearHelper";

export default createNonlinearBenchmarkImpl({
  id: "f10n",
  limits: { min: -10, max: 10 },
  theoreticalOptimum: 0.0,
  func(x: number[]): number {
    let result = 0;
    for (let i = 0; i < x.length - 1; i++) {
      result +=
        Math.pow(x[i] - 1, 2) * (1 + 10 * Math.pow(Math.sin(Math.PI * x[i + 1]), 2));
    }
    result += 10 * Math.pow(Math.sin(Math.PI * x[0]), 2);
    result += Math.pow(x[x.length - 1] - 1, 2);
    return (Math.PI / x.length) * result;
  },
});
