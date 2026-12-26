import type { OptimizerPluginImpl } from "../../../core/types";

const trapezoidPlugin: OptimizerPluginImpl = {
  run(params) {
    const f = params.func as (x: number) => number;
    const a = Number(params.xStart ?? 0);
    const b = Number(params.xEnd ?? 1);
    const n = Math.max(1, Math.floor(Number(params.nSteps ?? 100)));
    const h = (b - a) / n;
    let sum = 0.5 * (f(a) + f(b));
    for (let i = 1; i < n; i++) {
      sum += f(a + i * h);
    }
    return h * sum;
  },
};
export default trapezoidPlugin;
