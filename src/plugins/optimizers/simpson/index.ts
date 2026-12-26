import type { OptimizerPluginImpl } from "../../../core/types";

const simpsonPlugin: OptimizerPluginImpl = {
  run(params) {
    const f = params.func as (x: number) => number;
    const a = Number(params.xStart ?? 0);
    const b = Number(params.xEnd ?? 1);
    let n = Math.max(2, Math.floor(Number(params.nSteps ?? 100)));
    if (n % 2 !== 0) n += 1;
    const h = (b - a) / n;
    let sum = f(a) + f(b);
    for (let i = 1; i < n; i++) {
      sum += (i % 2 === 0 ? 2 : 4) * f(a + i * h);
    }
    return (h / 3) * sum;
  },
};
export default simpsonPlugin;
