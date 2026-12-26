import type { OptimizerPluginImpl } from "../../../core/types";

const heunPlugin: OptimizerPluginImpl = {
  run(params) {
    const f = params.dyTimesDxFunc as (x: number, y: number) => number;
    let x = Number(params.xStart ?? 0);
    const xEnd = Number(params.xEnd ?? 1);
    let y = Number(params.y0 ?? 1);
    const nSteps = Math.max(1, Math.floor(Number(params.nSteps ?? 100)));
    const h = (xEnd - x) / nSteps;
    for (let i = 0; i < nSteps; i++) {
      const k1 = f(x, y);
      const k2 = f(x + h, y + h * k1);
      y += 0.5 * h * (k1 + k2);
      x += h;
    }
    return y;
  },
};
export default heunPlugin;
