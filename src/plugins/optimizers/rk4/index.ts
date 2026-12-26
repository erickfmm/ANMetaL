import type { OptimizerPluginImpl } from "../../../core/types";

const rk4Plugin: OptimizerPluginImpl = {
  run(params) {
    const f = params.dyTimesDxFunc as (x: number, y: number) => number;
    let x = Number(params.xStart ?? 0);
    const xEnd = Number(params.xEnd ?? 1);
    let y = Number(params.y0 ?? 1);
    const nSteps = Math.max(1, Math.floor(Number(params.nSteps ?? 100)));
    const h = (xEnd - x) / nSteps;
    for (let i = 0; i < nSteps; i++) {
      const k1 = f(x, y);
      const k2 = f(x + 0.5 * h, y + 0.5 * h * k1);
      const k3 = f(x + 0.5 * h, y + 0.5 * h * k2);
      const k4 = f(x + h, y + h * k3);
      y += (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
      x += h;
    }
    return y;
  },
};
export default rk4Plugin;
