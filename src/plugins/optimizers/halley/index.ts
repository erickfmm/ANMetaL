import type { OptimizerPluginImpl } from "../../../core/types";

const halleyPlugin: OptimizerPluginImpl = {
  run(params) {
    const f = params.func as (x: number) => number;
    const df = params.derivativeFunc as (x: number) => number;
    const ddf = params.secondDerivativeFunc as (x: number) => number;
    let x = Number(params.xStart ?? 1);
    const maxIter = Math.max(1, Math.floor(Number(params.nIterations ?? 20)));
    const tol = Number(params.tolerance ?? 1e-12);
    for (let i = 0; i < maxIter; i++) {
      const fx = f(x);
      if (Math.abs(fx) <= tol) return x;
      const dfx = df(x);
      const ddfx = ddf(x);
      const denom = 2 * dfx * dfx - fx * ddfx;
      if (Math.abs(denom) < 1e-15) break;
      const step = (2 * fx * dfx) / denom;
      x -= step;
      if (Math.abs(step) <= tol) return x;
    }
    return x;
  },
};
export default halleyPlugin;
