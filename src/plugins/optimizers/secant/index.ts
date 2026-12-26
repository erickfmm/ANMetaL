import type { OptimizerPluginImpl } from "../../../core/types";

const secantPlugin: OptimizerPluginImpl = {
  run(params) {
    const f = params.func as (x: number) => number;
    let x0 = Number(params.x0);
    let x1 = Number(params.x1);
    const maxIter = Math.max(1, Math.floor(Number(params.nIterations ?? 100)));
    const tol = Number(params.tolerance ?? 1e-10);
    let f0 = f(x0);
    let f1 = f(x1);
    for (let i = 0; i < maxIter; i++) {
      const denom = f1 - f0;
      if (Math.abs(denom) < 1e-15) return x1;
      const x2 = x1 - f1 * ((x1 - x0) / denom);
      if (Math.abs(x2 - x1) <= tol || Math.abs(f(x2)) <= tol) return x2;
      x0 = x1; f0 = f1;
      x1 = x2; f1 = f(x1);
    }
    return x1;
  },
};
export default secantPlugin;
