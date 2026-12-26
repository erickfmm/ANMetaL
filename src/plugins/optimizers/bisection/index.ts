import type { OptimizerPluginImpl } from "../../../core/types";

const bisectionPlugin: OptimizerPluginImpl = {
  run(params) {
    const f = params.func as (x: number) => number;
    let a = Number(params.xStart);
    let b = Number(params.xEnd);
    const maxIter = Math.max(1, Math.floor(Number(params.nIterations ?? 100)));
    const tol = Number(params.tolerance ?? 1e-10);
    let fa = f(a);
    const fb = f(b);
    if (fa === 0) return a;
    if (fb === 0) return b;
    if (fa * fb > 0) {
      throw new Error("Bisection requires f(xStart) and f(xEnd) to have opposite signs");
    }
    let mid = 0.5 * (a + b);
    for (let i = 0; i < maxIter; i++) {
      mid = 0.5 * (a + b);
      const fm = f(mid);
      if (Math.abs(fm) <= tol || 0.5 * Math.abs(b - a) <= tol) return mid;
      if (fa * fm < 0) { b = mid; } else { a = mid; fa = fm; }
    }
    return mid;
  },
};
export default bisectionPlugin;
