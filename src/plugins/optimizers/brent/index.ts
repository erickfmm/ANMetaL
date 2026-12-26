import type { OptimizerPluginImpl } from "../../../core/types";

const brentPlugin: OptimizerPluginImpl = {
  run(params) {
    const f = params.func as (x: number) => number;
    let a = Number(params.xStart);
    let b = Number(params.xEnd);
    const maxIter = Math.max(1, Math.floor(Number(params.nIterations ?? 100)));
    const tol = Number(params.tolerance ?? 1e-12);
    let fa = f(a);
    let fb = f(b);
    if (fa === 0) return a;
    if (fb === 0) return b;
    if (fa * fb > 0) {
      throw new Error("Brent's method requires f(xStart) and f(xEnd) to have opposite signs");
    }
    if (Math.abs(fa) < Math.abs(fb)) { [a, b] = [b, a]; [fa, fb] = [fb, fa]; }
    let c = a, fc = fa, d = b - a, s = b;
    let mflag = true;

    for (let iter = 0; iter < maxIter; iter++) {
      if (Math.abs(fb) <= tol || Math.abs(b - a) <= tol) return b;
      if (fa !== fc && fb !== fc) {
        s =
          (a * fb * fc) / ((fa - fb) * (fa - fc)) +
          (b * fa * fc) / ((fb - fa) * (fb - fc)) +
          (c * fa * fb) / ((fc - fa) * (fc - fb));
      } else {
        s = b - fb * ((b - a) / (fb - fa));
      }
      const lo = Math.min((3 * a + b) / 4, b);
      const hi = Math.max((3 * a + b) / 4, b);
      const cond1 = s < lo || s > hi;
      const cond2 = mflag && Math.abs(s - b) >= 0.5 * Math.abs(b - c);
      const cond3 = !mflag && Math.abs(s - b) >= 0.5 * Math.abs(c - d);
      const cond4 = mflag && Math.abs(b - c) < tol;
      const cond5 = !mflag && Math.abs(c - d) < tol;
      if (cond1 || cond2 || cond3 || cond4 || cond5) {
        s = 0.5 * (a + b);
        mflag = true;
      } else {
        mflag = false;
      }
      const fs = f(s);
      d = c; c = b; fc = fb;
      if (fa * fs < 0) { b = s; fb = fs; } else { a = s; fa = fs; }
      if (Math.abs(fa) < Math.abs(fb)) { [a, b] = [b, a]; [fa, fb] = [fb, fa]; }
    }
    return b;
  },
};
export default brentPlugin;
