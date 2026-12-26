import type { OptimizerPluginImpl } from "../../../core/types";

const dopri5Plugin: OptimizerPluginImpl = {
  run(params) {
    const f = params.dyTimesDxFunc as (x: number, y: number) => number;
    let x = Number(params.xStart ?? 0);
    const xEnd = Number(params.xEnd ?? 1);
    let y = Number(params.y0 ?? 1);
    const nSteps = Math.max(1, Math.floor(Number(params.nSteps ?? 50)));
    const tol = Math.max(1e-14, Number(params.tolerance ?? 1e-8));
    if (x === xEnd) return y;
    const dir = xEnd >= x ? 1 : -1;
    let h = (xEnd - x) / nSteps;
    const maxOps = 100000;

    for (let op = 0; op < maxOps && dir * (xEnd - x) > 1e-14; op++) {
      if (dir * (x + h - xEnd) > 0) h = xEnd - x;
      const k1 = f(x, y);
      const k2 = f(x + h / 5, y + h * (k1 / 5));
      const k3 = f(x + (3 * h) / 10, y + h * ((3 * k1) / 40 + (9 * k2) / 40));
      const k4 = f(x + (4 * h) / 5, y + h * ((44 * k1) / 45 - (56 * k2) / 15 + (32 * k3) / 9));
      const k5 = f(x + (8 * h) / 9, y + h * ((19372 * k1) / 6561 - (25360 * k2) / 2187 + (64448 * k3) / 6561 - (212 * k4) / 729));
      const k6 = f(x + h, y + h * ((9017 * k1) / 3168 - (355 * k2) / 33 + (46732 * k3) / 5247 + (49 * k4) / 176 - (5103 * k5) / 18656));

      const y5 = y + h * ((35 * k1) / 384 + (500 * k3) / 1113 + (125 * k4) / 192 - (2187 * k5) / 6784 + (11 * k6) / 84);
      const k7 = f(x + h, y5);
      const y4 = y + h * ((5179 * k1) / 57600 + (7571 * k3) / 16695 + (393 * k4) / 640 - (92097 * k5) / 339200 + (187 * k6) / 2100 + k7 / 40);

      const err = Math.abs(y5 - y4);
      const scale = tol * (1 + Math.max(Math.abs(y), Math.abs(y5)));
      if (err <= scale || Math.abs(h) <= 1e-14) {
        x += h;
        y = y5;
      }
      const factor = err === 0 ? 5 : Math.min(5, Math.max(0.2, 0.9 * Math.pow(scale / err, 0.2)));
      h *= factor;
    }
    return y;
  },
};
export default dopri5Plugin;
