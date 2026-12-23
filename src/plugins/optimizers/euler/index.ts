import type { OptimizerPluginImpl } from "../../../core/types";

const eulerPlugin: OptimizerPluginImpl = {
  run(params) {
    const dyTimesDxFunc = params.dyTimesDxFunc as (x: number, y: number) => number;
    const xStart = params.xStart as number;
    const xEnd = params.xEnd as number;
    const y0 = params.y0 as number;
    const nSteps = params.nSteps as number;

    const h = (xEnd - xStart) / nSteps;
    let x = xStart;
    let y = y0;
    for (let i = 0; i < nSteps; i++) {
      y = y + h * dyTimesDxFunc(x, y);
      x = x + h;
    }
    return y;
  },
};

export default eulerPlugin;
