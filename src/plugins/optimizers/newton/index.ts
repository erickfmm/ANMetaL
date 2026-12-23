import type { OptimizerPluginImpl } from "../../../core/types";

const newtonPlugin: OptimizerPluginImpl = {
  run(params) {
    const func = params.func as (x: number) => number;
    const derivativeFunc = params.derivativeFunc as (x: number) => number;
    const xStart = params.xStart as number;
    const nIterations = params.nIterations as number;
    const m = (params.m as number) ?? 1;

    let x = xStart;
    for (let i = 0; i < nIterations; i++) {
      x = x - m * (func(x) / derivativeFunc(x));
    }
    return x;
  },
};

export default newtonPlugin;
