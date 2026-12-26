import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { evalFlowshopMakespan, generateFlowshopInstance } from "../../../core/nphardGenerators";
import { argsortPermutation } from "../../../utils/permutation";

const flowshopRealPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const n = Math.max(3, Math.floor(Number(params.n ?? 20)));
    const m = Math.max(2, Math.floor(Number(params.m ?? 5)));
    const seed = Number(params.seed ?? 0);
    const inst = generateFlowshopInstance(n, m, seed);
    return {
      id: "flowshop-real",
      domain: "real",
      ndims: inst.n,
      n: inst.n,
      m: inst.m,
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: null,
      minValue: 0,
      maxValue: 1,
      limits: { min: 0, max: 1 },
      processingTimes: inst.processingTimes,
      objectiveFunction: (point: number[]) =>
        evalFlowshopMakespan(argsortPermutation(point), inst.processingTimes),
      preprocessFunction: (point: number[]) => point,
      repairFunction: (point: number[]) => point,
    };
  },
};
export default flowshopRealPlugin;
