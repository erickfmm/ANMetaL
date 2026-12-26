import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { evalFlowshopMakespan, generateFlowshopInstance } from "../../../core/nphardGenerators";
import { repairPermutation } from "../../../utils/permutation";

const flowshopPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const nReq = Math.max(3, Math.floor(Number(params.n ?? 20)));
    const mReq = Math.max(2, Math.floor(Number(params.m ?? 5)));
    const seed = Number(params.seed ?? 0);
    const inst = generateFlowshopInstance(nReq, mReq, seed, params.processingTimes as number[][] | undefined);
    const alphabet = Array.from({ length: inst.n }, (_, i) => i);
    const categorics = Array.from({ length: inst.n }, () => [...alphabet]);
    return {
      id: "flowshop",
      domain: "categorical",
      representation: "permutation",
      ndims: inst.n,
      n: inst.n,
      m: inst.m,
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: null,
      categorics,
      processingTimes: inst.processingTimes,
      objectiveFunction: (point: number[]) => {
        const perm = repairPermutation(point.map(Number), alphabet);
        return evalFlowshopMakespan(perm, inst.processingTimes);
      },
      preprocessFunction: (point: any[]) => point,
      repairFunction: (point: any[]) => repairPermutation(point.map(Number), alphabet),
    };
  },
};
export default flowshopPlugin;
