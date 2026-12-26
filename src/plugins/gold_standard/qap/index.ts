import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { evalQAP, generateQAPInstance } from "../../../core/nphardGenerators";
import { repairPermutation } from "../../../utils/permutation";

const qapPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const nReq = Math.max(4, Math.floor(Number(params.n ?? 12)));
    const seed = Number(params.seed ?? 0);
    const inst = generateQAPInstance(
      nReq,
      seed,
      params.flows as number[][] | undefined,
      params.distances as number[][] | undefined
    );
    const alphabet = Array.from({ length: inst.n }, (_, i) => i);
    const categorics = Array.from({ length: inst.n }, () => [...alphabet]);
    return {
      id: "qap",
      domain: "categorical",
      representation: "permutation",
      ndims: inst.n,
      n: inst.n,
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: null,
      categorics,
      flows: inst.flows,
      weights: inst.flows,
      distances: inst.distances,
      objectiveFunction: (point: number[]) => {
        const perm = repairPermutation(point.map(Number), alphabet);
        return evalQAP(perm, inst.flows, inst.distances);
      },
      preprocessFunction: (point: any[]) => point,
      repairFunction: (point: any[]) => repairPermutation(point.map(Number), alphabet),
    };
  },
};
export default qapPlugin;
