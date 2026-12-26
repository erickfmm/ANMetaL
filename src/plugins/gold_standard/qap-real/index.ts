import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { evalQAP, generateQAPInstance } from "../../../core/nphardGenerators";
import { argsortPermutation } from "../../../utils/permutation";

const qapRealPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const n = Math.max(4, Math.floor(Number(params.n ?? 12)));
    const seed = Number(params.seed ?? 0);
    const inst = generateQAPInstance(n, seed);
    return {
      id: "qap-real",
      domain: "real",
      ndims: inst.n,
      n: inst.n,
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: null,
      minValue: 0,
      maxValue: 1,
      limits: { min: 0, max: 1 },
      flows: inst.flows,
      distances: inst.distances,
      objectiveFunction: (point: number[]) => evalQAP(argsortPermutation(point), inst.flows, inst.distances),
      preprocessFunction: (point: number[]) => point,
      repairFunction: (point: number[]) => point,
    };
  },
};
export default qapRealPlugin;
