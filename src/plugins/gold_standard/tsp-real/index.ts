import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { evalTSPTour, generateTSPInstance } from "../../../core/nphardGenerators";
import { argsortPermutation } from "../../../utils/permutation";

const tspRealPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const n = Math.max(4, Math.floor(Number(params.n ?? 20)));
    const seed = Number(params.seed ?? 0);
    const data = generateTSPInstance(n, seed);
    return {
      id: "tsp-real",
      domain: "real",
      ndims: data.n,
      n: data.n,
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: null,
      minValue: 0,
      maxValue: 1,
      limits: { min: 0, max: 1 },
      cities: data.cities,
      distances: data.distances,
      twoOptLength: data.twoOptLength,
      objectiveFunction: (point: number[]) => evalTSPTour(argsortPermutation(point), data.distances),
      preprocessFunction: (point: number[]) => point,
      repairFunction: (point: number[]) => point,
    };
  },
};
export default tspRealPlugin;
