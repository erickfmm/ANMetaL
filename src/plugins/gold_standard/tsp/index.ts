import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { evalTSPTour, generateTSPInstance } from "../../../core/nphardGenerators";
import { repairPermutation } from "../../../utils/permutation";

const tspPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const nReq = Math.max(4, Math.floor(Number(params.n ?? 20)));
    const seed = Number(params.seed ?? 0);
    const data = generateTSPInstance(
      nReq,
      seed,
      params.cities as [number, number][] | undefined,
      params.distances as number[][] | undefined
    );
    const alphabet = Array.from({ length: data.n }, (_, i) => i);
    const categorics = Array.from({ length: data.n }, () => [...alphabet]);
    return {
      id: "tsp",
      domain: "categorical",
      representation: "permutation",
      ndims: data.n,
      n: data.n,
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: null,
      categorics,
      cities: data.cities,
      distances: data.distances,
      twoOptTour: data.twoOptTour,
      twoOptLength: data.twoOptLength,
      objectiveFunction: (point: number[]) => {
        const perm = repairPermutation(point.map(Number), alphabet);
        return evalTSPTour(perm, data.distances);
      },
      preprocessFunction: (point: any[]) => point,
      repairFunction: (point: any[]) => repairPermutation(point.map(Number), alphabet),
    };
  },
};
export default tspPlugin;
