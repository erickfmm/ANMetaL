import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { firstFitBins, generateBinPackingSizes } from "../../../core/nphardGenerators";
import { argsortPermutation } from "../../../utils/permutation";

const binPackingRealPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const n = Math.max(4, Math.floor(Number(params.n ?? 25)));
    const capacity = Math.max(2, Number(params.capacity ?? 20));
    const seed = Number(params.seed ?? 0);
    const sizes = generateBinPackingSizes(n, capacity, seed);
    return {
      id: "binpacking-real",
      domain: "real",
      ndims: sizes.length,
      n: sizes.length,
      capacity,
      sizes,
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: null,
      minValue: 0,
      maxValue: 1,
      limits: { min: 0, max: 1 },
      objectiveFunction: (point: number[]) => firstFitBins(argsortPermutation(point), sizes, capacity),
      preprocessFunction: (point: number[]) => point,
      repairFunction: (point: number[]) => point,
    };
  },
};
export default binPackingRealPlugin;
