import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { evalNQueens } from "../../../core/nphardGenerators";
import { argsortPermutation } from "../../../utils/permutation";

const nqueensRealPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const n = Math.max(4, Math.floor(Number(params.n ?? 12)));
    return {
      id: "nqueens-real",
      domain: "real",
      ndims: n,
      n,
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: 0,
      minValue: 0,
      maxValue: 1,
      limits: { min: 0, max: 1 },
      objectiveFunction: (point: number[]) => evalNQueens(argsortPermutation(point)),
      preprocessFunction: (point: number[]) => point,
      repairFunction: (point: number[]) => point,
    };
  },
};
export default nqueensRealPlugin;
