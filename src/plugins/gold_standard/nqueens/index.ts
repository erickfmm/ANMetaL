import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { evalNQueens } from "../../../core/nphardGenerators";

const nqueensPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const n = Math.max(4, Math.floor(Number(params.n ?? 8)));
    const cols = Array.from({ length: n }, (_, i) => i + 1);
    const categorics = Array.from({ length: n }, () => [...cols]);
    return {
      id: "nqueens",
      domain: "categorical",
      representation: "permutation",
      ndims: n,
      n,
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: 0,
      categorics,
      objectiveFunction: (point: (number | string)[]) => evalNQueens(point.map(Number)),
      preprocessFunction: (point: any[]) => point,
      repairFunction: (point: any[]) => point,
    };
  },
};
export default nqueensPlugin;
