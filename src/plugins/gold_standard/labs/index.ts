import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { evalLABSMerit } from "../../../core/nphardGenerators";

const labsPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const n = Math.max(4, Math.floor(Number(params.n ?? 32)));
    const categorics = Array.from({ length: n }, () => ["-1", "1"]);
    return {
      id: "labs",
      domain: "categorical",
      representation: "binary",
      ndims: n,
      n,
      toMax: true,
      optimizationType: "max",
      theoreticalOptimum: null,
      categorics,
      objectiveFunction: (point: (number | string)[]) => {
        const seq = point.map((v) => (Number(v) >= 0 ? 1 : -1));
        return evalLABSMerit(seq);
      },
      preprocessFunction: (point: any[]) => point,
      repairFunction: (point: any[]) => point,
    };
  },
};
export default labsPlugin;
