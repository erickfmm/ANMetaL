import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { evalLABSMerit } from "../../../core/nphardGenerators";

const labsRealPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const n = Math.max(4, Math.floor(Number(params.n ?? 32)));
    return {
      id: "labs-real",
      domain: "real",
      ndims: n,
      n,
      toMax: true,
      optimizationType: "max",
      theoreticalOptimum: null,
      minValue: -1,
      maxValue: 1,
      limits: { min: -1, max: 1 },
      objectiveFunction: (point: number[]) => evalLABSMerit(point.map((v) => (v >= 0 ? 1 : -1))),
      preprocessFunction: (point: number[]) => point,
      repairFunction: (point: number[]) => point,
    };
  },
};
export default labsRealPlugin;
