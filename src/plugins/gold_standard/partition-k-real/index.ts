import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { evalPartitionK, generatePartitionData } from "../../../core/nphardGenerators";

const partitionKRealPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const numDims = Math.max(3, Math.floor(Number(params.numDims ?? 30)));
    const k = Math.max(2, Math.floor(Number(params.k ?? 3)));
    const seed = Number(params.seed ?? 0);
    const data = generatePartitionData(numDims, seed);
    return {
      id: "partition-k-real",
      domain: "real",
      ndims: data.length,
      k,
      data,
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: 0,
      minValue: 0,
      maxValue: 1,
      limits: { min: 0, max: 1 },
      objectiveFunction: (point: number[]) =>
        evalPartitionK(
          point.map((v) => Math.min(k - 1, Math.max(0, Math.floor(v * k)))),
          data,
          k
        ),
      preprocessFunction: (point: number[]) => point,
      repairFunction: (point: number[]) => point,
    };
  },
};
export default partitionKRealPlugin;
