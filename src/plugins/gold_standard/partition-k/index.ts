import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { evalPartitionK, generatePartitionData } from "../../../core/nphardGenerators";

const partitionKPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const numDims = Math.max(3, Math.floor(Number(params.numDims ?? 15)));
    const k = Math.max(2, Math.floor(Number(params.k ?? 3)));
    const seed = Number(params.seed ?? 0);
    const data = generatePartitionData(numDims, seed, params.data as number[] | undefined);
    const n = data.length;
    const groups = Array.from({ length: k }, (_, i) => i + 1);
    const categorics = Array.from({ length: n }, () => [...groups]);
    return {
      id: "partition-k",
      domain: "categorical",
      representation: "categorical",
      ndims: n,
      k,
      data,
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: 0,
      categorics,
      objectiveFunction: (point: (number | string)[]) =>
        evalPartitionK(point.map((v) => Number(v) - 1), data, k),
      preprocessFunction: (point: any[]) => point,
      repairFunction: (point: any[]) => point,
    };
  },
};
export default partitionKPlugin;
