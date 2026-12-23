import { PartitionSubsetBase } from "../../../core/PartitionSubsetBase";
import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";

class PartitionReal extends PartitionSubsetBase {
  objectiveFunction(point: number[]): number | false {
    const [sum1, sum2] = this.getSums(point);
    if (sum1 === false || sum2 === false) return false;
    return Math.abs(sum1 - sum2);
  }
}

const partitionRealPlugin: GoldStandardPluginImpl = {
  create(params): GoldStandardInstance {
    const seed = Number(params.seed ?? 0);
    const numDims = Number(params.numDims ?? 10);
    const data = params.data as number[] | undefined;
    const problem = new PartitionReal(seed, numDims, data);

    return {
      id: "partition-real",
      domain: "real",
      ndims: problem.ndim,
      ndim: problem.ndim,
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: 0,
      minValue: problem.min_x,
      maxValue: problem.max_x,
      min_x: problem.min_x,
      max_x: problem.max_x,
      limits: { min: problem.min_x, max: problem.max_x },
      data: problem.data,
      objectiveFunction: (point: number[]) => problem.objectiveFunction(point),
      preprocessFunction: (point: number[]) => problem.preprocessFunction(point),
      repairFunction: (point: number[]) => problem.repairFunction(point),
      isValid: (point: number[]) => problem.isValid(point),
      getSums: (point: number[]) => problem.getSums(point),
    };
  },
};

export default partitionRealPlugin;
