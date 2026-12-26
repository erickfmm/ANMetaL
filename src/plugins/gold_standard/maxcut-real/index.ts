import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { evalMaxCut, generateRandomGraph } from "../../../core/nphardGenerators";

const maxCutRealPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const n = Math.max(4, Math.floor(Number(params.n ?? 30)));
    const p = Number(params.p ?? 0.2);
    const seed = Number(params.seed ?? 0);
    const graph = generateRandomGraph(n, p, seed);
    return {
      id: "maxcut-real",
      domain: "real",
      ndims: n,
      n,
      edges: graph.edges,
      edgeWeights: graph.edgeWeights,
      toMax: true,
      optimizationType: "max",
      theoreticalOptimum: null,
      minValue: 0,
      maxValue: 1,
      limits: { min: 0, max: 1 },
      objectiveFunction: (point: number[]) =>
        evalMaxCut(point.map((v) => (v >= 0.5 ? 1 : 0)), graph.edges, graph.edgeWeights),
      preprocessFunction: (point: number[]) => point,
      repairFunction: (point: number[]) => point,
    };
  },
};
export default maxCutRealPlugin;
