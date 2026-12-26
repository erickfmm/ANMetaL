import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { evalMaxCut, generateRandomGraph } from "../../../core/nphardGenerators";

const maxCutPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const n = Math.max(4, Math.floor(Number(params.n ?? 30)));
    const p = Number(params.p ?? 0.2);
    const seed = Number(params.seed ?? 0);
    const graph = generateRandomGraph(
      n,
      p,
      seed,
      params.edges as [number, number][] | undefined,
      params.weights as number[] | undefined
    );
    const categorics = Array.from({ length: n }, () => ["0", "1"]);
    return {
      id: "maxcut",
      domain: "categorical",
      representation: "binary",
      ndims: n,
      n,
      edges: graph.edges,
      edgeWeights: graph.edgeWeights,
      toMax: true,
      optimizationType: "max",
      theoreticalOptimum: null,
      categorics,
      objectiveFunction: (point: (number | string)[]) => {
        const bits = point.map((v) => (String(v) === "1" ? 1 : 0));
        return evalMaxCut(bits, graph.edges, graph.edgeWeights);
      },
      preprocessFunction: (point: any[]) => point,
      repairFunction: (point: any[]) => point,
    };
  },
};
export default maxCutPlugin;
