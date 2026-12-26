import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { generateRandomGraph } from "../../../core/nphardGenerators";

const graphColoringPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const n = Math.max(4, Math.floor(Number(params.n ?? 30)));
    const k = Math.max(2, Math.floor(Number(params.k ?? 3)));
    const p = Number(params.p ?? 0.15);
    const seed = Number(params.seed ?? 0);
    const graph = generateRandomGraph(n, p, seed, params.edges as [number, number][] | undefined);
    const colors = Array.from({ length: k }, (_, i) => i + 1);
    const categorics = Array.from({ length: n }, () => [...colors]);
    return {
      id: "graphcoloring",
      domain: "categorical",
      representation: "categorical",
      ndims: n,
      n,
      k,
      edges: graph.edges,
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: 0,
      categorics,
      objectiveFunction: (point: (number | string)[]) => {
        let conflicts = 0;
        for (const [u, v] of graph.edges) {
          if (point[u] === point[v]) conflicts++;
        }
        return conflicts;
      },
      preprocessFunction: (point: any[]) => point,
      repairFunction: (point: any[]) => point,
    };
  },
};
export default graphColoringPlugin;
