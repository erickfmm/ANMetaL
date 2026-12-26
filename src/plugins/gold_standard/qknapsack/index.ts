import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { SeededRandom } from "../../../utils/random";

const qKnapsackPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const n = Math.max(4, Math.floor(Number(params.n ?? 20)));
    const capacity = Math.max(1, Number(params.capacity ?? 50));
    const seed = Number(params.seed ?? 0);
    const rng = new SeededRandom(seed);
    const itemWeights = Array.from({ length: n }, () => rng.nextIntInclusive(1, 15));
    const profits: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
    for (let i = 0; i < n; i++) {
      profits[i][i] = rng.nextIntInclusive(1, 20);
      for (let j = i + 1; j < n; j++) {
        const p = rng.next() < 0.4 ? rng.nextIntInclusive(1, 15) : 0;
        profits[i][j] = p;
        profits[j][i] = p;
      }
    }

    const isValid = (point: any[]): boolean => {
      let w = 0;
      for (let i = 0; i < n; i++) if (point[i] === "is") w += itemWeights[i];
      return w <= capacity;
    };

    const repair = (point: any[]): string[] => {
      const out = point.map((v) => (v === "is" ? "is" : "not"));
      let w = 0;
      for (let i = 0; i < n; i++) if (out[i] === "is") w += itemWeights[i];
      for (let i = 0; i < n && w > capacity; i++) {
        if (out[i] === "is") {
          out[i] = "not";
          w -= itemWeights[i];
        }
      }
      return out;
    };

    const categorics = Array.from({ length: n }, () => ["is", "not"]);
    return {
      id: "qknapsack",
      domain: "categorical",
      representation: "binary",
      ndims: n,
      n,
      capacity,
      itemWeights,
      profits,
      toMax: true,
      optimizationType: "max",
      theoreticalOptimum: null,
      categorics,
      isValid,
      objectiveFunction: (point: any[]) => {
        if (!isValid(point)) return false;
        let total = 0;
        for (let i = 0; i < n; i++) {
          if (point[i] !== "is") continue;
          total += profits[i][i];
          for (let j = i + 1; j < n; j++) {
            if (point[j] === "is") total += profits[i][j];
          }
        }
        return total;
      },
      preprocessFunction: (point: any[]) => point,
      repairFunction: repair,
    };
  },
};
export default qKnapsackPlugin;
