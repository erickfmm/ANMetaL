import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { SeededRandom } from "../../../utils/random";

const mknapPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const n = Math.max(4, Math.floor(Number(params.n ?? 20)));
    const m = Math.max(1, Math.floor(Number(params.m ?? 3)));
    const seed = Number(params.seed ?? 0);
    const rng = new SeededRandom(seed);

    const values = Array.from({ length: n }, () => rng.nextIntInclusive(5, 30));
    const weights: number[][] = Array.from({ length: m }, () =>
      Array.from({ length: n }, () => rng.nextIntInclusive(1, 15))
    );
    const capacities: number[] =
      Array.isArray(params.capacities) && params.capacities.length === m
        ? (params.capacities as number[]).map(Number)
        : weights.map((row) => Math.floor(0.45 * row.reduce((a, b) => a + b, 0)));

    const isValid = (point: any[]): boolean => {
      for (let c = 0; c < m; c++) {
        let sum = 0;
        for (let i = 0; i < n; i++) if (point[i] === "is") sum += weights[c][i];
        if (sum > capacities[c]) return false;
      }
      return true;
    };

    const repair = (point: any[]): string[] => {
      const out = point.map((v) => (v === "is" ? "is" : "not"));
      for (let i = 0; i < n && !isValid(out); i++) {
        if (out[i] === "is") out[i] = "not";
      }
      return out;
    };

    const categorics = Array.from({ length: n }, () => ["is", "not"]);
    return {
      id: "mknap",
      domain: "categorical",
      representation: "binary",
      ndims: n,
      n,
      m,
      values,
      weights,
      capacities,
      toMax: true,
      optimizationType: "max",
      theoreticalOptimum: null,
      categorics,
      isValid,
      objectiveFunction: (point: any[]) => {
        if (!isValid(point)) return false;
        let total = 0;
        for (let i = 0; i < n; i++) if (point[i] === "is") total += values[i];
        return total;
      },
      preprocessFunction: (point: any[]) => point,
      repairFunction: repair,
    };
  },
};
export default mknapPlugin;
