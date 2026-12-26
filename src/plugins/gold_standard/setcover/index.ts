import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { SeededRandom } from "../../../utils/random";

const setCoverPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const n = Math.max(4, Math.floor(Number(params.n ?? 30)));
    const universe = Math.max(4, Math.floor(Number(params.universe ?? 20)));
    const seed = Number(params.seed ?? 0);
    const rng = new SeededRandom(seed);

    const sets: number[][] = Array.from({ length: n }, () => []);
    const costs: number[] = Array.from({ length: n }, () => rng.nextIntInclusive(1, 20));
    const coveredBy: number[][] = Array.from({ length: universe }, () => []);

    for (let s = 0; s < n; s++) {
      for (let e = 0; e < universe; e++) {
        if (rng.next() < 0.25) {
          sets[s].push(e);
          coveredBy[e].push(s);
        }
      }
    }
    // Guarantee every element belongs to at least one set
    for (let e = 0; e < universe; e++) {
      if (coveredBy[e].length === 0) {
        const s = rng.nextInt(0, n);
        sets[s].push(e);
        coveredBy[e].push(s);
      }
    }

    const isValid = (point: any[]): boolean => {
      const cov = new Uint8Array(universe);
      for (let s = 0; s < n; s++) {
        if (String(point[s]) === "1") {
          for (const e of sets[s]) cov[e] = 1;
        }
      }
      for (let e = 0; e < universe; e++) if (!cov[e]) return false;
      return true;
    };

    const repair = (point: any[]): string[] => {
      const out = point.map((v) => (String(v) === "1" ? "1" : "0"));
      const cov = new Uint8Array(universe);
      for (let s = 0; s < n; s++) {
        if (out[s] === "1") for (const e of sets[s]) cov[e] = 1;
      }
      for (let e = 0; e < universe; e++) {
        if (cov[e]) continue;
        // Pick cheapest set covering e
        let bestS = coveredBy[e][0];
        for (const s of coveredBy[e]) {
          if (costs[s] < costs[bestS]) bestS = s;
        }
        out[bestS] = "1";
        for (const el of sets[bestS]) cov[el] = 1;
      }
      return out;
    };

    const categorics = Array.from({ length: n }, () => ["0", "1"]);
    return {
      id: "setcover",
      domain: "categorical",
      representation: "binary",
      ndims: n,
      n,
      universe,
      sets,
      costs,
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: null,
      categorics,
      isValid,
      objectiveFunction: (point: any[]) => {
        if (!isValid(point)) return false;
        let total = 0;
        for (let s = 0; s < n; s++) if (String(point[s]) === "1") total += costs[s];
        return total;
      },
      preprocessFunction: (point: any[]) => point,
      repairFunction: repair,
    };
  },
};
export default setCoverPlugin;
