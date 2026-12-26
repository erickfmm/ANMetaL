import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { generateBinPackingSizes } from "../../../core/nphardGenerators";

const binPackingPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const nReq = Math.max(4, Math.floor(Number(params.n ?? 20)));
    const capacity = Math.max(2, Number(params.capacity ?? 20));
    const seed = Number(params.seed ?? 0);
    const sizes = generateBinPackingSizes(nReq, capacity, seed, params.sizes as number[] | undefined);
    const n = sizes.length;
    const bins = Math.max(Math.ceil(sizes.reduce((a, b) => a + b, 0) / capacity) + 2, Math.floor(Number(params.bins ?? 12)));
    const binLabels = Array.from({ length: bins }, (_, i) => i + 1);
    const categorics = Array.from({ length: n }, () => [...binLabels]);

    const repair = (point: any[]): number[] => {
      const out = point.map((v) => Math.max(1, Math.min(bins, Math.floor(Number(v)) || 1)));
      const loads = new Array<number>(bins).fill(0);
      for (let i = 0; i < n; i++) {
        const b = out[i] - 1;
        if (loads[b] + sizes[i] <= capacity + 1e-12) {
          loads[b] += sizes[i];
        } else {
          let placed = false;
          for (let alt = 0; alt < bins; alt++) {
            if (loads[alt] + sizes[i] <= capacity + 1e-12) {
              out[i] = alt + 1;
              loads[alt] += sizes[i];
              placed = true;
              break;
            }
          }
          if (!placed) loads[b] += sizes[i];
        }
      }
      return out;
    };

    const isValid = (point: any[]): boolean => {
      const loads = new Array<number>(bins).fill(0);
      for (let i = 0; i < n; i++) {
        const b = Number(point[i]) - 1;
        if (!Number.isInteger(b) || b < 0 || b >= bins) return false;
        loads[b] += sizes[i];
        if (loads[b] > capacity + 1e-12) return false;
      }
      return true;
    };

    return {
      id: "binpacking",
      domain: "categorical",
      representation: "categorical",
      ndims: n,
      n,
      bins,
      capacity,
      sizes,
      lowerBound: Math.ceil(sizes.reduce((a, b) => a + b, 0) / capacity),
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: null,
      categorics,
      isValid,
      objectiveFunction: (point: any[]) => {
        if (!isValid(point)) return false;
        const used = new Set<number>();
        for (let i = 0; i < n; i++) used.add(Number(point[i]));
        return used.size;
      },
      preprocessFunction: (point: any[]) => point,
      repairFunction: repair,
    };
  },
};
export default binPackingPlugin;
