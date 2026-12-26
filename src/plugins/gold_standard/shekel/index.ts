import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";

const C = [0.1, 0.2, 0.2, 0.4, 0.4, 0.6, 0.3, 0.7, 0.5, 0.5];
const A = [
  [4, 4, 4, 4], [1, 1, 1, 1], [8, 8, 8, 8], [6, 6, 6, 6], [3, 7, 3, 7],
  [2, 9, 2, 9], [5, 5, 3, 3], [8, 1, 8, 1], [6, 2, 6, 2], [7, 3.6, 7, 3.6],
];
const OPT: Record<number, number> = { 5: -10.1532, 7: -10.4029, 10: -10.5364 };

function evalShekel(x: number[], m: number, shift: number): number {
  const s = shift * 10;
  let sum = 0;
  for (let i = 0; i < m; i++) {
    let denom = C[i];
    for (let j = 0; j < 4; j++) {
      const d = x[j] - s - A[i][j];
      denom += d * d;
    }
    sum -= 1 / denom;
  }
  return sum;
}

const shekelPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const mRaw = Number(params.m ?? 10);
    const m = mRaw === 5 || mRaw === 7 || mRaw === 10 ? mRaw : 10;
    const shift = Number(params.shift ?? 0);
    return {
      id: "shekel",
      domain: "real",
      ndims: 4,
      toMax: false,
      minValue: 0,
      maxValue: 10,
      limits: { min: [0, 0, 0, 0], max: [10, 10, 10, 10] },
      theoreticalOptimum: OPT[m],
      optimizationType: "min",
      objectiveFunction: (pt: number[]) => evalShekel(pt, m, shift),
      preprocessFunction: (pt: number[]) => pt,
      repairFunction: (pt: number[]) => pt,
    };
  },
  evaluate(point: number[], params = {}): number {
    const mRaw = Number(params.m ?? 10);
    const m = mRaw === 5 || mRaw === 7 || mRaw === 10 ? mRaw : 10;
    return evalShekel(point, m, Number(params.shift ?? 0));
  },
};

export default shekelPlugin;
