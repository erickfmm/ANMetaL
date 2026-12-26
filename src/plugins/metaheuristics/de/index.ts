import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { midpointRepair } from "../../../utils/bounds";

const VALID_STRATEGIES = new Set([
  "rand/1/bin",
  "best/1/bin",
  "current-to-best/1/bin",
  "rand/2/bin",
  "best/2/bin",
]);

export interface DEOptions extends CanonicalOptions {
  strategy?: string;
  F?: number;
  CR?: number;
  dither?: boolean;
}

export class DifferentialEvolution extends CanonicalMetaheuristic<DEOptions> {
  private _strategy: string = "rand/1/bin";
  private _F: number = 0.5;
  private _CR: number = 0.9;
  private _dither: boolean = false;

  protected setup(opts: DEOptions): void {
    this._strategy = String(opts.strategy ?? "rand/1/bin");
    if (!VALID_STRATEGIES.has(this._strategy)) {
      throw new Error(
        `Unknown DE strategy "${this._strategy}". Expected one of: ${Array.from(VALID_STRATEGIES).join(", ")}`
      );
    }
    const minPop = this._strategy === "rand/2/bin" || this._strategy === "best/2/bin" ? 6 : 4;
    if ((this._population ?? 0) < minPop) {
      throw new Error(
        `DE with strategy "${this._strategy}" requires population >= ${minPop} (got ${this._population})`
      );
    }
    this._F = Number(opts.F ?? 0.5);
    this._CR = Number(opts.CR ?? 0.9);
    this._dither = Boolean(opts.dither ?? false);
  }

  protected iterate(): void {
    const N = this._group.length;
    const n = this._ndims;
    const Fg = this._dither ? this._rng.nextFloat(0.5, 1.0) : this._F;
    const CR = this._CR;
    const bestPt = [...this._best!.point];

    for (let i = 0; i < N; i++) {
      if (this.budgetExhausted()) break;
      const xi = this._group[i].point;
      const v = new Array<number>(n);

      if (this._strategy === "rand/1/bin") {
        const [r1, r2, r3] = this._rng.pickDistinct(3, i, N);
        const x1 = this._group[r1].point;
        const x2 = this._group[r2].point;
        const x3 = this._group[r3].point;
        for (let j = 0; j < n; j++) v[j] = x1[j] + Fg * (x2[j] - x3[j]);
      } else if (this._strategy === "best/1/bin") {
        const [r1, r2] = this._rng.pickDistinct(2, i, N);
        const x1 = this._group[r1].point;
        const x2 = this._group[r2].point;
        for (let j = 0; j < n; j++) v[j] = bestPt[j] + Fg * (x1[j] - x2[j]);
      } else if (this._strategy === "current-to-best/1/bin") {
        const [r1, r2] = this._rng.pickDistinct(2, i, N);
        const x1 = this._group[r1].point;
        const x2 = this._group[r2].point;
        for (let j = 0; j < n; j++) {
          v[j] = xi[j] + Fg * (bestPt[j] - xi[j]) + Fg * (x1[j] - x2[j]);
        }
      } else if (this._strategy === "rand/2/bin") {
        const [r1, r2, r3, r4, r5] = this._rng.pickDistinct(5, i, N);
        const x1 = this._group[r1].point;
        const x2 = this._group[r2].point;
        const x3 = this._group[r3].point;
        const x4 = this._group[r4].point;
        const x5 = this._group[r5].point;
        for (let j = 0; j < n; j++) {
          v[j] = x1[j] + Fg * (x2[j] - x3[j]) + Fg * (x4[j] - x5[j]);
        }
      } else {
        const [r1, r2, r3, r4] = this._rng.pickDistinct(4, i, N);
        const x1 = this._group[r1].point;
        const x2 = this._group[r2].point;
        const x3 = this._group[r3].point;
        const x4 = this._group[r4].point;
        for (let j = 0; j < n; j++) {
          v[j] = bestPt[j] + Fg * (x1[j] - x2[j]) + Fg * (x3[j] - x4[j]);
        }
      }

      const repairedV = midpointRepair(v, xi, this._min, this._max);
      const jRand = this._rng.nextIntInclusive(0, n - 1);
      const u = new Array<number>(n);
      for (let j = 0; j < n; j++) {
        u[j] = j === jRand || this._rng.next() <= CR ? repairedV[j] : xi[j];
      }

      const fu = this.evaluate(u);
      const fi = this._group[i].fitness;
      if (this.isBetter(fu, fi) || (fu === fi && this._rng.next() < 0.5)) {
        this._group[i] = new SolutionBasic(u, fu);
      }
    }
  }
}

const dePlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new DifferentialEvolution(problem);
    return {
      run: (params = {}) => instance.run(params as DEOptions),
      runYielded: (params = {}) => instance.runYielded(params as DEOptions),
    };
  },
};

export default dePlugin;
