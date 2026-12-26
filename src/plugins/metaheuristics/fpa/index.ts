import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";
import { levyFlightArray } from "../../../utils/levy";

export interface FPAOptions extends CanonicalOptions {
  switchProbability?: number;
  levyScale?: number;
  levyBeta?: number;
}

export class FlowerPollinationAlgorithm extends CanonicalMetaheuristic<FPAOptions> {
  private _switchProb: number = 0.8;
  private _levyScale: number = 0.1;
  private _levyBeta: number = 1.5;

  protected setup(opts: FPAOptions): void {
    if ((this._population ?? 0) < 2) {
      throw new Error(`fpa requires population >= 2 (got ${this._population})`);
    }
    this._switchProb = Number(opts.switchProbability ?? 0.8);
    this._levyScale = Number(opts.levyScale ?? 0.1);
    this._levyBeta = Number(opts.levyBeta ?? 1.5);
  }

  protected iterate(): void {
    const N = this._group.length;
    const n = this._ndims;
    const gBest = [...this._best!.point];
    const snapshot = this._group.map((s) => [...s.point]);

    for (let i = 0; i < N; i++) {
      if (this.budgetExhausted()) break;
      const xi = snapshot[i];
      const cand = new Array<number>(n);

      if (this._rng.next() < this._switchProb) {
        const levy = levyFlightArray(this._rng, n, this._levyBeta, this._levyScale);
        for (let j = 0; j < n; j++) {
          cand[j] = xi[j] + levy[j] * (gBest[j] - xi[j]);
        }
      } else {
        const [r1, r2] = N >= 3 ? this._rng.pickDistinct(2, i, N) : [0, N - 1];
        const eps = this._rng.next();
        for (let j = 0; j < n; j++) {
          cand[j] = xi[j] + eps * (snapshot[r1][j] - snapshot[r2][j]);
        }
      }

      const clamped = clampPoint(cand, this._min, this._max);
      const fit = this.evaluate(clamped);
      if (this.isBetter(fit, this._group[i].fitness)) {
        this._group[i] = new SolutionBasic(clamped, fit);
      }
    }
  }
}

const fpaPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new FlowerPollinationAlgorithm(problem);
    return {
      run: (params = {}) => instance.run(params as FPAOptions),
      runYielded: (params = {}) => instance.runYielded(params as FPAOptions),
    };
  },
};

export default fpaPlugin;
