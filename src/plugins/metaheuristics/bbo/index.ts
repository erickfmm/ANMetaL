import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";

export interface BBOOptions extends CanonicalOptions {
  pModify?: number;
  iMax?: number;
  eMax?: number;
  pMutate?: number;
  eliteCount?: number;
}

export class BiogeographyBasedOptimization extends CanonicalMetaheuristic<BBOOptions> {
  private _pModify: number = 1;
  private _iMax: number = 1;
  private _eMax: number = 1;
  private _pMutate: number = 0.005;
  private _eliteCount: number = 2;

  protected setup(opts: BBOOptions): void {
    const pop = this._population ?? 30;
    if (pop < 2) {
      throw new Error(`bbo requires population >= 2 (got ${pop})`);
    }
    this._pModify = Number(opts.pModify ?? 1);
    this._iMax = Number(opts.iMax ?? 1);
    this._eMax = Number(opts.eMax ?? 1);
    this._pMutate = Number(opts.pMutate ?? 0.005);
    this._eliteCount = Math.max(0, Math.min(pop - 1, Math.floor(Number(opts.eliteCount ?? 2))));
  }

  protected iterate(): void {
    const N = this._group.length;
    const n = this._ndims;

    // Sort from best (index 0) to worst (index N - 1)
    const sorted = [...this._group].sort((a, b) =>
      this._toMax ? b.fitness - a.fitness : a.fitness - b.fitness
    );

    const mu = new Array<number>(N);
    const lambda = new Array<number>(N);
    let sumMu = 0;
    for (let i = 0; i < N; i++) {
      // Rank k: best has k = N, worst has k = 1
      const k = N - i;
      mu[i] = (this._eMax * k) / (N + 1);
      lambda[i] = this._iMax * (1 - k / (N + 1));
      sumMu += mu[i];
    }

    const nextGroup: SolutionBasic[] = [];
    for (let i = 0; i < this._eliteCount; i++) {
      nextGroup.push(new SolutionBasic([...sorted[i].point], sorted[i].fitness));
    }

    for (let i = this._eliteCount; i < N; i++) {
      if (this.budgetExhausted()) {
        nextGroup.push(new SolutionBasic([...sorted[i].point], sorted[i].fitness));
        continue;
      }
      const cand = [...sorted[i].point];
      let modified = false;
      for (let j = 0; j < n; j++) {
        if (this._rng.next() < this._pModify * lambda[i]) {
          let r = this._rng.next() * sumMu;
          let emigrant = 0;
          for (let e = 0; e < N; e++) {
            r -= mu[e];
            if (r <= 0) {
              emigrant = e;
              break;
            }
          }
          if (emigrant !== i) {
            cand[j] = sorted[emigrant].point[j];
            modified = true;
          }
        }
        if (this._rng.next() < this._pMutate) {
          cand[j] = this._rng.nextFloat(this._min, this._max);
          modified = true;
        }
      }
      if (modified) {
        const clamped = clampPoint(cand, this._min, this._max);
        const fit = this.evaluate(clamped);
        nextGroup.push(new SolutionBasic(clamped, fit));
      } else {
        nextGroup.push(new SolutionBasic(cand, sorted[i].fitness));
      }
    }

    this._group = nextGroup;
  }
}

const bboPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new BiogeographyBasedOptimization(problem);
    return {
      run: (params = {}) => instance.run(params as BBOOptions),
      runYielded: (params = {}) => instance.runYielded(params as BBOOptions),
    };
  },
};

export default bboPlugin;
