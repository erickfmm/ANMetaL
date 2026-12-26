import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";
import { cholesky, sampleMultivariateNormal } from "../../../utils/linalg";
import { truncate } from "../../../utils/selection";

export interface EMNAOptions extends CanonicalOptions {
  selectionRatio?: number;
  eliteCount?: number;
  regularization?: number;
}

export class EMNAGlobal extends CanonicalMetaheuristic<EMNAOptions> {
  private _selectionRatio: number = 0.5;
  private _eliteCount: number = 1;
  private _regularization: number = 1e-6;

  protected setup(opts: EMNAOptions): void {
    const pop = this._population ?? 30;
    if (pop < 4) {
      throw new Error(`emna requires population >= 4 (got ${pop})`);
    }
    this._selectionRatio = Number(opts.selectionRatio ?? 0.5);
    this._eliteCount = Math.max(0, Math.min(pop - 1, Math.floor(Number(opts.eliteCount ?? 1))));
    this._regularization = Math.max(0, Number(opts.regularization ?? 1e-6));
  }

  protected iterate(t: number, opts: EMNAOptions): void {
    const N = this._group.length;
    const n = this._ndims;
    const K = Math.max(2, Math.min(N, Math.ceil(this._selectionRatio * N)));
    const selected = truncate(this._group, K, this._toMax);

    const mean = new Array<number>(n).fill(0);
    for (const s of selected) {
      for (let j = 0; j < n; j++) mean[j] += s.point[j];
    }
    for (let j = 0; j < n; j++) mean[j] /= K;

    const elites = selected
      .slice(0, this._eliteCount)
      .map((s) => new SolutionBasic([...s.point], s.fitness));
    const next: SolutionBasic[] = [...elites];

    // Fall back to diagonal when K <= n (singular covariance) or n > 80
    const useDiagonal = K <= n || n > 80;
    if (useDiagonal) {
      if (opts.verbose && t === 1) {
        console.warn(`EMNA: falling back to diagonal covariance (K=${K}, n=${n})`);
      }
      const std = new Array<number>(n).fill(0);
      for (const s of selected) {
        for (let j = 0; j < n; j++) {
          const d = s.point[j] - mean[j];
          std[j] += d * d;
        }
      }
      for (let j = 0; j < n; j++) {
        std[j] = Math.sqrt(std[j] / K + this._regularization);
      }
      while (next.length < N && !this.budgetExhausted()) {
        const pt = mean.map((m, j) => m + std[j] * this._rng.normal(0, 1));
        const clamped = clampPoint(pt, this._min, this._max);
        next.push(new SolutionBasic(clamped, this.evaluate(clamped)));
      }
    } else {
      const cov: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
      for (const s of selected) {
        for (let r = 0; r < n; r++) {
          const dr = s.point[r] - mean[r];
          for (let c = r; c < n; c++) {
            cov[r][c] += dr * (s.point[c] - mean[c]);
          }
        }
      }
      for (let r = 0; r < n; r++) {
        for (let c = r; c < n; c++) {
          const val = cov[r][c] / K + (r === c ? this._regularization : 0);
          cov[r][c] = val;
          cov[c][r] = val;
        }
      }
      const L = cholesky(cov, Math.max(1e-12, this._regularization));
      while (next.length < N && !this.budgetExhausted()) {
        const pt = sampleMultivariateNormal(this._rng, mean, L);
        const clamped = clampPoint(pt, this._min, this._max);
        next.push(new SolutionBasic(clamped, this.evaluate(clamped)));
      }
    }

    while (next.length < N) {
      next.push(new SolutionBasic([...this._group[next.length].point], this._group[next.length].fitness));
    }
    this._group = next;
  }
}

const emnaPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new EMNAGlobal(problem);
    return {
      run: (params = {}) => instance.run(params as EMNAOptions),
      runYielded: (params = {}) => instance.runYielded(params as EMNAOptions),
    };
  },
};

export default emnaPlugin;
