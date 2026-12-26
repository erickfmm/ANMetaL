import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";
import { truncate } from "../../../utils/selection";

export interface CEMOptions extends CanonicalOptions {
  eliteRatio?: number;
  smoothing?: number;
  varianceFloor?: number;
}

export class CrossEntropyMethod extends CanonicalMetaheuristic<CEMOptions> {
  private _eliteRatio: number = 0.1;
  private _smoothing: number = 0.7;
  private _varianceFloor: number = 1e-4;
  private _mu: number[] = [];
  private _sigma: number[] = [];

  protected setup(opts: CEMOptions): void {
    if ((this._population ?? 0) < 4) {
      throw new Error(`cem requires population >= 4 (got ${this._population})`);
    }
    this._eliteRatio = Number(opts.eliteRatio ?? 0.1);
    this._smoothing = Math.max(0, Math.min(1, Number(opts.smoothing ?? 0.7)));
    this._varianceFloor = Math.max(0, Number(opts.varianceFloor ?? 1e-4));
  }

  initializePopulation(populationSize: number): void {
    super.initializePopulation(populationSize);
    const mid = 0.5 * (this._min + this._max);
    this._mu = new Array(this._ndims).fill(mid);
    this._sigma = new Array(this._ndims).fill(this._width * 0.5);
  }

  protected iterate(): void {
    const N = this._group.length;
    const n = this._ndims;
    const K = Math.max(2, Math.min(N, Math.ceil(this._eliteRatio * N)));
    const elites = truncate(this._group, K, this._toMax);

    const muE = new Array<number>(n).fill(0);
    for (const s of elites) {
      for (let j = 0; j < n; j++) muE[j] += s.point[j];
    }
    for (let j = 0; j < n; j++) muE[j] /= K;

    const sigE = new Array<number>(n).fill(0);
    for (const s of elites) {
      for (let j = 0; j < n; j++) {
        const d = s.point[j] - muE[j];
        sigE[j] += d * d;
      }
    }
    const minStd = this._varianceFloor * this._width;
    for (let j = 0; j < n; j++) {
      const sVal = Math.sqrt(sigE[j] / K);
      this._mu[j] = this._smoothing * this._mu[j] + (1 - this._smoothing) * muE[j];
      this._sigma[j] = Math.max(
        minStd,
        this._smoothing * this._sigma[j] + (1 - this._smoothing) * sVal
      );
    }

    const next: SolutionBasic[] = [];
    for (let i = 0; i < N; i++) {
      if (this.budgetExhausted()) break;
      const pt = new Array<number>(n);
      for (let j = 0; j < n; j++) {
        pt[j] = this._mu[j] + this._sigma[j] * this._rng.normal(0, 1);
      }
      const clamped = clampPoint(pt, this._min, this._max);
      next.push(new SolutionBasic(clamped, this.evaluate(clamped)));
    }
    if (next.length > 0) {
      this._group = next;
    }
  }
}

const cemPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new CrossEntropyMethod(problem);
    return {
      run: (params = {}) => instance.run(params as CEMOptions),
      runYielded: (params = {}) => instance.runYielded(params as CEMOptions),
    };
  },
};

export default cemPlugin;
