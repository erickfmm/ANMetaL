import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { reflectPoint } from "../../../utils/bounds";

export interface OnePlusOneESOptions extends CanonicalOptions {
  sigma?: number;
  successTarget?: number;
  window?: number;
  factor?: number;
  stepsPerIteration?: number;
}

export class OnePlusOneES extends CanonicalMetaheuristic<OnePlusOneESOptions> {
  private _sigma0: number = 0.1;
  private _successTarget: number = 0.2;
  private _window: number = 5;
  private _factor: number = 1.5;
  private _stepsPerIter: number = 10;
  private _sigmas: number[] = [];
  private _successes: number[] = [];
  private _trials: number[] = [];

  protected setup(opts: OnePlusOneESOptions): void {
    if ((this._population ?? 0) < 1) {
      throw new Error(`one-plus-one-es requires population >= 1 (got ${this._population})`);
    }
    this._sigma0 = Number(opts.sigma ?? 0.1);
    this._successTarget = Number(opts.successTarget ?? 0.2);
    const w = Math.floor(Number(opts.window ?? 0));
    this._window = w > 0 ? w : Math.max(5, this._ndims);
    this._factor = Number(opts.factor ?? 1.5);
    this._stepsPerIter = Math.max(1, Math.floor(Number(opts.stepsPerIteration ?? 10)));
  }

  initializePopulation(populationSize: number): void {
    super.initializePopulation(populationSize);
    const s0 = Math.max(1e-8, this._sigma0 * this._width);
    this._sigmas = new Array(populationSize).fill(s0);
    this._successes = new Array(populationSize).fill(0);
    this._trials = new Array(populationSize).fill(0);
  }

  protected iterate(): void {
    const N = this._group.length;
    const n = this._ndims;
    const minSig = 1e-12 * Math.max(1, this._width);

    for (let i = 0; i < N; i++) {
      let curPt = this._group[i].point;
      let curFit = this._group[i].fitness;

      for (let step = 0; step < this._stepsPerIter; step++) {
        if (this.budgetExhausted()) break;
        const sig = this._sigmas[i];
        const cand = new Array<number>(n);
        for (let j = 0; j < n; j++) cand[j] = curPt[j] + sig * this._rng.normal(0, 1);
        const reflected = reflectPoint(cand, this._min, this._max);
        const fit = this.evaluate(reflected);
        this._trials[i]++;

        if (this.isBetter(fit, curFit)) {
          curPt = reflected;
          curFit = fit;
          this._successes[i]++;
        }

        if (this._trials[i] >= this._window) {
          const rate = this._successes[i] / this._trials[i];
          if (rate > this._successTarget) {
            this._sigmas[i] = Math.min(this._width, this._sigmas[i] * this._factor);
          } else if (rate < this._successTarget) {
            this._sigmas[i] = Math.max(minSig, this._sigmas[i] / this._factor);
          }
          this._successes[i] = 0;
          this._trials[i] = 0;
        }
      }
      this._group[i] = new SolutionBasic(curPt, curFit);
    }
  }
}

const onePlusOneEsPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new OnePlusOneES(problem);
    return {
      run: (params = {}) => instance.run(params as OnePlusOneESOptions),
      runYielded: (params = {}) => instance.runYielded(params as OnePlusOneESOptions),
    };
  },
};

export default onePlusOneEsPlugin;
