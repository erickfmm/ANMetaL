import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { reflectPoint } from "../../../utils/bounds";

export interface HCOptions extends CanonicalOptions {
  stepSize?: number;
  patience?: number;
  stepsPerIteration?: number;
  adaptive?: boolean;
}

export class StochasticHillClimbing extends CanonicalMetaheuristic<HCOptions> {
  private _stepSize: number = 0.1;
  private _patience: number = 20;
  private _stepsPerIter: number = 10;
  private _adaptive: boolean = true;
  private _sigmas: number[] = [];
  private _failures: number[] = [];
  private _successes: number[] = [];
  private _trials: number[] = [];

  protected setup(opts: HCOptions): void {
    if ((this._population ?? 0) < 1) {
      throw new Error(`hc requires population >= 1 (got ${this._population})`);
    }
    this._stepSize = Number(opts.stepSize ?? 0.1);
    this._patience = Math.max(1, Math.floor(Number(opts.patience ?? 20)));
    this._stepsPerIter = Math.max(1, Math.floor(Number(opts.stepsPerIteration ?? 10)));
    this._adaptive = Boolean(opts.adaptive ?? true);
  }

  initializePopulation(populationSize: number): void {
    super.initializePopulation(populationSize);
    const s0 = Math.max(1e-8, this._stepSize * this._width);
    this._sigmas = new Array(populationSize).fill(s0);
    this._failures = new Array(populationSize).fill(0);
    this._successes = new Array(populationSize).fill(0);
    this._trials = new Array(populationSize).fill(0);
  }

  protected iterate(): void {
    const N = this._group.length;
    const n = this._ndims;
    const window = Math.max(5, n);
    const s0 = Math.max(1e-8, this._stepSize * this._width);
    const minSig = 1e-12 * Math.max(1, this._width);

    for (let i = 0; i < N; i++) {
      let curPt = this._group[i].point;
      let curFit = this._group[i].fitness;

      for (let k = 0; k < this._stepsPerIter; k++) {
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
          this._failures[i] = 0;
          this._successes[i]++;
          this.updateBest(curPt, curFit);
        } else {
          this._failures[i]++;
        }

        if (this._adaptive && this._trials[i] >= window) {
          const rate = this._successes[i] / this._trials[i];
          this._sigmas[i] =
            rate > 0.2
              ? Math.min(this._width, this._sigmas[i] * 1.5)
              : Math.max(minSig, this._sigmas[i] / 1.5);
          this._successes[i] = 0;
          this._trials[i] = 0;
        }

        if (this._failures[i] >= this._patience && !this.budgetExhausted()) {
          curPt = this.randomPoint();
          curFit = this.evaluate(curPt);
          this._sigmas[i] = s0;
          this._failures[i] = 0;
          this._successes[i] = 0;
          this._trials[i] = 0;
          this.updateBest(curPt, curFit);
        }
      }
      this._group[i] = new SolutionBasic(curPt, curFit);
    }
  }
}

const hcPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new StochasticHillClimbing(problem);
    return {
      run: (params = {}) => instance.run(params as HCOptions),
      runYielded: (params = {}) => instance.runYielded(params as HCOptions),
    };
  },
};

export default hcPlugin;
