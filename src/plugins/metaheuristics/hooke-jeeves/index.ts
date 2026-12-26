import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";

export interface HookeJeevesOptions extends CanonicalOptions {
  stepSize?: number;
  minStep?: number;
  shrink?: number;
}

export class HookeJeevesSearch extends CanonicalMetaheuristic<HookeJeevesOptions> {
  private _stepSize: number = 0.1;
  private _minStep: number = 1e-6;
  private _shrink: number = 0.5;
  private _deltas: number[] = [];

  protected setup(opts: HookeJeevesOptions): void {
    if ((this._population ?? 0) < 1) {
      throw new Error(`hooke-jeeves requires population >= 1 (got ${this._population})`);
    }
    this._stepSize = Number(opts.stepSize ?? 0.1);
    this._minStep = Number(opts.minStep ?? 1e-6);
    this._shrink = Number(opts.shrink ?? 0.5);
  }

  initializePopulation(populationSize: number): void {
    super.initializePopulation(populationSize);
    const d0 = Math.max(1e-9, this._stepSize * this._width);
    this._deltas = new Array(populationSize).fill(d0);
  }

  protected iterate(): void {
    const N = this._group.length;
    const n = this._ndims;
    const d0 = Math.max(1e-9, this._stepSize * this._width);
    const minD = Math.max(1e-12, this._minStep * this._width);

    for (let i = 0; i < N; i++) {
      if (this.budgetExhausted()) break;
      const base = [...this._group[i].point];
      const baseFit = this._group[i].fitness;
      const delta = this._deltas[i];

      // Exploratory moves along each coordinate
      const curr = [...base];
      let currFit = baseFit;
      for (let j = 0; j < n; j++) {
        if (this.budgetExhausted()) break;
        const orig = curr[j];
        const plus = Math.min(this._max, orig + delta);
        if (plus !== orig) {
          curr[j] = plus;
          const fPlus = this.evaluate(curr);
          if (this.isBetter(fPlus, currFit)) {
            currFit = fPlus;
            continue;
          }
        }
        if (this.budgetExhausted()) {
          curr[j] = orig;
          break;
        }
        const minus = Math.max(this._min, orig - delta);
        if (minus !== orig) {
          curr[j] = minus;
          const fMinus = this.evaluate(curr);
          if (this.isBetter(fMinus, currFit)) {
            currFit = fMinus;
            continue;
          }
        }
        curr[j] = orig;
      }

      if (this.isBetter(currFit, baseFit)) {
        // Pattern move
        let bestPt = curr;
        let bestFit = currFit;
        if (!this.budgetExhausted()) {
          const pat = new Array<number>(n);
          for (let j = 0; j < n; j++) {
            pat[j] = Math.max(this._min, Math.min(this._max, curr[j] + (curr[j] - base[j])));
          }
          const patFit = this.evaluate(pat);
          if (this.isBetter(patFit, bestFit)) {
            bestPt = pat;
            bestFit = patFit;
          }
        }
        this._group[i] = new SolutionBasic(bestPt, bestFit);
        this.updateBest(bestPt, bestFit);
      } else {
        this._deltas[i] *= this._shrink;
        if (this._deltas[i] < minD && !this.budgetExhausted()) {
          this._deltas[i] = d0;
          const restart = this.randomPoint();
          const fit = this.evaluate(restart);
          this._group[i] = new SolutionBasic(restart, fit);
          this.updateBest(restart, fit);
        }
      }
    }
  }
}

const hookeJeevesPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new HookeJeevesSearch(problem);
    return {
      run: (params = {}) => instance.run(params as HookeJeevesOptions),
      runYielded: (params = {}) => instance.runYielded(params as HookeJeevesOptions),
    };
  },
};

export default hookeJeevesPlugin;
