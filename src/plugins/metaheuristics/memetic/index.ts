import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { hookeJeeves } from "../../../utils/localSearch";
import { RealCodedGA, RealCodedGAOptions } from "../ga-real/index";

export interface MemeticOptions extends RealCodedGAOptions {
  lsProbability?: number;
  lsMaxEvals?: number;
  lsStep?: number;
}

export class MemeticGA extends RealCodedGA<MemeticOptions> {
  private _lsProb: number = 0.2;
  private _lsMaxEvals: number = 50;
  private _lsStep: number = 0.05;
  private _currentScale: number = 1;

  protected setup(opts: MemeticOptions): void {
    super.setup(opts);
    this._lsProb = Math.max(0, Math.min(1, Number(opts.lsProbability ?? 0.2)));
    this._lsMaxEvals = Math.max(1, Math.floor(Number(opts.lsMaxEvals ?? 50)));
    this._lsStep = Number(opts.lsStep ?? 0.05);
  }

  protected iterate(): void {
    // Estimate current population spread so Hooke-Jeeves starts at the basin's scale
    const N = this._group.length;
    if (N > 1) {
      let sumStd = 0;
      for (let j = 0; j < this._ndims; j++) {
        let mean = 0;
        for (let i = 0; i < N; i++) mean += this._group[i].point[j];
        mean /= N;
        let v = 0;
        for (let i = 0; i < N; i++) {
          const d = this._group[i].point[j] - mean;
          v += d * d;
        }
        sumStd += Math.sqrt(v / N);
      }
      const avgStd = sumStd / this._ndims;
      const maxStep = Math.max(1e-7, this._lsStep * this._width);
      this._currentScale = Math.max(1e-7 * Math.max(1, this._width), Math.min(maxStep, 0.5 * avgStd));
    } else {
      this._currentScale = Math.max(1e-7, this._lsStep * this._width);
    }
    super.iterate();
  }

  protected postProcessChild(child: SolutionBasic): SolutionBasic {
    if (this._lsProb <= 0 || this.budgetExhausted() || this._rng.next() >= this._lsProb) {
      return child;
    }
    const remaining =
      this._maxEvaluations > 0
        ? Math.max(0, this._maxEvaluations - this.evals)
        : this._lsMaxEvals;
    const budget = Math.min(this._lsMaxEvals, remaining);
    if (budget <= 0) return child;

    const step0 = this._currentScale;
    const minStep = 1e-9 * Math.max(1, this._width);
    const res = hookeJeeves(
      (x) => this.evaluate(x),
      child.point,
      step0,
      minStep,
      this._min,
      this._max,
      budget,
      this._toMax,
      0.5,
      child.fitness
    );
    return new SolutionBasic(res.point, res.fitness);
  }
}

const memeticPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new MemeticGA(problem);
    return {
      run: (params = {}) => instance.run(params as MemeticOptions),
      runYielded: (params = {}) => instance.runYielded(params as MemeticOptions),
    };
  },
};

export default memeticPlugin;
