import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";
import { hookeJeeves } from "../../../utils/localSearch";

export interface ILSOptions extends CanonicalOptions {
  perturbationScale?: number;
  localSteps?: number;
  acceptanceTemperature?: number;
}

export class IteratedLocalSearch extends CanonicalMetaheuristic<ILSOptions> {
  private _perturbScale: number = 0.1;
  private _localSteps: number = 20;
  private _acceptTemp: number = 0;

  protected setup(opts: ILSOptions): void {
    if ((this._population ?? 0) < 1) {
      throw new Error(`ils requires population >= 1 (got ${this._population})`);
    }
    this._perturbScale = Number(opts.perturbationScale ?? 0.1);
    this._localSteps = Math.max(1, Math.floor(Number(opts.localSteps ?? 20)));
    this._acceptTemp = Math.max(0, Number(opts.acceptanceTemperature ?? 0));
  }

  private _localSearch(pt: number[], fit?: number): SolutionBasic {
    const step0 = Math.max(1e-6, this._perturbScale * 0.5 * this._width);
    const minStep = 1e-7 * Math.max(1, this._width);
    const res = hookeJeeves(
      (x) => this.evaluate(x),
      pt,
      step0,
      minStep,
      this._min,
      this._max,
      this._localSteps,
      this._toMax,
      0.5,
      fit
    );
    return new SolutionBasic(res.point, res.fitness);
  }

  initializePopulation(populationSize: number): void {
    super.initializePopulation(populationSize);
    for (let i = 0; i < this._group.length; i++) {
      if (this.budgetExhausted()) break;
      const improved = this._localSearch(this._group[i].point, this._group[i].fitness);
      this._group[i] = improved;
      this.updateBest(improved.point, improved.fitness);
    }
  }

  protected iterate(): void {
    const N = this._group.length;
    const n = this._ndims;
    const kick = this._perturbScale * this._width;

    for (let i = 0; i < N; i++) {
      if (this.budgetExhausted()) break;
      const cur = this._group[i];
      const kicked = new Array<number>(n);
      for (let j = 0; j < n; j++) {
        kicked[j] = cur.point[j] + this._rng.normal(0, kick);
      }
      const clamped = clampPoint(kicked, this._min, this._max);
      const cand = this._localSearch(clamped);
      this.updateBest(cand.point, cand.fitness);

      const delta = this._toMax ? cur.fitness - cand.fitness : cand.fitness - cur.fitness;
      if (
        delta <= 0 ||
        (this._acceptTemp > 0 && this._rng.next() < Math.exp(-delta / this._acceptTemp))
      ) {
        this._group[i] = cand;
      }
    }
  }
}

const ilsPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new IteratedLocalSearch(problem);
    return {
      run: (params = {}) => instance.run(params as ILSOptions),
      runYielded: (params = {}) => instance.runYielded(params as ILSOptions),
    };
  },
};

export default ilsPlugin;
