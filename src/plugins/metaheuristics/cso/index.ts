import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";

export interface CSOOptions extends CanonicalOptions {
  phi?: number;
}

export class CompetitiveSwarmOptimizer extends CanonicalMetaheuristic<CSOOptions> {
  private _phi: number = 0.1;
  private _velocities: number[][] = [];

  protected setup(opts: CSOOptions): void {
    if ((this._population ?? 0) < 4) {
      throw new Error(`cso requires population >= 4 (got ${this._population})`);
    }
    this._phi = Math.max(0, Number(opts.phi ?? 0.1));
  }

  initializePopulation(populationSize: number): void {
    super.initializePopulation(populationSize);
    this._velocities = Array.from({ length: populationSize }, () =>
      new Array<number>(this._ndims).fill(0)
    );
  }

  protected iterate(): void {
    const N = this._group.length;
    const n = this._ndims;

    const mean = new Array<number>(n).fill(0);
    for (const s of this._group) {
      for (let j = 0; j < n; j++) mean[j] += s.point[j];
    }
    for (let j = 0; j < n; j++) mean[j] /= N;

    const indices = this._rng.shuffle(Array.from({ length: N }, (_, i) => i));
    const pairs = Math.floor(N / 2);

    for (let p = 0; p < pairs; p++) {
      if (this.budgetExhausted()) break;
      const a = indices[2 * p];
      const b = indices[2 * p + 1];
      const aWins = this.isBetterOrEqual(this._group[a].fitness, this._group[b].fitness);
      const winner = aWins ? a : b;
      const loser = aWins ? b : a;

      const xW = this._group[winner].point;
      const xL = this._group[loser].point;
      const vL = this._velocities[loser];
      const next = new Array<number>(n);

      for (let j = 0; j < n; j++) {
        const r1 = this._rng.next();
        const r2 = this._rng.next();
        const r3 = this._rng.next();
        vL[j] = r1 * vL[j] + r2 * (xW[j] - xL[j]) + this._phi * r3 * (mean[j] - xL[j]);
        next[j] = xL[j] + vL[j];
      }

      const clamped = clampPoint(next, this._min, this._max);
      const fit = this.evaluate(clamped);
      this._group[loser] = new SolutionBasic(clamped, fit);
    }
  }
}

const csoPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new CompetitiveSwarmOptimizer(problem);
    return {
      run: (params = {}) => instance.run(params as CSOOptions),
      runYielded: (params = {}) => instance.runYielded(params as CSOOptions),
    };
  },
};

export default csoPlugin;
