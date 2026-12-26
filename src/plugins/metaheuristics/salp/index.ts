import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";

export class SalpSwarmAlgorithm extends CanonicalMetaheuristic<CanonicalOptions> {
  protected setup(): void {
    if ((this._population ?? 0) < 2) {
      throw new Error(`salp requires population >= 2 (got ${this._population})`);
    }
  }

  protected iterate(t: number): void {
    const N = this._group.length;
    const n = this._ndims;
    const T = Math.max(1, this._iterations!);
    const c1 = 2 * Math.exp(-Math.pow((4 * t) / T, 2));
    const food = [...this._best!.point];
    const half = Math.max(1, Math.floor(N / 2));

    for (let i = 0; i < N; i++) {
      if (this.budgetExhausted()) break;
      const next = new Array<number>(n);
      if (i < half) {
        for (let j = 0; j < n; j++) {
          const c2 = this._rng.next();
          const c3 = this._rng.next();
          const step = c1 * ((this._max - this._min) * c2 + this._min);
          next[j] = c3 >= 0.5 ? food[j] + step : food[j] - step;
        }
      } else {
        const prev = this._group[i - 1].point;
        const curr = this._group[i].point;
        for (let j = 0; j < n; j++) {
          next[j] = 0.5 * (curr[j] + prev[j]);
        }
      }
      const clamped = clampPoint(next, this._min, this._max);
      const fit = this.evaluate(clamped);
      this._group[i] = new SolutionBasic(clamped, fit);
    }
  }
}

const salpPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new SalpSwarmAlgorithm(problem);
    return {
      run: (params = {}) => instance.run(params as CanonicalOptions),
      runYielded: (params = {}) => instance.runYielded(params as CanonicalOptions),
    };
  },
};

export default salpPlugin;
