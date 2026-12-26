import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";

export interface GSAOptions extends CanonicalOptions {
  g0?: number;
  alpha?: number;
  kbestFinal?: number;
}

export class GravitationalSearchAlgorithm extends CanonicalMetaheuristic<GSAOptions> {
  private _g0: number = 100;
  private _alpha: number = 20;
  private _kbestFinal: number = 2;
  private _velocities: number[][] = [];

  protected setup(opts: GSAOptions): void {
    if ((this._population ?? 0) < 2) {
      throw new Error(`gsa requires population >= 2 (got ${this._population})`);
    }
    this._g0 = Number(opts.g0 ?? 100);
    this._alpha = Number(opts.alpha ?? 20);
    this._kbestFinal = Math.max(1, Math.min(this._population!, Math.floor(Number(opts.kbestFinal ?? 2))));
  }

  initializePopulation(populationSize: number): void {
    super.initializePopulation(populationSize);
    this._velocities = Array.from({ length: populationSize }, () =>
      new Array<number>(this._ndims).fill(0)
    );
  }

  protected iterate(t: number): void {
    const N = this._group.length;
    const n = this._ndims;
    const T = Math.max(1, this._iterations!);

    const order = Array.from({ length: N }, (_, i) => i).sort((a, b) =>
      this._toMax
        ? this._group[b].fitness - this._group[a].fitness
        : this._group[a].fitness - this._group[b].fitness
    );
    const bestFit = this._group[order[0]].fitness;
    const worstFit = this._group[order[N - 1]].fitness;
    const denom = bestFit - worstFit;

    const masses = new Array<number>(N);
    let sumMass = 0;
    for (let i = 0; i < N; i++) {
      const m = Math.abs(denom) > 1e-15 ? (this._group[i].fitness - worstFit) / denom : 1;
      masses[i] = Math.max(0, m);
      sumMass += masses[i];
    }
    for (let i = 0; i < N; i++) {
      masses[i] = sumMass > 0 ? masses[i] / sumMass : 1 / N;
    }

    const G = this._g0 * Math.exp((-this._alpha * t) / T);
    const kCount = Math.max(
      this._kbestFinal,
      Math.round(N - ((N - this._kbestFinal) * (t - 1)) / T)
    );
    const kBest = order.slice(0, kCount);
    const snapshot = this._group.map((s) => [...s.point]);
    const eps = 1e-12;

    for (let i = 0; i < N; i++) {
      if (this.budgetExhausted()) break;
      const xi = snapshot[i];
      const accel = new Array<number>(n).fill(0);

      for (const j of kBest) {
        if (j === i) continue;
        const xj = snapshot[j];
        let distSq = 0;
        for (let d = 0; d < n; d++) {
          const diff = xj[d] - xi[d];
          distSq += diff * diff;
        }
        const factor = (G * masses[j]) / (Math.sqrt(distSq) + eps);
        for (let d = 0; d < n; d++) {
          accel[d] += this._rng.next() * factor * (xj[d] - xi[d]);
        }
      }

      const next = new Array<number>(n);
      for (let d = 0; d < n; d++) {
        this._velocities[i][d] = this._rng.next() * this._velocities[i][d] + accel[d];
        next[d] = xi[d] + this._velocities[i][d];
      }
      const clamped = clampPoint(next, this._min, this._max);
      const fit = this.evaluate(clamped);
      this._group[i] = new SolutionBasic(clamped, fit);
    }
  }
}

const gsaPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new GravitationalSearchAlgorithm(problem);
    return {
      run: (params = {}) => instance.run(params as GSAOptions),
      runYielded: (params = {}) => instance.runYielded(params as GSAOptions),
    };
  },
};

export default gsaPlugin;
