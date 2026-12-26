import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic, SolutionParticle } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";

export interface QPSOOptions extends CanonicalOptions {
  betaStart?: number;
  betaEnd?: number;
}

export class QuantumPSO extends CanonicalMetaheuristic<QPSOOptions> {
  private _particles: SolutionParticle[] = [];
  private _betaStart: number = 1.0;
  private _betaEnd: number = 0.5;

  protected setup(opts: QPSOOptions): void {
    if ((this._population ?? 0) < 2) {
      throw new Error(`qpso requires population >= 2 (got ${this._population})`);
    }
    this._betaStart = Number(opts.betaStart ?? 1.0);
    this._betaEnd = Number(opts.betaEnd ?? 0.5);
  }

  initializePopulation(populationSize: number): void {
    this._particles = [];
    this._group = [];
    for (let i = 0; i < populationSize; i++) {
      const pt = this.randomPoint();
      const fit = this.evaluate(pt);
      const p = new SolutionParticle(i, pt, fit, new Array(this._ndims).fill(0));
      this._particles.push(p);
      this._group.push(p);
    }
    const best = this.findBestSolution(this._particles);
    this._best = new SolutionBasic([...best.point], best.fitness);
  }

  protected iterate(t: number): void {
    const N = this._particles.length;
    const n = this._ndims;
    const T = Math.max(1, this._iterations!);
    const beta = this._betaStart + ((t - 1) / T) * (this._betaEnd - this._betaStart);
    const gBest = [...this._best!.point];

    const mBest = new Array<number>(n).fill(0);
    for (const p of this._particles) {
      for (let j = 0; j < n; j++) mBest[j] += p.bestPoint[j];
    }
    for (let j = 0; j < n; j++) mBest[j] /= N;

    for (const p of this._particles) {
      if (this.budgetExhausted()) break;
      const next = new Array<number>(n);
      for (let j = 0; j < n; j++) {
        const phi = this._rng.next();
        const attractor = phi * p.bestPoint[j] + (1 - phi) * gBest[j];
        const u = Math.max(1e-12, this._rng.next());
        const sign = this._rng.next() < 0.5 ? 1 : -1;
        next[j] = attractor + sign * beta * Math.abs(mBest[j] - p.point[j]) * Math.log(1 / u);
      }
      const clamped = clampPoint(next, this._min, this._max);
      const fit = this.evaluate(clamped);
      p.moveTo(clamped, fit);
      if (this.isBetter(fit, p.bestFitness)) {
        p.setBestPoint(clamped, fit);
      }
    }
  }
}

const qpsoPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new QuantumPSO(problem);
    return {
      run: (params = {}) => instance.run(params as QPSOOptions),
      runYielded: (params = {}) => instance.runYielded(params as QPSOOptions),
    };
  },
};

export default qpsoPlugin;
