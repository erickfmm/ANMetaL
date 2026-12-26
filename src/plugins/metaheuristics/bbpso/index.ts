import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic, SolutionParticle } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";

export interface BBPSOOptions extends CanonicalOptions {
  jumpProbability?: number;
}

export class BareBonesPSO extends CanonicalMetaheuristic<BBPSOOptions> {
  private _particles: SolutionParticle[] = [];
  private _jumpProb: number = 0;

  protected setup(opts: BBPSOOptions): void {
    if ((this._population ?? 0) < 2) {
      throw new Error(`bbpso requires population >= 2 (got ${this._population})`);
    }
    this._jumpProb = Math.max(0, Math.min(1, Number(opts.jumpProbability ?? 0)));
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

  protected iterate(): void {
    const n = this._ndims;
    const gBest = [...this._best!.point];

    for (const p of this._particles) {
      if (this.budgetExhausted()) break;
      const next = new Array<number>(n);
      for (let j = 0; j < n; j++) {
        if (this._jumpProb > 0 && this._rng.next() < this._jumpProb) {
          next[j] = this._rng.nextFloat(this._min, this._max);
        } else {
          const mu = 0.5 * (p.bestPoint[j] + gBest[j]);
          const sigma = Math.abs(p.bestPoint[j] - gBest[j]);
          next[j] = sigma > 0 ? this._rng.normal(mu, sigma) : mu;
        }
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

const bbpsoPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new BareBonesPSO(problem);
    return {
      run: (params = {}) => instance.run(params as BBPSOOptions),
      runYielded: (params = {}) => instance.runYielded(params as BBPSOOptions),
    };
  },
};

export default bbpsoPlugin;
