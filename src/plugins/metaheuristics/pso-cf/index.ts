import { CanonicalMetaheuristic, CanonicalOptions, IMetaheuristic } from "../../../core/IMetaheuristic";
import { SolutionBasic, SolutionParticle } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";

export interface PSOCFOptions extends CanonicalOptions {
  c1?: number;
  c2?: number;
  vMax?: number;
}

export class ConstrictionPSO extends CanonicalMetaheuristic<PSOCFOptions> {
  private _particles: SolutionParticle[] = [];
  private _c1: number = 2.05;
  private _c2: number = 2.05;
  private _chi: number = 0.72984;
  private _vMax: number = 0;

  protected setup(opts: PSOCFOptions): void {
    if ((this._population ?? 0) < 2) {
      throw new Error(`pso-cf requires population >= 2 (got ${this._population})`);
    }
    this._c1 = Number(opts.c1 ?? 2.05);
    this._c2 = Number(opts.c2 ?? 2.05);
    const phi = this._c1 + this._c2;
    this._chi = phi > 4 ? 2 / Math.abs(2 - phi - Math.sqrt(phi * phi - 4 * phi)) : 1;
    this._vMax = Math.max(0, Number(opts.vMax ?? 0));
  }

  initializePopulation(populationSize: number): void {
    this._particles = [];
    this._group = [];
    const range = this._width;
    for (let i = 0; i < populationSize; i++) {
      const pt = this.randomPoint();
      const fit = this.evaluate(pt);
      const vel = this._rng.randomArray(this._ndims, -range * 0.5, range * 0.5);
      const p = new SolutionParticle(i, pt, fit, vel);
      this._particles.push(p);
      this._group.push(p);
    }
    const best = this.findBestSolution(this._particles);
    this._best = new SolutionBasic([...best.point], best.fitness);
  }

  protected iterate(): void {
    const n = this._ndims;
    const minX = new Array(n).fill(this._min);
    const maxX = new Array(n).fill(this._max);
    const gBest = [...this._best!.point];
    const maxVel = this._vMax > 0 ? this._vMax * this._width : Infinity;

    for (const p of this._particles) {
      if (this.budgetExhausted()) break;
      const next = new Array<number>(n);
      for (let j = 0; j < n; j++) {
        const r1 = this._rng.next();
        const r2 = this._rng.next();
        let v =
          this._chi *
          (p.velocity[j] +
            this._c1 * r1 * (p.bestPoint[j] - p.point[j]) +
            this._c2 * r2 * (gBest[j] - p.point[j]));
        if (v > maxVel) v = maxVel;
        else if (v < -maxVel) v = -maxVel;
        p.velocity[j] = v;
        next[j] = p.point[j] + v;
      }
      const wrapped = IMetaheuristic.cutModPoint(next, minX, maxX);
      const fit = this.evaluate(wrapped);
      p.moveTo(wrapped, fit);
      if (this.isBetter(fit, p.bestFitness)) {
        p.setBestPoint(wrapped, fit);
      }
    }
  }
}

const psoCfPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new ConstrictionPSO(problem);
    return {
      run: (params = {}) => instance.run(params as PSOCFOptions),
      runYielded: (params = {}) => instance.runYielded(params as PSOCFOptions),
    };
  },
};

export default psoCfPlugin;
