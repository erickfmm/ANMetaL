import { CanonicalMetaheuristic, CanonicalOptions, IMetaheuristic } from "../../../core/IMetaheuristic";
import { SolutionBasic, SolutionParticle } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";

export interface CLPSOOptions extends CanonicalOptions {
  learningProbMin?: number;
  learningProbMax?: number;
  refreshingGap?: number;
  omegaStart?: number;
  omegaEnd?: number;
  c?: number;
}

export class ComprehensiveLearningPSO extends CanonicalMetaheuristic<CLPSOOptions> {
  private _particles: SolutionParticle[] = [];
  private _pc: number[] = [];
  private _exemplars: number[][] = [];
  private _stagnation: number[] = [];
  private _pMin: number = 0.05;
  private _pMax: number = 0.5;
  private _refreshGap: number = 7;
  private _omegaStart: number = 0.9;
  private _omegaEnd: number = 0.4;
  private _c: number = 1.49445;

  protected setup(opts: CLPSOOptions): void {
    if ((this._population ?? 0) < 2) {
      throw new Error(`clpso requires population >= 2 (got ${this._population})`);
    }
    this._pMin = Number(opts.learningProbMin ?? 0.05);
    this._pMax = Number(opts.learningProbMax ?? 0.5);
    this._refreshGap = Math.max(1, Math.floor(Number(opts.refreshingGap ?? 7)));
    this._omegaStart = Number(opts.omegaStart ?? 0.9);
    this._omegaEnd = Number(opts.omegaEnd ?? 0.4);
    this._c = Number(opts.c ?? 1.49445);
  }

  private _assignExemplars(i: number): void {
    const N = this._particles.length;
    const n = this._ndims;
    const pc = this._pc[i];
    const ex = new Array<number>(n);
    let anyOther = false;
    for (let j = 0; j < n; j++) {
      if (this._rng.next() < pc) {
        // Binary tournament between two particles != i
        let f1 = this._rng.nextInt(0, N);
        while (f1 === i && N > 1) f1 = this._rng.nextInt(0, N);
        let f2 = this._rng.nextInt(0, N);
        while (f2 === i && N > 1) f2 = this._rng.nextInt(0, N);
        ex[j] = this.isBetter(this._particles[f1].bestFitness, this._particles[f2].bestFitness)
          ? f1
          : f2;
        anyOther = true;
      } else {
        ex[j] = i;
      }
    }
    if (!anyOther && N > 1) {
      const randDim = this._rng.nextInt(0, n);
      let other = this._rng.nextInt(0, N);
      while (other === i) other = this._rng.nextInt(0, N);
      ex[randDim] = other;
    }
    this._exemplars[i] = ex;
    this._stagnation[i] = 0;
  }

  initializePopulation(populationSize: number): void {
    this._particles = [];
    this._group = [];
    this._pc = [];
    this._exemplars = [];
    this._stagnation = [];
    const range = this._width * 0.2;

    for (let i = 0; i < populationSize; i++) {
      const pt = this.randomPoint();
      const fit = this.evaluate(pt);
      const vel = this._rng.randomArray(this._ndims, -range, range);
      const p = new SolutionParticle(i, pt, fit, vel);
      this._particles.push(p);
      this._group.push(p);

      const ratio = populationSize > 1 ? (10 * i) / (populationSize - 1) : 0;
      const pc = this._pMin + (this._pMax - this._pMin) * ((Math.exp(ratio) - 1) / (Math.exp(10) - 1));
      this._pc.push(pc);
      this._stagnation.push(0);
    }
    for (let i = 0; i < populationSize; i++) {
      this._assignExemplars(i);
    }
    const best = this.findBestSolution(this._particles);
    this._best = new SolutionBasic([...best.point], best.fitness);
  }

  protected iterate(t: number): void {
    const N = this._particles.length;
    const n = this._ndims;
    const T = Math.max(1, this._iterations!);
    const w = this._omegaStart + ((t - 1) / T) * (this._omegaEnd - this._omegaStart);
    const minX = new Array(n).fill(this._min);
    const maxX = new Array(n).fill(this._max);
    const vMax = 0.2 * this._width;

    for (let i = 0; i < N; i++) {
      if (this.budgetExhausted()) break;
      if (this._stagnation[i] >= this._refreshGap) {
        this._assignExemplars(i);
      }
      const p = this._particles[i];
      const ex = this._exemplars[i];
      const next = new Array<number>(n);

      for (let j = 0; j < n; j++) {
        const target = this._particles[ex[j]].bestPoint[j];
        let v = w * p.velocity[j] + this._c * this._rng.next() * (target - p.point[j]);
        if (v > vMax) v = vMax;
        else if (v < -vMax) v = -vMax;
        p.velocity[j] = v;
        next[j] = p.point[j] + v;
      }

      const wrapped = IMetaheuristic.cutModPoint(next, minX, maxX);
      const fit = this.evaluate(wrapped);
      p.moveTo(wrapped, fit);
      if (this.isBetter(fit, p.bestFitness)) {
        p.setBestPoint(wrapped, fit);
        this._stagnation[i] = 0;
      } else {
        this._stagnation[i]++;
      }
    }
  }
}

const clpsoPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new ComprehensiveLearningPSO(problem);
    return {
      run: (params = {}) => instance.run(params as CLPSOOptions),
      runYielded: (params = {}) => instance.runYielded(params as CLPSOOptions),
    };
  },
};

export default clpsoPlugin;
