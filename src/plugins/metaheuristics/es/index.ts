import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { reflectPoint } from "../../../utils/bounds";

export interface ESOptions extends CanonicalOptions {
  mu?: number;
  sigma?: number;
  selection?: string;
  recombination?: string;
}

class SolutionWithStrategy extends SolutionBasic {
  sigma: number[];
  constructor(point: number[], fitness: number, sigma: number[]) {
    super(point, fitness);
    this.sigma = sigma;
  }
}

export class EvolutionStrategy extends CanonicalMetaheuristic<ESOptions> {
  private _mu: number = 5;
  private _sigma0: number = 0.1;
  private _selection: string = "comma";
  private _recombination: string = "intermediate";
  private _parents: SolutionWithStrategy[] = [];

  protected setup(opts: ESOptions): void {
    const lambda = this._population ?? 30;
    if (lambda < 2) {
      throw new Error(`es requires population (lambda) >= 2 (got ${lambda})`);
    }
    this._mu = Math.floor(Number(opts.mu ?? 5));
    if (this._mu < 1 || this._mu > lambda) {
      throw new Error(`es requires 1 <= mu <= population (${lambda}), got mu=${this._mu}`);
    }
    this._sigma0 = Number(opts.sigma ?? 0.1);
    this._selection = String(opts.selection ?? "comma");
    if (this._selection !== "comma" && this._selection !== "plus") {
      throw new Error(`Unknown ES selection "${this._selection}". Expected comma or plus.`);
    }
    this._recombination = String(opts.recombination ?? "intermediate");
    if (this._recombination !== "intermediate" && this._recombination !== "discrete") {
      throw new Error(
        `Unknown ES recombination "${this._recombination}". Expected intermediate or discrete.`
      );
    }
  }

  initializePopulation(populationSize: number): void {
    this._group = [];
    const initSig = Math.max(1e-8, this._sigma0 * this._width);
    const all: SolutionWithStrategy[] = [];
    for (let i = 0; i < populationSize; i++) {
      const pt = this.randomPoint();
      const fit = this.evaluate(pt);
      const sol = new SolutionWithStrategy(pt, fit, new Array(this._ndims).fill(initSig));
      all.push(sol);
      this._group.push(sol);
    }
    all.sort((a, b) => (this._toMax ? b.fitness - a.fitness : a.fitness - b.fitness));
    this._parents = all.slice(0, this._mu);
    this._best = new SolutionBasic([...this._parents[0].point], this._parents[0].fitness);
  }

  protected iterate(): void {
    const lambda = this._population!;
    const n = this._ndims;
    const tau0 = 1 / Math.sqrt(2 * n);
    const tau1 = 1 / Math.sqrt(2 * Math.sqrt(n));
    const minSig = 1e-12 * Math.max(1, this._width);

    const offspring: SolutionWithStrategy[] = [];
    for (let k = 0; k < lambda; k++) {
      if (this.budgetExhausted()) break;
      const p1 = this._parents[this._rng.nextInt(0, this._parents.length)];
      const p2 = this._parents[this._rng.nextInt(0, this._parents.length)];

      const x = new Array<number>(n);
      const sig = new Array<number>(n);
      const globalZ = this._rng.normal(0, 1);

      for (let j = 0; j < n; j++) {
        const baseX =
          this._recombination === "intermediate"
            ? 0.5 * (p1.point[j] + p2.point[j])
            : this._rng.next() < 0.5
              ? p1.point[j]
              : p2.point[j];
        const baseSig =
          this._recombination === "intermediate"
            ? 0.5 * (p1.sigma[j] + p2.sigma[j])
            : this._rng.next() < 0.5
              ? p1.sigma[j]
              : p2.sigma[j];
        const newSig = Math.max(
          minSig,
          Math.min(this._width, baseSig * Math.exp(tau0 * globalZ + tau1 * this._rng.normal(0, 1)))
        );
        sig[j] = newSig;
        x[j] = baseX + newSig * this._rng.normal(0, 1);
      }

      const reflected = reflectPoint(x, this._min, this._max);
      const fit = this.evaluate(reflected);
      offspring.push(new SolutionWithStrategy(reflected, fit, sig));
    }

    if (offspring.length === 0) return;
    this._group = offspring;

    const pool = this._selection === "comma" ? [...offspring] : [...this._parents, ...offspring];
    pool.sort((a, b) => (this._toMax ? b.fitness - a.fitness : a.fitness - b.fitness));
    this._parents = pool.slice(0, this._mu);
  }
}

const esPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new EvolutionStrategy(problem);
    return {
      run: (params = {}) => instance.run(params as ESOptions),
      runYielded: (params = {}) => instance.runYielded(params as ESOptions),
    };
  },
};

export default esPlugin;
