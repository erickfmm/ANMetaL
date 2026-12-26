import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl, NormalizedMetaheuristicProblem } from "../../../core/types";
import {
  cxCrossover,
  erxCrossover,
  insertMutation,
  inversionMutation,
  isPermutationProblem,
  oxCrossover,
  pmxCrossover,
  scrambleMutation,
  swapMutation,
} from "../../../utils/permutation";
import { tournamentSelect, truncate } from "../../../utils/selection";

const VALID_CROSSOVERS = new Set(["ox", "pmx", "cx", "erx"]);
const VALID_MUTATIONS = new Set(["invert", "swap", "insert", "scramble"]);

export interface PermutationGAOptions extends CanonicalOptions {
  crossover?: string;
  crossoverRate?: number;
  mutation?: string;
  mutationRate?: number;
  tournamentSize?: number;
  eliteCount?: number;
}

export class PermutationGA extends CanonicalMetaheuristic<PermutationGAOptions> {
  private _alphabet: (number | string)[];
  private _crossover: string = "ox";
  private _crossoverRate: number = 0.9;
  private _mutation: string = "invert";
  private _mutationRate: number = 0.2;
  private _tournamentSize: number = 2;
  private _eliteCount: number = 1;

  constructor(problem: NormalizedMetaheuristicProblem) {
    super(problem);
    if (!isPermutationProblem(problem)) {
      throw new Error(
        "ga-permutation requires a permutation problem (all dimensions must share one category set of size ndims)"
      );
    }
    this._alphabet = [...problem.categorics![0]];
  }

  protected setup(opts: PermutationGAOptions): void {
    const pop = this._population ?? 30;
    if (pop < 4) {
      throw new Error(`ga-permutation requires population >= 4 (got ${pop})`);
    }
    this._crossover = String(opts.crossover ?? "ox");
    if (!VALID_CROSSOVERS.has(this._crossover)) {
      throw new Error(
        `Unknown permutation crossover "${this._crossover}". Expected ox, pmx, cx or erx.`
      );
    }
    this._mutation = String(opts.mutation ?? "invert");
    if (!VALID_MUTATIONS.has(this._mutation)) {
      throw new Error(
        `Unknown permutation mutation "${this._mutation}". Expected invert, swap, insert or scramble.`
      );
    }
    this._crossoverRate = Number(opts.crossoverRate ?? 0.9);
    this._mutationRate = Number(opts.mutationRate ?? 0.2);
    this._tournamentSize = Math.max(2, Math.floor(Number(opts.tournamentSize ?? 2)));
    this._eliteCount = Math.max(0, Math.min(pop - 2, Math.floor(Number(opts.eliteCount ?? 1))));
  }

  protected randomPoint(): any[] {
    return this._rng.shuffle([...this._alphabet]);
  }

  private _recombine(a: any[], b: any[]): [any[], any[]] {
    if (this._rng.next() >= this._crossoverRate) {
      return [[...a], [...b]];
    }
    if (this._crossover === "ox") return oxCrossover(this._rng, a, b);
    if (this._crossover === "pmx") return pmxCrossover(this._rng, a, b);
    if (this._crossover === "cx") return cxCrossover(this._rng, a, b);
    return erxCrossover(this._rng, a, b);
  }

  private _mutate(x: any[]): any[] {
    if (this._rng.next() >= this._mutationRate) return x;
    if (this._mutation === "invert") return inversionMutation(this._rng, x);
    if (this._mutation === "swap") return swapMutation(this._rng, x);
    if (this._mutation === "insert") return insertMutation(this._rng, x);
    return scrambleMutation(this._rng, x);
  }

  protected iterate(): void {
    const N = this._group.length;
    const needed = N - this._eliteCount;
    const elites = truncate(this._group, this._eliteCount, this._toMax).map(
      (s) => new SolutionBasic([...s.point], s.fitness)
    );

    const children: SolutionBasic[] = [];
    while (children.length < needed && !this.budgetExhausted()) {
      const a = tournamentSelect(this._rng, this._group, this._tournamentSize, this._toMax);
      const b = tournamentSelect(this._rng, this._group, this._tournamentSize, this._toMax);
      const [c1, c2] = this._recombine(a.point, b.point);
      for (const raw of [c1, c2]) {
        if (children.length >= needed || this.budgetExhausted()) break;
        const child = this._mutate(raw);
        const fit = this.evaluate(child);
        children.push(new SolutionBasic(child, fit));
      }
    }

    const combined = [...elites, ...children];
    while (combined.length < N) {
      combined.push(new SolutionBasic([...this._group[combined.length].point], this._group[combined.length].fitness));
    }
    this._group = combined.slice(0, N);
  }
}

const gaPermutationPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new PermutationGA(problem);
    return {
      run: (params = {}) => instance.run(params as PermutationGAOptions),
      runYielded: (params = {}) => instance.runYielded(params as PermutationGAOptions),
    };
  },
};

export default gaPermutationPlugin;
