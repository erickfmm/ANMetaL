import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";
import {
  arithmeticCrossover,
  blxAlpha,
  sbx,
  uniformCrossover,
} from "../../../utils/crossover";
import { polynomialMutation } from "../../../utils/mutation";
import { susSelect, tournamentSelect, truncate } from "../../../utils/selection";

const VALID_CROSSOVERS = new Set(["sbx", "blxAlpha", "uniform", "arithmetic"]);
const VALID_SELECTIONS = new Set(["tournament", "rank"]);

export interface RealCodedGAOptions extends CanonicalOptions {
  crossover?: string;
  crossoverRate?: number;
  etaC?: number;
  alpha?: number;
  mutationRate?: number;
  etaM?: number;
  selection?: string;
  tournamentSize?: number;
  eliteCount?: number;
}

export class RealCodedGA<
  TOpts extends RealCodedGAOptions = RealCodedGAOptions
> extends CanonicalMetaheuristic<TOpts> {
  protected _crossover: string = "sbx";
  protected _crossoverRate: number = 0.9;
  protected _etaC: number = 20;
  protected _alpha: number = 0.5;
  protected _mutationRate: number = 0;
  protected _etaM: number = 20;
  protected _selection: string = "tournament";
  protected _tournamentSize: number = 2;
  protected _eliteCount: number = 1;

  protected setup(opts: TOpts): void {
    const pop = this._population ?? 30;
    if (pop < 4) {
      throw new Error(`ga-real requires population >= 4 (got ${pop})`);
    }
    this._crossover = String(opts.crossover ?? "sbx");
    if (!VALID_CROSSOVERS.has(this._crossover)) {
      throw new Error(
        `Unknown crossover "${this._crossover}". Expected one of: ${Array.from(VALID_CROSSOVERS).join(", ")}`
      );
    }
    this._selection = String(opts.selection ?? "tournament");
    if (!VALID_SELECTIONS.has(this._selection)) {
      throw new Error(
        `Unknown selection "${this._selection}". Expected tournament or rank.`
      );
    }
    this._crossoverRate = Number(opts.crossoverRate ?? 0.9);
    this._etaC = Number(opts.etaC ?? 20);
    this._alpha = Number(opts.alpha ?? 0.5);
    this._mutationRate = Number(opts.mutationRate ?? 0);
    this._etaM = Number(opts.etaM ?? 20);
    this._tournamentSize = Math.max(2, Math.floor(Number(opts.tournamentSize ?? 2)));
    this._eliteCount = Math.max(0, Math.min(pop - 2, Math.floor(Number(opts.eliteCount ?? 1))));
  }

  protected recombine(p1: number[], p2: number[]): [number[], number[]] {
    if (this._rng.next() >= this._crossoverRate) {
      return [[...p1], [...p2]];
    }
    if (this._crossover === "sbx") {
      return sbx(this._rng, p1, p2, this._min, this._max, this._etaC);
    }
    if (this._crossover === "blxAlpha") {
      return blxAlpha(this._rng, p1, p2, this._min, this._max, this._alpha);
    }
    if (this._crossover === "uniform") {
      return uniformCrossover(this._rng, p1, p2);
    }
    return arithmeticCrossover(this._rng, p1, p2, this._min, this._max);
  }

  protected postProcessChild(child: SolutionBasic): SolutionBasic {
    return child;
  }

  protected iterate(): void {
    const N = this._group.length;
    const needed = N - this._eliteCount;
    const elites = truncate(this._group, this._eliteCount, this._toMax).map(
      (s) => new SolutionBasic([...s.point], s.fitness)
    );

    const pm = this._mutationRate > 0 ? this._mutationRate : 1 / this._ndims;
    let rankPool: number[] = [];
    let rankCursor = 0;
    if (this._selection === "rank") {
      rankPool = susSelect(
        this._rng,
        this._group.map((s) => s.fitness),
        this._toMax,
        Math.max(2, needed + (needed % 2))
      );
      this._rng.shuffle(rankPool);
    }

    const pickParent = (): SolutionBasic => {
      if (this._selection === "rank") {
        const idx = rankPool[rankCursor % rankPool.length];
        rankCursor++;
        return this._group[idx];
      }
      return tournamentSelect(this._rng, this._group, this._tournamentSize, this._toMax);
    };

    const children: SolutionBasic[] = [];
    while (children.length < needed && !this.budgetExhausted()) {
      const a = pickParent();
      const b = pickParent();
      const [raw1, raw2] = this.recombine(a.point, b.point);
      for (const raw of [raw1, raw2]) {
        if (children.length >= needed || this.budgetExhausted()) break;
        const mutated = clampPoint(
          polynomialMutation(this._rng, raw, this._min, this._max, this._etaM, pm),
          this._min,
          this._max
        );
        const fit = this.evaluate(mutated);
        children.push(this.postProcessChild(new SolutionBasic(mutated, fit)));
      }
    }

    const combined = [...elites, ...children];
    while (combined.length < N) {
      combined.push(new SolutionBasic([...this._group[combined.length].point], this._group[combined.length].fitness));
    }
    this._group = combined.slice(0, N);
  }
}

const gaRealPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new RealCodedGA(problem);
    return {
      run: (params = {}) => instance.run(params as RealCodedGAOptions),
      runYielded: (params = {}) => instance.runYielded(params as RealCodedGAOptions),
    };
  },
};

export default gaRealPlugin;
