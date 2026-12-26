import { SolutionBasic } from "./ISolution";
import type {
  NormalizedMetaheuristicProblem,
  RunHistoryEntry,
  RunResult,
  YieldResult,
} from "./types";
import { SeededRandom } from "../utils/random";

export type { RunResult, YieldResult };

export interface CanonicalOptions {
  iterations?: number;
  population?: number;
  seed?: number;
  verbose?: boolean;
  maxEvaluations?: number;
  [key: string]: unknown;
}

export abstract class IMetaheuristic {
  protected _iterations: number | null = null;
  protected _population: number | null = null;
  protected _toMax: boolean;
  protected evals: number = 0;
  protected _maxEvaluations: number = 0;
  protected objectiveFunction!: (point: any[]) => number | false;
  protected repairFunction!: (point: any[]) => any[];
  protected preprocessFunction!: (point: any[]) => any[];

  constructor(toMax: boolean) {
    this._toMax = toMax;
  }

  abstract run(...args: any[]): RunResult;
  abstract initializePopulation(populationSize: number): void;

  /** Repair -> preprocess -> objective. Counts evaluations; `false` -> worst infinity. */
  protected evaluate(point: any[]): number {
    this.evals++;
    const repaired = this.repairFunction([...point]);
    const preprocessed = this.preprocessFunction([...repaired]);
    const value = this.objectiveFunction(preprocessed);
    if (value === false || !Number.isFinite(value)) {
      return this._toMax ? -Infinity : Infinity;
    }
    return value;
  }

  protected isBetter(a: number, b: number): boolean {
    return this._toMax ? a > b : a < b;
  }

  protected isBetterOrEqual(a: number, b: number): boolean {
    return this._toMax ? a >= b : a <= b;
  }

  protected budgetExhausted(): boolean {
    return this._maxEvaluations > 0 && this.evals >= this._maxEvaluations;
  }

  protected afterIteration(_iteration: number): void {
    // Hook for -with-leap and other extensions
  }

  isPointValid(point: number[]): boolean {
    const fitness = this.objectiveFunction(point);
    return fitness !== false;
  }

  findBestPoint(points: number[][]): number[] {
    let best: number[] | null = null;
    let bestFitness: number | null = null;
    for (const point of points) {
      const fitness = this.objectiveFunction(point) as number;
      if (best === null) {
        best = point;
      }
      if (bestFitness === null) {
        bestFitness = fitness;
      }
      if (this._toMax && fitness > bestFitness!) {
        best = point;
        bestFitness = fitness;
      }
      if (!this._toMax && fitness < bestFitness!) {
        best = point;
        bestFitness = fitness;
      }
    }
    return best!;
  }

  findBestSolution(solutions: SolutionBasic[]): SolutionBasic {
    let best: SolutionBasic | null = null;
    let bestFitness: number | null = null;
    for (const sol of solutions) {
      if (best === null) {
        best = sol;
      }
      if (bestFitness === null) {
        bestFitness = sol.fitness;
      }
      if (this._toMax && sol.fitness > bestFitness!) {
        best = sol;
        bestFitness = sol.fitness;
      }
      if (!this._toMax && sol.fitness < bestFitness!) {
        best = sol;
        bestFitness = sol.fitness;
      }
    }
    return best!;
  }

  static cutModPoint(point: number[], minX: number[], maxX: number[]): number[] {
    const newPoint: number[] = [];
    for (let i = 0; i < point.length; i++) {
      const min = minX[i];
      const max = maxX[i];
      const ran = Math.abs(max - min);
      const x = point[i];
      if (ran === 0) {
        newPoint.push(min);
      } else if (x < min) {
        const dist = Math.abs(x - min);
        newPoint.push(max - (dist % ran));
      } else if (x > max) {
        const dist = Math.abs(max - x);
        newPoint.push(min + (dist % ran));
      } else {
        newPoint.push(x);
      }
    }
    return newPoint;
  }
}

/**
 * Canonical base class following Section 5.1 & 5.8 of the ANMetaL architecture:
 * - Options-object parameter passing
 * - Exact `iterations + 1` frames (0..iterations), or early stop on `maxEvaluations`
 * - Monotonic elitist `bestFitness` archive
 * - Defensive copies of yielded points/fitnesses
 * - `evaluations`, `history`, and `stats` returned on `run()`
 */
export abstract class CanonicalMetaheuristic<
  TOpts extends CanonicalOptions = CanonicalOptions
> extends IMetaheuristic {
  protected _problem: NormalizedMetaheuristicProblem;
  protected _rng!: SeededRandom;
  protected _min: number;
  protected _max: number;
  protected _lower: number[];
  protected _upper: number[];
  protected _ndims: number;
  protected _width: number;
  protected _group: SolutionBasic[] = [];
  protected _best: SolutionBasic | null = null;

  constructor(problem: NormalizedMetaheuristicProblem) {
    super(problem.toMax);
    this._problem = problem;
    this._min = problem.minValue;
    this._max = problem.maxValue;
    this._lower = problem.lower ?? new Array(problem.ndims).fill(problem.minValue);
    this._upper = problem.upper ?? new Array(problem.ndims).fill(problem.maxValue);
    this._ndims = problem.ndims;
    this._width = this._max - this._min;
    this.objectiveFunction = problem.objectiveFunction;
    this.repairFunction = problem.repairFunction;
    this.preprocessFunction = problem.preprocessFunction;
  }

  protected randomPoint(): number[] {
    return this._rng.randomArray(this._ndims, this._min, this._max);
  }

  initializePopulation(populationSize: number): void {
    this._group = [];
    for (let i = 0; i < populationSize; i++) {
      const point = this.randomPoint();
      const fitness = this.evaluate(point);
      this._group.push(new SolutionBasic(point, fitness));
    }
    const best = this.findBestSolution(this._group);
    this._best = new SolutionBasic([...best.point], best.fitness);
  }

  protected reinitializeRandom(fraction: number): void {
    if (this._group.length === 0 || fraction <= 0) return;
    const count = Math.max(1, Math.floor(this._group.length * fraction));
    const bestIdx = this._findBestIndex();
    const candidates: number[] = [];
    for (let i = 0; i < this._group.length; i++) {
      if (i !== bestIdx) candidates.push(i);
    }
    this._rng.shuffle(candidates);
    const limit = Math.min(count, candidates.length);
    for (let k = 0; k < limit; k++) {
      const idx = candidates[k];
      const pt = this.randomPoint();
      const fit = this.evaluate(pt);
      this._group[idx] = new SolutionBasic(pt, fit);
    }
    this.updateBestFromGroup();
  }

  protected _findBestIndex(): number {
    let bestIdx = 0;
    for (let i = 1; i < this._group.length; i++) {
      if (this.isBetter(this._group[i].fitness, this._group[bestIdx].fitness)) {
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  protected updateBest(point: any[], fitness: number): void {
    if (this._best === null || this.isBetter(fitness, this._best.fitness)) {
      this._best = new SolutionBasic([...point], fitness);
    }
  }

  protected updateBestFromGroup(): void {
    if (this._group.length === 0) return;
    const current = this.findBestSolution(this._group);
    this.updateBest(current.point, current.fitness);
  }

  protected frame(iteration: number): YieldResult {
    return {
      iteration,
      bestFitness: this._best!.fitness,
      bestBinPoint: this.preprocessFunction([...this._best!.point]),
      points: this._group.map((s) => [...s.point]),
      fitnesses: this._group.map((s) => s.fitness),
      evaluations: this.evals,
    };
  }

  protected setup(_opts: TOpts): void {
    // Subclasses can validate options and initialize extra state before initializePopulation
  }

  protected abstract iterate(iteration: number, opts: TOpts): void;

  *runYielded(opts: TOpts = {} as TOpts): Generator<YieldResult> {
    const iterations = Number(opts.iterations ?? 100);
    const population = Number(opts.population ?? 30);
    const seed = Number(opts.seed ?? 42);
    const maxEvaluations = Number(opts.maxEvaluations ?? 0);

    if (!Number.isInteger(iterations) || iterations < 1) {
      throw new Error(`iterations must be an integer >= 1 (got ${iterations})`);
    }
    if (!Number.isFinite(maxEvaluations) || maxEvaluations < 0) {
      throw new Error(`maxEvaluations must be >= 0 (got ${maxEvaluations})`);
    }

    this._iterations = iterations;
    this._population = population;
    this._maxEvaluations = maxEvaluations;
    this.evals = 0;
    this._best = null;
    this._group = [];
    this._rng = new SeededRandom(seed);

    this.setup(opts);
    this.initializePopulation(this._population!);
    yield this.frame(0);

    for (let t = 1; t <= iterations; t++) {
      if (this.budgetExhausted()) break;
      this.iterate(t, opts);
      this.updateBestFromGroup();
      if (opts.verbose) {
        console.log(`it ${t} best ${this._best!.fitness}`);
      }
      this.afterIteration(t);
      yield this.frame(t);
    }
  }

  run(opts: TOpts = {} as TOpts): RunResult {
    let last!: YieldResult;
    const history: RunHistoryEntry[] = [];
    for (const frame of this.runYielded(opts)) {
      last = frame;
      history.push({
        iteration: frame.iteration,
        bestFitness: frame.bestFitness,
        evaluations: frame.evaluations,
      });
    }
    return {
      fitness: last.bestFitness,
      point: last.bestBinPoint,
      evaluations: this.evals,
      history,
      stats: {
        evaluations: this.evals,
        iterations: last.iteration,
      },
    };
  }
}
