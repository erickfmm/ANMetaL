import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl, NormalizedMetaheuristicProblem } from "../../../core/types";
import { isPermutationProblem } from "../../../utils/permutation";

const VALID_VARIANTS = new Set(["acs", "as", "mmas"]);

export interface ACSOptions extends CanonicalOptions {
  variant?: string;
  alpha?: number;
  beta?: number;
  evaporationRate?: number;
  localEvaporation?: number;
  q0?: number;
  deposit?: number;
}

export class AntColonySystem extends CanonicalMetaheuristic<ACSOptions> {
  private _alphabet: (number | string)[];
  private _distances: number[][];
  private _eta: Float64Array;
  private _tau: Float64Array;
  private _tau0: number = 1e-4;
  private _tauMin: number = 1e-6;
  private _tauMax: number = 1;
  private _variant: string = "acs";
  private _alpha: number = 1;
  private _beta: number = 2;
  private _rho: number = 0.5;
  private _xi: number = 0.1;
  private _q0: number = 0.9;
  private _Q: number = 1;
  private _bestIdxTour: number[] = [];

  constructor(problem: NormalizedMetaheuristicProblem) {
    super(problem);
    if (!isPermutationProblem(problem) || !Array.isArray(problem.distances)) {
      throw new Error("acs requires a permutation problem with a distances matrix");
    }
    this._alphabet = [...problem.categorics![0]];
    this._distances = problem.distances;
    const n = this._ndims;
    this._eta = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const d = this._distances[i]?.[j] ?? 1;
        this._eta[i * n + j] = d > 1e-12 ? 1 / d : 1e6;
      }
    }
    this._tau = new Float64Array(n * n);
  }

  get pheromoneBounds(): { min: number; max: number } {
    return { min: this._tauMin, max: this._tauMax };
  }

  get pheromones(): Float64Array {
    return this._tau;
  }

  protected setup(opts: ACSOptions): void {
    const pop = this._population ?? 30;
    if (pop < 2) {
      throw new Error(`acs requires population >= 2 (got ${pop})`);
    }
    this._variant = String(opts.variant ?? "acs");
    if (!VALID_VARIANTS.has(this._variant)) {
      throw new Error(`Unknown ACS variant "${this._variant}". Expected acs, as or mmas.`);
    }
    this._alpha = Number(opts.alpha ?? 1);
    this._beta = Number(opts.beta ?? 2);
    this._rho = Number(opts.evaporationRate ?? 0.5);
    this._xi = Number(opts.localEvaporation ?? 0.1);
    this._q0 = Number(opts.q0 ?? 0.9);
    this._Q = Number(opts.deposit ?? 1);
  }

  private _nearestNeighborLength(start: number): number {
    const n = this._ndims;
    const visited = new Uint8Array(n);
    visited[start] = 1;
    let curr = start;
    let total = 0;
    for (let step = 1; step < n; step++) {
      let bestNext = -1;
      let bestDist = Infinity;
      for (let j = 0; j < n; j++) {
        if (!visited[j] && this._distances[curr][j] < bestDist) {
          bestDist = this._distances[curr][j];
          bestNext = j;
        }
      }
      if (bestNext === -1) break;
      visited[bestNext] = 1;
      total += bestDist;
      curr = bestNext;
    }
    total += this._distances[curr][start];
    return Math.max(total, 1e-6);
  }

  private _idxTourToPoint(tour: number[]): (number | string)[] {
    return tour.map((idx) => this._alphabet[idx]);
  }

  initializePopulation(populationSize: number): void {
    const n = this._ndims;
    const nnLen = this._nearestNeighborLength(this._rng.nextInt(0, n));
    if (this._variant === "acs") {
      this._tau0 = 1 / (n * nnLen);
      this._tau.fill(this._tau0);
    } else if (this._variant === "mmas") {
      this._tauMax = 1 / (this._rho * nnLen);
      this._tauMin = this._tauMax / (2 * n);
      this._tau0 = this._tauMax;
      this._tau.fill(this._tauMax);
    } else {
      this._tau0 = 1e-6;
      this._tau.fill(this._tau0);
    }

    this._group = [];
    this._bestIdxTour = [];
    for (let m = 0; m < populationSize; m++) {
      const idxTour = this._rng.shuffle(Array.from({ length: n }, (_, i) => i));
      const pt = this._idxTourToPoint(idxTour);
      const fit = this.evaluate(pt);
      this._group.push(new SolutionBasic(pt, fit));
      if (this._best === null || this.isBetter(fit, this._best.fitness)) {
        this._best = new SolutionBasic([...pt], fit);
        this._bestIdxTour = [...idxTour];
      }
    }
  }

  protected iterate(t: number): void {
    const M = this._population!;
    const n = this._ndims;
    const tours: number[][] = [];
    const fitnesses: number[] = [];
    const nextGroup: SolutionBasic[] = [];

    for (let m = 0; m < M; m++) {
      if (this.budgetExhausted()) break;
      const start = this._rng.nextInt(0, n);
      const visited = new Uint8Array(n);
      visited[start] = 1;
      const tour = [start];
      let curr = start;

      for (let step = 1; step < n; step++) {
        let bestJ = -1;
        let bestDesir = -1;
        let sumDesir = 0;
        const candidates: number[] = [];
        const weights: number[] = [];

        for (let j = 0; j < n; j++) {
          if (visited[j]) continue;
          const idx = curr * n + j;
          const w = Math.pow(this._tau[idx], this._alpha) * Math.pow(this._eta[idx], this._beta);
          candidates.push(j);
          weights.push(w);
          sumDesir += w;
          if (w > bestDesir) {
            bestDesir = w;
            bestJ = j;
          }
        }

        let chosen = bestJ;
        if (!(this._variant === "acs" && this._rng.next() <= this._q0)) {
          if (sumDesir > 0) {
            let r = this._rng.next() * sumDesir;
            chosen = candidates[candidates.length - 1];
            for (let k = 0; k < candidates.length; k++) {
              r -= weights[k];
              if (r <= 0) {
                chosen = candidates[k];
                break;
              }
            }
          } else {
            chosen = candidates[this._rng.nextInt(0, candidates.length)];
          }
        }

        if (this._variant === "acs") {
          const edgeIdx = curr * n + chosen;
          this._tau[edgeIdx] = (1 - this._xi) * this._tau[edgeIdx] + this._xi * this._tau0;
        }

        visited[chosen] = 1;
        tour.push(chosen);
        curr = chosen;
      }

      const pt = this._idxTourToPoint(tour);
      const fit = this.evaluate(pt);
      tours.push(tour);
      fitnesses.push(fit);
      nextGroup.push(new SolutionBasic(pt, fit));

      if (this.isBetter(fit, this._best!.fitness)) {
        this._best = new SolutionBasic([...pt], fit);
        this._bestIdxTour = [...tour];
      }
    }

    if (nextGroup.length === 0) return;
    this._group = nextGroup;

    // Global pheromone evaporation
    const keep = 1 - this._rho;
    for (let idx = 0; idx < this._tau.length; idx++) {
      this._tau[idx] *= keep;
    }

    const depositOnTour = (tour: number[], amount: number) => {
      for (let k = 0; k < n; k++) {
        const a = tour[k];
        const b = tour[(k + 1) % n];
        this._tau[a * n + b] += amount;
        this._tau[b * n + a] += amount;
      }
    };

    const qualityToPositive = (fit: number): number => {
      if (this._toMax) return Math.max(1e-6, fit);
      return 1 / Math.max(1e-6, Math.abs(fit));
    };

    if (this._variant === "acs") {
      depositOnTour(this._bestIdxTour, this._rho * qualityToPositive(this._best!.fitness));
    } else if (this._variant === "as") {
      for (let m = 0; m < tours.length; m++) {
        depositOnTour(tours[m], this._Q * qualityToPositive(fitnesses[m]));
      }
    } else {
      // MMAS: alternate iteration-best and global-best, clamp to [tauMin, tauMax]
      let iterBestIdx = 0;
      for (let m = 1; m < fitnesses.length; m++) {
        if (this.isBetter(fitnesses[m], fitnesses[iterBestIdx])) iterBestIdx = m;
      }
      const useGlobal = t % 2 === 0;
      const tourToUse = useGlobal ? this._bestIdxTour : tours[iterBestIdx];
      const fitToUse = useGlobal ? this._best!.fitness : fitnesses[iterBestIdx];
      const invBest = qualityToPositive(this._best!.fitness);
      this._tauMax = invBest / this._rho;
      this._tauMin = this._tauMax / (2 * n);
      depositOnTour(tourToUse, qualityToPositive(fitToUse));

      for (let idx = 0; idx < this._tau.length; idx++) {
        if (this._tau[idx] < this._tauMin) this._tau[idx] = this._tauMin;
        else if (this._tau[idx] > this._tauMax) this._tau[idx] = this._tauMax;
      }
    }
  }
}

const acsPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new AntColonySystem(problem);
    return {
      run: (params = {}) => instance.run(params as ACSOptions),
      runYielded: (params = {}) => instance.runYielded(params as ACSOptions),
    };
  },
};

export default acsPlugin;
