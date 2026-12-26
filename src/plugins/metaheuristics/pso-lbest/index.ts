import { CanonicalMetaheuristic, CanonicalOptions, IMetaheuristic } from "../../../core/IMetaheuristic";
import { SolutionBasic, SolutionParticle } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { gridNeighbours, randomNeighbours, ringNeighbours } from "../../../utils/neighbourhoods";

const VALID_TOPOLOGIES = new Set(["ring", "vonNeumann", "random", "star"]);

export interface LbestPSOOptions extends CanonicalOptions {
  topology?: string;
  neighborhoodSize?: number;
  omega?: number;
  phiP?: number;
  phiG?: number;
}

export class LbestPSO extends CanonicalMetaheuristic<LbestPSOOptions> {
  private _particles: SolutionParticle[] = [];
  private _topology: string = "ring";
  private _neighborhoodSize: number = 2;
  private _omega: number = 0.5;
  private _phiP: number = 1;
  private _phiG: number = 1;

  protected setup(opts: LbestPSOOptions): void {
    const pop = this._population ?? 30;
    if (pop < 4) {
      throw new Error(`pso-lbest requires population >= 4 (got ${pop})`);
    }
    this._topology = String(opts.topology ?? "ring");
    if (!VALID_TOPOLOGIES.has(this._topology)) {
      throw new Error(
        `Unknown pso-lbest topology "${this._topology}". Expected ring, vonNeumann, random or star.`
      );
    }
    this._neighborhoodSize = Math.max(1, Math.floor(Number(opts.neighborhoodSize ?? 2)));
    this._omega = Number(opts.omega ?? 0.5);
    this._phiP = Number(opts.phiP ?? 1);
    this._phiG = Number(opts.phiG ?? 1);
  }

  initializePopulation(populationSize: number): void {
    this._particles = [];
    this._group = [];
    const range = this._width;
    for (let i = 0; i < populationSize; i++) {
      const pt = this.randomPoint();
      const fit = this.evaluate(pt);
      const vel = this._rng.randomArray(this._ndims, -range, range);
      const particle = new SolutionParticle(i, pt, fit, vel);
      this._particles.push(particle);
      this._group.push(particle);
    }
    const best = this.findBestSolution(this._particles);
    this._best = new SolutionBasic([...best.point], best.fitness);
  }

  private _localBestPoint(i: number): number[] {
    const N = this._particles.length;
    if (this._topology === "star") {
      return this._best!.point;
    }
    const neighbours =
      this._topology === "ring"
        ? ringNeighbours(i, N, this._neighborhoodSize)
        : this._topology === "vonNeumann"
          ? gridNeighbours(i, N)
          : randomNeighbours(this._rng, i, N, this._neighborhoodSize);

    let bestParticle = this._particles[i];
    for (const idx of neighbours) {
      const cand = this._particles[idx];
      if (this.isBetter(cand.bestFitness, bestParticle.bestFitness)) {
        bestParticle = cand;
      }
    }
    return bestParticle.bestPoint;
  }

  protected iterate(): void {
    const N = this._particles.length;
    const n = this._ndims;
    const minX = new Array(n).fill(this._min);
    const maxX = new Array(n).fill(this._max);

    const lbests = Array.from({ length: N }, (_, i) => [...this._localBestPoint(i)]);

    for (let i = 0; i < N; i++) {
      if (this.budgetExhausted()) break;
      const p = this._particles[i];
      const lb = lbests[i];
      const nextPt = new Array<number>(n);

      for (let j = 0; j < n; j++) {
        const r1 = this._rng.next();
        const r2 = this._rng.next();
        p.velocity[j] =
          this._omega * p.velocity[j] +
          this._phiP * r1 * (p.bestPoint[j] - p.point[j]) +
          this._phiG * r2 * (lb[j] - p.point[j]);
        nextPt[j] = p.point[j] + p.velocity[j];
      }

      const wrapped = IMetaheuristic.cutModPoint(nextPt, minX, maxX);
      const fit = this.evaluate(wrapped);
      p.moveTo(wrapped, fit);
      if (this.isBetter(fit, p.bestFitness)) {
        p.setBestPoint(wrapped, fit);
      }
    }
  }
}

const psoLbestPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new LbestPSO(problem);
    return {
      run: (params = {}) => instance.run(params as LbestPSOOptions),
      runYielded: (params = {}) => instance.runYielded(params as LbestPSOOptions),
    };
  },
};

export default psoLbestPlugin;
