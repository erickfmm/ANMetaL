import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl, NormalizedMetaheuristicProblem } from "../../../core/types";
import {
  sShape1,
  sShape2,
  sShape3,
  sShape4,
  vShape1,
  vShape2,
  vShape3,
  vShape4,
} from "../../../utils/binarizationFloat";
import { complement, elitist, standard } from "../../../utils/binarizationStrategy";
import { isBinaryProblem } from "../../../utils/permutation";

const TRANSFER_FNS: Record<string, (v: number) => number> = {
  sigmoid: sShape2,
  sShape1,
  sShape2,
  sShape3,
  sShape4,
  vShape1,
  vShape2,
  vShape3,
  vShape4,
};

const VALID_RULES = new Set(["standard", "complement", "elitist"]);

export interface BinaryPSOOptions extends CanonicalOptions {
  transfer?: string;
  binarizationRule?: string;
  vMax?: number;
  omega?: number;
  phiP?: number;
  phiG?: number;
}

interface BinaryParticle {
  bits: number[];
  velocity: number[];
  pBestBits: number[];
  pBestFitness: number;
}

export class BinaryPSO extends CanonicalMetaheuristic<BinaryPSOOptions> {
  private _categorics: (number | string)[][];
  private _particles: BinaryParticle[] = [];
  private _gBestBits: number[] = [];
  private _transferFn: (v: number) => number = sShape2;
  private _rule: string = "standard";
  private _vMax: number = 4;
  private _omega: number = 0.5;
  private _phiP: number = 1;
  private _phiG: number = 1;

  constructor(problem: NormalizedMetaheuristicProblem) {
    super(problem);
    if (!isBinaryProblem(problem)) {
      throw new Error("bpso requires binary problems (two categories per dimension)");
    }
    this._categorics = problem.categorics!;
  }

  protected setup(opts: BinaryPSOOptions): void {
    const pop = this._population ?? 30;
    if (pop < 2) {
      throw new Error(`bpso requires population >= 2 (got ${pop})`);
    }
    const transferName = String(opts.transfer ?? "sigmoid");
    const fn = TRANSFER_FNS[transferName];
    if (!fn) {
      throw new Error(
        `Unknown bpso transfer function "${transferName}". Expected sigmoid, sShape1..4 or vShape1..4.`
      );
    }
    this._transferFn = fn;
    this._rule = String(opts.binarizationRule ?? "standard");
    if (!VALID_RULES.has(this._rule)) {
      throw new Error(
        `Unknown bpso binarizationRule "${this._rule}". Expected standard, complement or elitist.`
      );
    }
    this._vMax = Number(opts.vMax ?? 4);
    this._omega = Number(opts.omega ?? 0.5);
    this._phiP = Number(opts.phiP ?? 1);
    this._phiG = Number(opts.phiG ?? 1);
  }

  private _bitsToPoint(bits: number[]): (number | string)[] {
    return bits.map((b, j) => this._categorics[j][b]);
  }

  private _pointToBits(pt: any[]): number[] {
    return pt.map((v, j) => (v === this._categorics[j][1] ? 1 : 0));
  }

  initializePopulation(populationSize: number): void {
    this._particles = [];
    this._group = [];
    let bestIdx = 0;

    for (let i = 0; i < populationSize; i++) {
      const bits = Array.from({ length: this._ndims }, () => (this._rng.next() < 0.5 ? 1 : 0));
      const velocity = this._rng.randomArray(this._ndims, -this._vMax, this._vMax);
      const rawPt = this._bitsToPoint(bits);
      const repairedPt = this.repairFunction([...rawPt]);
      const repairedBits = this._pointToBits(repairedPt);
      const fit = this.evaluate(repairedPt);
      this._particles.push({
        bits: repairedBits,
        velocity,
        pBestBits: [...repairedBits],
        pBestFitness: fit,
      });
      this._group.push(new SolutionBasic(repairedPt, fit));
      if (this.isBetter(fit, this._group[bestIdx].fitness)) {
        bestIdx = i;
      }
    }

    this._gBestBits = [...this._particles[bestIdx].bits];
    this._best = new SolutionBasic([...this._group[bestIdx].point], this._group[bestIdx].fitness);
  }

  protected iterate(): void {
    const N = this._particles.length;
    const n = this._ndims;
    const gBestBits = [...this._gBestBits];

    for (let i = 0; i < N; i++) {
      if (this.budgetExhausted()) break;
      const p = this._particles[i];
      const nextBits = new Array<number>(n);

      for (let j = 0; j < n; j++) {
        const r1 = this._rng.next();
        const r2 = this._rng.next();
        let v =
          this._omega * p.velocity[j] +
          this._phiP * r1 * (p.pBestBits[j] - p.bits[j]) +
          this._phiG * r2 * (gBestBits[j] - p.bits[j]);
        if (v < -this._vMax) v = -this._vMax;
        else if (v > this._vMax) v = this._vMax;
        p.velocity[j] = v;

        const prob = this._transferFn(v);
        if (this._rule === "standard") {
          nextBits[j] = standard(prob, this._rng.next());
        } else if (this._rule === "complement") {
          nextBits[j] = complement(prob, this._rng.next(), p.bits[j]);
        } else {
          nextBits[j] = elitist(prob, this._rng.next(), this._rng.next());
        }
      }

      const rawPt = this._bitsToPoint(nextBits);
      const repairedPt = this.repairFunction([...rawPt]);
      const repairedBits = this._pointToBits(repairedPt);
      const fit = this.evaluate(repairedPt);

      p.bits = repairedBits;
      this._group[i] = new SolutionBasic(repairedPt, fit);

      if (this.isBetter(fit, p.pBestFitness)) {
        p.pBestBits = [...repairedBits];
        p.pBestFitness = fit;
      }
      if (this.isBetter(fit, this._best!.fitness)) {
        this._gBestBits = [...repairedBits];
        this._best = new SolutionBasic([...repairedPt], fit);
      }
    }
  }
}

const bpsoPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new BinaryPSO(problem);
    return {
      run: (params = {}) => instance.run(params as BinaryPSOOptions),
      runYielded: (params = {}) => instance.runYielded(params as BinaryPSOOptions),
    };
  },
};

export default bpsoPlugin;
