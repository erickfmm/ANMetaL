import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { midpointRepair } from "../../../utils/bounds";

export interface LshadeOptions extends CanonicalOptions {
  H?: number;
  pBestRate?: number;
  archiveRate?: number;
  nMin?: number;
}

export class Lshade extends CanonicalMetaheuristic<LshadeOptions> {
  private _H: number = 6;
  private _pBestRate: number = 0.11;
  private _archiveRate: number = 1.4;
  private _nMin: number = 4;
  private _npInit: number = 100;
  private _memF: number[] = [];
  private _memCR: number[] = [];
  private _memIdx: number = 0;
  private _archive: number[][] = [];

  protected setup(opts: LshadeOptions): void {
    const pop = this._population ?? 100;
    if (pop < 4) {
      throw new Error(`lshade requires population >= 4 (got ${pop})`);
    }
    this._npInit = pop;
    this._H = Math.max(2, Math.floor(Number(opts.H ?? 6)));
    this._pBestRate = Number(opts.pBestRate ?? 0.11);
    this._archiveRate = Number(opts.archiveRate ?? 1.4);
    this._nMin = Math.max(2, Math.floor(Number(opts.nMin ?? 4)));
    this._memF = new Array(this._H).fill(0.5);
    this._memCR = new Array(this._H).fill(0.5);
    this._memIdx = 0;
    this._archive = [];
  }

  protected iterate(t: number): void {
    const NP = this._group.length;
    const n = this._ndims;
    const order = Array.from({ length: NP }, (_, i) => i).sort((a, b) =>
      this._toMax
        ? this._group[b].fitness - this._group[a].fitness
        : this._group[a].fitness - this._group[b].fitness
    );
    const pCount = Math.max(2, Math.min(NP, Math.round(this._pBestRate * NP)));

    const sF: number[] = [];
    const sCR: number[] = [];
    const weights: number[] = [];
    const replaced: number[][] = [];
    const nextGroup: SolutionBasic[] = [...this._group];

    for (let i = 0; i < NP; i++) {
      if (this.budgetExhausted()) break;
      const r = this._rng.nextInt(0, this._H);
      let cr = this._rng.normal(this._memCR[r], 0.1);
      if (cr < 0) cr = 0;
      else if (cr > 1) cr = 1;

      let f = 0;
      let guard = 0;
      while (f <= 0 && guard < 100) {
        f = this._rng.nextCauchy(this._memF[r], 0.1);
        guard++;
      }
      if (f <= 0) f = 0.5;
      if (f > 1) f = 1;

      const pBestIdx = order[this._rng.nextInt(0, pCount)];
      const xPbest = this._group[pBestIdx].point;

      let r1 = this._rng.nextInt(0, NP);
      while (r1 === i) r1 = this._rng.nextInt(0, NP);
      const xR1 = this._group[r1].point;

      const totalPool = NP + this._archive.length;
      let r2 = this._rng.nextInt(0, totalPool);
      let r2Guard = 0;
      while ((r2 === i || r2 === r1) && r2Guard < 50) {
        r2 = this._rng.nextInt(0, totalPool);
        r2Guard++;
      }
      const xR2 = r2 < NP ? this._group[r2].point : this._archive[r2 - NP];
      const xi = this._group[i].point;

      const v = new Array<number>(n);
      for (let j = 0; j < n; j++) {
        v[j] = xi[j] + f * (xPbest[j] - xi[j]) + f * (xR1[j] - xR2[j]);
      }
      const repairedV = midpointRepair(v, xi, this._min, this._max);
      const jRand = this._rng.nextIntInclusive(0, n - 1);
      const u = new Array<number>(n);
      for (let j = 0; j < n; j++) {
        u[j] = j === jRand || this._rng.next() <= cr ? repairedV[j] : xi[j];
      }

      const fu = this.evaluate(u);
      const fi = this._group[i].fitness;
      if (this.isBetterOrEqual(fu, fi)) {
        nextGroup[i] = new SolutionBasic(u, fu);
        if (this.isBetter(fu, fi)) {
          replaced.push([...xi]);
          sF.push(f);
          sCR.push(cr);
          weights.push(Math.abs(fu - fi));
        }
      }
    }

    this._group = nextGroup;

    // Update archive
    for (const pt of replaced) this._archive.push(pt);
    const maxArchive = Math.round(this._archiveRate * this._group.length);
    while (this._archive.length > maxArchive) {
      const remIdx = this._rng.nextInt(0, this._archive.length);
      this._archive.splice(remIdx, 1);
    }

    // Update success-history memories (weighted Lehmer mean for F, weighted arithmetic mean for CR)
    if (sF.length > 0) {
      const sumW = weights.reduce((acc, w) => acc + w, 0);
      let numF = 0;
      let denF = 0;
      let meanCR = 0;
      for (let k = 0; k < sF.length; k++) {
        const wk = sumW > 0 ? weights[k] / sumW : 1 / sF.length;
        numF += wk * sF[k] * sF[k];
        denF += wk * sF[k];
        meanCR += wk * sCR[k];
      }
      if (denF > 0) this._memF[this._memIdx] = numF / denF;
      this._memCR[this._memIdx] = meanCR;
      this._memIdx = (this._memIdx + 1) % this._H;
    }

    // Linear population size reduction (LPSR)
    if (this._npInit > this._nMin) {
      const totalIters = Math.max(1, this._iterations!);
      const npTarget = Math.max(
        this._nMin,
        Math.round(this._npInit + (t / totalIters) * (this._nMin - this._npInit))
      );
      if (npTarget < this._group.length) {
        this._group.sort((a, b) => (this._toMax ? b.fitness - a.fitness : a.fitness - b.fitness));
        this._group.length = npTarget;
        const shrunkArchive = Math.round(this._archiveRate * npTarget);
        while (this._archive.length > shrunkArchive) {
          const remIdx = this._rng.nextInt(0, this._archive.length);
          this._archive.splice(remIdx, 1);
        }
      }
    }
  }
}

const lshadePlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new Lshade(problem);
    return {
      run: (params = {}) => instance.run(params as LshadeOptions),
      runYielded: (params = {}) => instance.runYielded(params as LshadeOptions),
    };
  },
};

export default lshadePlugin;
