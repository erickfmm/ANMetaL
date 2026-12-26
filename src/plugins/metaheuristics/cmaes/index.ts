import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";
import { matTransposeVec, symmetricEigenDecomposition } from "../../../utils/linalg";

const VALID_COV = new Set(["auto", "full", "diagonal"]);
const VALID_BOUND = new Set(["penalty", "clamp"]);

export interface CMAESOptions extends CanonicalOptions {
  sigma?: number;
  mu?: number;
  covariance?: string;
  boundaryHandling?: string;
  penaltyWeight?: number;
}

export class CMAES extends CanonicalMetaheuristic<CMAESOptions> {
  protected _lambda: number = 4;
  protected _mu: number = 2;
  protected _weights: number[] = [];
  protected _muEff: number = 1;
  protected _cSigma: number = 0.5;
  protected _dSigma: number = 1;
  protected _cC: number = 0.5;
  protected _c1: number = 0.1;
  protected _cMu: number = 0.1;
  protected _chiN: number = 1;
  protected _diagonal: boolean = false;
  protected _boundaryHandling: string = "penalty";
  protected _penaltyWeight: number = 1000;
  protected _sigmaInit: number = 0.5;

  protected _mean: number[] = [];
  protected _sigma: number = 1;
  protected _pSigma: number[] = [];
  protected _pC: number[] = [];
  protected _C: number[][] = [];
  protected _B: number[][] = [];
  protected _D: number[] = [];
  protected _diagC: number[] = [];
  protected _gen: number = 0;
  protected _eigenInterval: number = 1;

  protected setup(opts: CMAESOptions): void {
    const n = this._ndims;
    const covMode = String(opts.covariance ?? "auto");
    if (!VALID_COV.has(covMode)) {
      throw new Error(`Unknown CMA-ES covariance mode "${covMode}". Expected auto, full or diagonal.`);
    }
    const boundMode = String(opts.boundaryHandling ?? "penalty");
    if (!VALID_BOUND.has(boundMode)) {
      throw new Error(`Unknown CMA-ES boundaryHandling "${boundMode}". Expected penalty or clamp.`);
    }
    this._diagonal = covMode === "diagonal" || (covMode === "auto" && n > 50);
    this._boundaryHandling = boundMode;
    this._penaltyWeight = Number(opts.penaltyWeight ?? 1000);
    this._sigmaInit = Number(opts.sigma ?? 0.5);

    const rawPop = Number(opts.population ?? 0);
    this._lambda = rawPop > 0 ? Math.max(2, Math.floor(rawPop)) : 4 + Math.floor(3 * Math.log(Math.max(2, n)));
    this._population = this._lambda;

    const rawMu = Number(opts.mu ?? 0);
    this._mu = rawMu > 0 ? Math.floor(rawMu) : Math.floor(this._lambda / 2);
    if (this._mu < 1 || this._mu > this._lambda) {
      throw new Error(`CMA-ES mu must be in [1, lambda=${this._lambda}] (got ${this._mu})`);
    }

    // Recombination weights
    const rawW: number[] = [];
    let sumW = 0;
    for (let i = 1; i <= this._mu; i++) {
      const w = Math.log(this._mu + 0.5) - Math.log(i);
      rawW.push(w);
      sumW += w;
    }
    this._weights = rawW.map((w) => w / sumW);
    const sumW2 = this._weights.reduce((acc, w) => acc + w * w, 0);
    this._muEff = 1 / sumW2;

    // Strategy constants (Hansen 2016 tutorial)
    this._cSigma = (this._muEff + 2) / (n + this._muEff + 5);
    this._dSigma =
      1 + 2 * Math.max(0, Math.sqrt((this._muEff - 1) / (n + 1)) - 1) + this._cSigma;
    this._cC = (4 + this._muEff / n) / (n + 4 + (2 * this._muEff) / n);
    this._c1 = 2 / (Math.pow(n + 1.3, 2) + this._muEff);
    this._cMu = Math.min(
      1 - this._c1,
      (2 * (this._muEff - 2 + 1 / this._muEff)) / (Math.pow(n + 2, 2) + this._muEff)
    );
    this._chiN = Math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n));

    this._eigenInterval =
      n <= 30 ? 1 : Math.max(1, Math.floor(1 / (10 * n * (this._c1 + this._cMu))));
  }

  protected resetDistribution(center?: number[]): void {
    const n = this._ndims;
    this._mean = center ? [...center] : this.randomPoint();
    this._sigma = Math.max(1e-8, this._sigmaInit * this._width);
    this._pSigma = new Array(n).fill(0);
    this._pC = new Array(n).fill(0);
    this._D = new Array(n).fill(1);
    this._gen = 0;
    if (this._diagonal) {
      this._diagC = new Array(n).fill(1);
      this._C = [];
      this._B = [];
    } else {
      this._C = Array.from({ length: n }, (_, i) =>
        Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))
      );
      this._B = Array.from({ length: n }, (_, i) =>
        Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))
      );
      this._diagC = [];
    }
  }

  initializePopulation(populationSize: number): void {
    super.initializePopulation(populationSize);
    const n = this._ndims;
    const mean = new Array<number>(n).fill(0);
    for (const sol of this._group) {
      for (let j = 0; j < n; j++) mean[j] += sol.point[j];
    }
    for (let j = 0; j < n; j++) mean[j] /= this._group.length;
    this.resetDistribution(mean);
  }

  protected iterate(): void {
    const n = this._ndims;
    const lambda = this._lambda;
    this._gen++;

    interface Sample {
      raw: number[];
      clamped: number[];
      trueFitness: number;
      rankFitness: number;
    }

    const samples: Sample[] = [];
    for (let k = 0; k < lambda; k++) {
      if (this.budgetExhausted()) break;
      const z = this._rng.normalArray(n, 0, 1);
      const x = new Array<number>(n);

      if (this._diagonal) {
        for (let j = 0; j < n; j++) {
          x[j] = this._mean[j] + this._sigma * this._D[j] * z[j];
        }
      } else {
        const dz = new Array<number>(n);
        for (let j = 0; j < n; j++) dz[j] = this._D[j] * z[j];
        for (let i = 0; i < n; i++) {
          let sum = 0;
          const row = this._B[i];
          for (let j = 0; j < n; j++) sum += row[j] * dz[j];
          x[i] = this._mean[i] + this._sigma * sum;
        }
      }

      const clamped = clampPoint(x, this._min, this._max);
      const trueFit = this.evaluate(clamped);
      let rankFit = trueFit;
      if (this._boundaryHandling === "penalty" && Number.isFinite(trueFit)) {
        let sqDist = 0;
        for (let j = 0; j < n; j++) {
          const diff = x[j] - clamped[j];
          sqDist += diff * diff;
        }
        const pen = this._penaltyWeight * sqDist;
        rankFit = this._toMax ? trueFit - pen : trueFit + pen;
      }

      samples.push({ raw: x, clamped, trueFitness: trueFit, rankFitness: rankFit });
    }

    if (samples.length === 0) return;

    // Update current frame population (feasible clamped points)
    this._group = samples.map((s) => new SolutionBasic(s.clamped, s.trueFitness));

    if (samples.length < this._mu) return;

    // Sort by rankFitness
    samples.sort((a, b) =>
      this._toMax ? b.rankFitness - a.rankFitness : a.rankFitness - b.rankFitness
    );

    // Recombine top mu into new mean
    const mOld = [...this._mean];
    const mNew = new Array<number>(n).fill(0);
    for (let i = 0; i < this._mu; i++) {
      const wi = this._weights[i];
      const xi = this._boundaryHandling === "clamp" ? samples[i].clamped : samples[i].raw;
      for (let j = 0; j < n; j++) mNew[j] += wi * xi[j];
    }
    this._mean = mNew;

    const invSigma = 1 / Math.max(this._sigma, 1e-30);
    const yW = new Array<number>(n);
    for (let j = 0; j < n; j++) yW[j] = (mNew[j] - mOld[j]) * invSigma;

    // C^{-1/2} * yW
    const invSqrtCyW = new Array<number>(n);
    if (this._diagonal) {
      for (let j = 0; j < n; j++) {
        invSqrtCyW[j] = yW[j] / Math.max(this._D[j], 1e-10);
      }
    } else {
      const btYw = matTransposeVec(this._B, yW);
      const scaled = new Array<number>(n);
      for (let j = 0; j < n; j++) scaled[j] = btYw[j] / Math.max(this._D[j], 1e-10);
      for (let i = 0; i < n; i++) {
        let sum = 0;
        const row = this._B[i];
        for (let j = 0; j < n; j++) sum += row[j] * scaled[j];
        invSqrtCyW[i] = sum;
      }
    }

    // Update evolution path p_sigma
    const cSigCoef = Math.sqrt(this._cSigma * (2 - this._cSigma) * this._muEff);
    let normPSigmaSq = 0;
    for (let j = 0; j < n; j++) {
      this._pSigma[j] = (1 - this._cSigma) * this._pSigma[j] + cSigCoef * invSqrtCyW[j];
      normPSigmaSq += this._pSigma[j] * this._pSigma[j];
    }
    const normPSigma = Math.sqrt(normPSigmaSq);

    const hSigmaDenom = Math.sqrt(1 - Math.pow(1 - this._cSigma, 2 * this._gen));
    const hSigma = normPSigma / Math.max(hSigmaDenom, 1e-15) < (1.4 + 2 / (n + 1)) * this._chiN ? 1 : 0;

    // Update evolution path p_c
    const cCCoef = hSigma * Math.sqrt(this._cC * (2 - this._cC) * this._muEff);
    for (let j = 0; j < n; j++) {
      this._pC[j] = (1 - this._cC) * this._pC[j] + cCCoef * yW[j];
    }

    // Update covariance matrix C
    const deltaHSigma = (1 - hSigma) * this._cC * (2 - this._cC);
    const keepCoef = 1 - this._c1 - this._cMu + this._c1 * deltaHSigma;

    if (this._diagonal) {
      for (let j = 0; j < n; j++) {
        let rankMu = 0;
        for (let i = 0; i < this._mu; i++) {
          const xi = this._boundaryHandling === "clamp" ? samples[i].clamped : samples[i].raw;
          const yij = (xi[j] - mOld[j]) * invSigma;
          rankMu += this._weights[i] * yij * yij;
        }
        const cj = keepCoef * this._diagC[j] + this._c1 * this._pC[j] * this._pC[j] + this._cMu * rankMu;
        this._diagC[j] = Math.max(1e-20, Math.min(1e20, cj));
        this._D[j] = Math.sqrt(this._diagC[j]);
      }
    } else {
      const ys: number[][] = [];
      for (let i = 0; i < this._mu; i++) {
        const xi = this._boundaryHandling === "clamp" ? samples[i].clamped : samples[i].raw;
        ys.push(xi.map((v, j) => (v - mOld[j]) * invSigma));
      }
      for (let r = 0; r < n; r++) {
        for (let c = r; c < n; c++) {
          let rankMu = 0;
          for (let i = 0; i < this._mu; i++) {
            rankMu += this._weights[i] * ys[i][r] * ys[i][c];
          }
          const val = keepCoef * this._C[r][c] + this._c1 * this._pC[r] * this._pC[c] + this._cMu * rankMu;
          this._C[r][c] = val;
          this._C[c][r] = val;
        }
      }

      if (this._gen % this._eigenInterval === 0) {
        const { eigenvalues, eigenvectors } = symmetricEigenDecomposition(this._C);
        this._B = eigenvectors;
        this._D = eigenvalues.map((ev) => Math.sqrt(Math.max(1e-20, ev)));
      }
    }

    // Cumulative step-size adaptation
    const expArg = Math.max(-5, Math.min(5, (this._cSigma / this._dSigma) * (normPSigma / this._chiN - 1)));
    this._sigma = Math.max(1e-15, Math.min(this._width * 10, this._sigma * Math.exp(expArg)));
  }
}

const cmaesPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new CMAES(problem);
    return {
      run: (params = {}) => instance.run(params as CMAESOptions),
      runYielded: (params = {}) => instance.runYielded(params as CMAESOptions),
    };
  },
};

export default cmaesPlugin;
