import { SeededRandom } from "./random";

export interface EigenDecomposition {
  eigenvalues: number[];
  eigenvectors: number[][]; // columns are eigenvectors: eigenvectors[row][col]
}

/**
 * Cyclic Jacobi eigendecomposition for real symmetric matrices.
 * Returns eigenvalues and orthonormal eigenvectors (columns of `eigenvectors`).
 */
export function symmetricEigenDecomposition(
  A: number[][],
  maxSweeps: number = 50,
  tol: number = 1e-12
): EigenDecomposition {
  const n = A.length;
  if (n === 0) return { eigenvalues: [], eigenvectors: [] };

  // Symmetrize copy
  const M: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => 0.5 * (A[i][j] + A[j][i]))
  );
  // Identity matrix for eigenvectors
  const V: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))
  );

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let offNorm = 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        offNorm += M[p][q] * M[p][q];
      }
    }
    if (Math.sqrt(2 * offNorm) <= tol) break;

    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = M[p][q];
        if (Math.abs(apq) <= tol * 1e-3) continue;

        const app = M[p][p];
        const aqq = M[q][q];
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        M[p][p] = app - t * apq;
        M[q][q] = aqq + t * apq;
        M[p][q] = 0;
        M[q][p] = 0;

        for (let r = 0; r < n; r++) {
          if (r === p || r === q) continue;
          const mrp = M[r][p];
          const mrq = M[r][q];
          const newRp = c * mrp - s * mrq;
          const newRq = s * mrp + c * mrq;
          M[r][p] = newRp;
          M[p][r] = newRp;
          M[r][q] = newRq;
          M[q][r] = newRq;
        }

        for (let r = 0; r < n; r++) {
          const vrp = V[r][p];
          const vrq = V[r][q];
          V[r][p] = c * vrp - s * vrq;
          V[r][q] = s * vrp + c * vrq;
        }
      }
    }
  }

  const eigenvalues = Array.from({ length: n }, (_, i) => M[i][i]);
  return { eigenvalues, eigenvectors: V };
}

/**
 * Cholesky decomposition L such that A = L * L^T for symmetric positive-definite A.
 * Adds small jitter to diagonal if numerically needed.
 */
export function cholesky(A: number[][], jitter: number = 1e-12): number[][] {
  const n = A.length;
  const L: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = 0;
      for (let k = 0; k < j; k++) {
        sum += L[i][k] * L[j][k];
      }
      if (i === j) {
        const diag = A[i][i] - sum;
        L[i][j] = Math.sqrt(Math.max(diag, jitter));
      } else {
        L[i][j] = (A[i][j] - sum) / L[j][j];
      }
    }
  }
  return L;
}

export function matVec(A: number[][], v: number[]): number[] {
  const rows = A.length;
  const out = new Array<number>(rows);
  for (let i = 0; i < rows; i++) {
    const row = A[i];
    let sum = 0;
    for (let j = 0; j < v.length; j++) {
      sum += row[j] * v[j];
    }
    out[i] = sum;
  }
  return out;
}

export function matTransposeVec(A: number[][], v: number[]): number[] {
  const rows = A.length;
  const cols = rows > 0 ? A[0].length : 0;
  const out = new Array<number>(cols).fill(0);
  for (let i = 0; i < rows; i++) {
    const row = A[i];
    const vi = v[i];
    for (let j = 0; j < cols; j++) {
      out[j] += row[j] * vi;
    }
  }
  return out;
}

export function sampleMultivariateNormal(
  rng: SeededRandom,
  mean: number[],
  chol: number[][]
): number[] {
  const n = mean.length;
  const z = rng.normalArray(n, 0, 1);
  const step = matVec(chol, z);
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    out[i] = mean[i] + step[i];
  }
  return out;
}

export function outer(a: number[], b: number[]): number[][] {
  const m = a.length;
  const n = b.length;
  const out: number[][] = new Array(m);
  for (let i = 0; i < m; i++) {
    const row = new Array<number>(n);
    const ai = a[i];
    for (let j = 0; j < n; j++) {
      row[j] = ai * b[j];
    }
    out[i] = row;
  }
  return out;
}

export function addScaled(A: number[][], B: number[][], s: number): number[][] {
  const m = A.length;
  const out: number[][] = new Array(m);
  for (let i = 0; i < m; i++) {
    const n = A[i].length;
    const row = new Array<number>(n);
    for (let j = 0; j < n; j++) {
      row[j] = A[i][j] + s * B[i][j];
    }
    out[i] = row;
  }
  return out;
}

/**
 * Generates an orthogonal rotation matrix of size n x n via Gram-Schmidt on a Gaussian matrix.
 */
export function randomRotationMatrix(rng: SeededRandom, n: number): number[][] {
  const Q: number[][] = Array.from({ length: n }, () => rng.normalArray(n, 0, 1));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < i; j++) {
      let dot = 0;
      for (let k = 0; k < n; k++) dot += Q[i][k] * Q[j][k];
      for (let k = 0; k < n; k++) Q[i][k] -= dot * Q[j][k];
    }
    let norm = 0;
    for (let k = 0; k < n; k++) norm += Q[i][k] * Q[i][k];
    norm = Math.sqrt(norm) || 1;
    for (let k = 0; k < n; k++) Q[i][k] /= norm;
  }
  return Q;
}
