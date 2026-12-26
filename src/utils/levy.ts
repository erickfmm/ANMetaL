import { SeededRandom } from "./random";

/** Lanczos approximation of ln(Gamma(z)). */
export function gammaLn(z: number): number {
  const g = 7;
  const c = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - gammaLn(1 - z);
  }
  z -= 1;
  let x = c[0];
  for (let i = 1; i < g + 2; i++) {
    x += c[i] / (z + i);
  }
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

/**
 * Mantegna's algorithm (1994) for symmetric Lévy-stable step generation.
 */
export function levySigma(beta: number = 1.5): number {
  const logNum = gammaLn(1 + beta) + Math.log(Math.sin((Math.PI * beta) / 2));
  const logDen = gammaLn((1 + beta) / 2) + Math.log(beta) + ((beta - 1) / 2) * Math.log(2);
  return Math.exp((logNum - logDen) / beta);
}

export function levyStep(rng: SeededRandom, beta: number = 1.5): number {
  const sigma = levySigma(beta);
  const u = rng.normal(0, sigma);
  const v = rng.normal(0, 1);
  return u / Math.pow(Math.max(Math.abs(v), 1e-12), 1 / beta);
}

export function levyFlightArray(
  rng: SeededRandom,
  n: number,
  beta: number = 1.5,
  scale: number = 1
): number[] {
  const sigma = levySigma(beta);
  const u = rng.normalArray(n, 0, sigma);
  const v = rng.normalArray(n, 0, 1);
  const step = new Array<number>(n);
  const invBeta = 1 / beta;
  for (let i = 0; i < n; i++) {
    step[i] = scale * (u[i] / Math.pow(Math.max(Math.abs(v[i]), 1e-12), invBeta));
  }
  return step;
}
