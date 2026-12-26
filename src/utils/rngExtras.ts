import { SeededRandom } from "./random";

export function nextCauchy(rng: SeededRandom, x0: number = 0, gamma: number = 1): number {
  return rng.nextCauchy(x0, gamma);
}

export function nextExponential(rng: SeededRandom, lambda: number = 1): number {
  return rng.nextExponential(lambda);
}

export function nextIntInclusive(rng: SeededRandom, min: number, max: number): number {
  return rng.nextIntInclusive(min, max);
}

export function pickDistinct(
  rng: SeededRandom,
  count: number,
  exclude: number | number[],
  poolSize: number
): number[] {
  return rng.pickDistinct(count, exclude, poolSize);
}
