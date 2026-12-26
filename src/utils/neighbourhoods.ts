import { SeededRandom } from "./random";

/** Ring topology: l neighbours on each side of index `i` (mod N), excluding `i`. */
export function ringNeighbours(i: number, N: number, l: number): number[] {
  if (N <= 1) return [];
  const radius = Math.max(1, Math.min(l, Math.floor((N - 1) / 2)));
  const set = new Set<number>();
  for (let d = 1; d <= radius; d++) {
    set.add((i - d + N) % N);
    set.add((i + d) % N);
  }
  return Array.from(set);
}

/** Random topology: `k` distinct random neighbours of `i` in [0, N). */
export function randomNeighbours(rng: SeededRandom, i: number, N: number, k: number): number[] {
  if (N <= 1) return [];
  const count = Math.max(1, Math.min(k, N - 1));
  return rng.pickDistinct(count, i, N);
}

/** Von Neumann 2D torus grid neighbours (up, down, left, right) on a ceil(sqrt(N)) grid. */
export function gridNeighbours(i: number, N: number, _k?: number): number[] {
  if (N <= 1) return [];
  const cols = Math.ceil(Math.sqrt(N));
  const rows = Math.ceil(N / cols);
  const r = Math.floor(i / cols);
  const c = i % cols;

  const candidates = [
    ((r - 1 + rows) % rows) * cols + c,
    ((r + 1) % rows) * cols + c,
    r * cols + ((c - 1 + cols) % cols),
    r * cols + ((c + 1) % cols),
  ];

  const out = new Set<number>();
  for (const idx of candidates) {
    const wrapped = idx % N;
    if (wrapped !== i) out.add(wrapped);
  }
  return Array.from(out);
}
