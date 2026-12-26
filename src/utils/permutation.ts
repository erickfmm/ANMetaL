import type { NormalizedMetaheuristicProblem } from "../core/types";
import { SeededRandom } from "./random";

export function isPermutationProblem(problem: NormalizedMetaheuristicProblem): boolean {
  if (problem.representation !== undefined) {
    return problem.representation === "permutation";
  }
  const c = problem.categorics;
  if (!c || c.length === 0 || c.length !== problem.ndims) return false;
  const first = c[0];
  if (first.length !== problem.ndims) return false;
  const key = [...first].map(String).sort().join("\u0000");
  return c.every(
    (set) => set.length === first.length && [...set].map(String).sort().join("\u0000") === key
  );
}

export function isBinaryProblem(problem: NormalizedMetaheuristicProblem): boolean {
  if (problem.representation === "binary") return true;
  const c = problem.categorics;
  if (!c || c.length === 0 || c.length !== problem.ndims) return false;
  return c.every((set) => set.length === 2);
}

/**
 * Turns any vector `x` into a valid permutation of `alphabet` (default `0..x.length-1`).
 */
export function repairPermutation<T = number>(x: T[], alphabet?: T[]): T[] {
  const n = x.length;
  const base: T[] =
    alphabet ?? (Array.from({ length: n }, (_, i) => i) as unknown as T[]);
  const allowed = new Set<T>(base);
  const seen = new Set<T>();
  const out = [...x];
  const dupPositions: number[] = [];

  for (let i = 0; i < n; i++) {
    const gene = out[i];
    if (!allowed.has(gene) || seen.has(gene)) {
      dupPositions.push(i);
    } else {
      seen.add(gene);
    }
  }
  const missing: T[] = [];
  for (const val of base) {
    if (!seen.has(val)) missing.push(val);
  }
  for (let k = 0; k < dupPositions.length && k < missing.length; k++) {
    out[dupPositions[k]] = missing[k];
  }
  return out;
}

/** Random-key decoding (Bean 1994): returns indices sorted by ascending key value. */
export function argsortPermutation(x: number[]): number[] {
  return Array.from({ length: x.length }, (_, i) => i).sort((a, b) =>
    x[a] !== x[b] ? x[a] - x[b] : a - b
  );
}

function twoCutPoints(rng: SeededRandom, n: number): [number, number] {
  if (n <= 1) return [0, 0];
  let c1 = rng.nextInt(0, n);
  let c2 = rng.nextInt(0, n);
  if (c1 > c2) {
    const tmp = c1;
    c1 = c2;
    c2 = tmp;
  }
  return [c1, c2];
}

function oxSingle<T>(a: T[], b: T[], cut1: number, cut2: number): T[] {
  const n = a.length;
  const child = new Array<T>(n);
  const inSegment = new Set<T>();
  for (let i = cut1; i <= cut2; i++) {
    child[i] = a[i];
    inSegment.add(a[i]);
  }
  let writeIdx = (cut2 + 1) % n;
  for (let offset = 1; offset <= n; offset++) {
    const gene = b[(cut2 + offset) % n];
    if (!inSegment.has(gene)) {
      child[writeIdx] = gene;
      writeIdx = (writeIdx + 1) % n;
    }
  }
  return child;
}

/** Order Crossover (OX). */
export function oxCrossover<T>(rng: SeededRandom, p1: T[], p2: T[]): [T[], T[]] {
  const n = p1.length;
  if (n <= 2) return [[...p1], [...p2]];
  const [c1, c2] = twoCutPoints(rng, n);
  return [oxSingle(p1, p2, c1, c2), oxSingle(p2, p1, c1, c2)];
}

function pmxSingle<T>(a: T[], b: T[], cut1: number, cut2: number): T[] {
  const n = a.length;
  const child = new Array<T | undefined>(n).fill(undefined);
  const posInB = new Map<T, number>();
  for (let i = 0; i < n; i++) posInB.set(b[i], i);

  const inChild = new Set<T>();
  for (let i = cut1; i <= cut2; i++) {
    child[i] = a[i];
    inChild.add(a[i]);
  }
  for (let i = cut1; i <= cut2; i++) {
    const gene = b[i];
    if (inChild.has(gene)) continue;
    let pos = i;
    let guard = 0;
    while (pos >= cut1 && pos <= cut2 && guard < n) {
      const mapped = a[pos];
      pos = posInB.get(mapped)!;
      guard++;
    }
    if (child[pos] === undefined) {
      child[pos] = gene;
      inChild.add(gene);
    }
  }
  for (let i = 0; i < n; i++) {
    if (child[i] === undefined) {
      child[i] = b[i];
    }
  }
  return child as T[];
}

/** Partially Mapped Crossover (PMX). */
export function pmxCrossover<T>(rng: SeededRandom, p1: T[], p2: T[]): [T[], T[]] {
  const n = p1.length;
  if (n <= 2) return [[...p1], [...p2]];
  const [c1, c2] = twoCutPoints(rng, n);
  return [pmxSingle(p1, p2, c1, c2), pmxSingle(p2, p1, c1, c2)];
}

/** Cycle Crossover (CX). */
export function cxCrossover<T>(_rng: SeededRandom, p1: T[], p2: T[]): [T[], T[]] {
  const n = p1.length;
  const c1 = new Array<T>(n);
  const c2 = new Array<T>(n);
  const visited = new Array<boolean>(n).fill(false);
  const posInP1 = new Map<T, number>();
  for (let i = 0; i < n; i++) posInP1.set(p1[i], i);

  let cycleIdx = 0;
  for (let start = 0; start < n; start++) {
    if (visited[start]) continue;
    let idx = start;
    while (!visited[idx]) {
      visited[idx] = true;
      if (cycleIdx % 2 === 0) {
        c1[idx] = p1[idx];
        c2[idx] = p2[idx];
      } else {
        c1[idx] = p2[idx];
        c2[idx] = p1[idx];
      }
      idx = posInP1.get(p2[idx])!;
    }
    cycleIdx++;
  }
  return [c1, c2];
}

function erxSingle<T>(rng: SeededRandom, p1: T[], p2: T[]): T[] {
  const n = p1.length;
  const adj = new Map<T, Set<T>>();
  const addEdges = (tour: T[]) => {
    for (let i = 0; i < n; i++) {
      const curr = tour[i];
      if (!adj.has(curr)) adj.set(curr, new Set());
      adj.get(curr)!.add(tour[(i - 1 + n) % n]);
      adj.get(curr)!.add(tour[(i + 1) % n]);
    }
  };
  addEdges(p1);
  addEdges(p2);

  const remaining = new Set<T>(p1);
  let current = rng.next() < 0.5 ? p1[0] : p2[0];
  const child: T[] = [];

  while (child.length < n) {
    child.push(current);
    remaining.delete(current);
    for (const s of adj.values()) s.delete(current);
    if (remaining.size === 0) break;

    const neighbors = Array.from(adj.get(current) ?? []);
    if (neighbors.length > 0) {
      let minDeg = Infinity;
      let best: T[] = [];
      for (const nb of neighbors) {
        const deg = adj.get(nb)?.size ?? 0;
        if (deg < minDeg) {
          minDeg = deg;
          best = [nb];
        } else if (deg === minDeg) {
          best.push(nb);
        }
      }
      current = best[rng.nextInt(0, best.length)];
    } else {
      const remArr = Array.from(remaining);
      current = remArr[rng.nextInt(0, remArr.length)];
    }
  }
  return child;
}

/** Edge Recombination Crossover (ERX). */
export function erxCrossover<T>(rng: SeededRandom, p1: T[], p2: T[]): [T[], T[]] {
  if (p1.length <= 2) return [[...p1], [...p2]];
  return [erxSingle(rng, p1, p2), erxSingle(rng, p2, p1)];
}

export function swapMutation<T>(rng: SeededRandom, x: T[]): T[] {
  const out = [...x];
  const n = out.length;
  if (n < 2) return out;
  const i = rng.nextInt(0, n);
  let j = rng.nextInt(0, n - 1);
  if (j >= i) j++;
  const tmp = out[i];
  out[i] = out[j];
  out[j] = tmp;
  return out;
}

export function insertMutation<T>(rng: SeededRandom, x: T[]): T[] {
  const out = [...x];
  const n = out.length;
  if (n < 2) return out;
  const from = rng.nextInt(0, n);
  let to = rng.nextInt(0, n - 1);
  if (to >= from) to++;
  const [gene] = out.splice(from, 1);
  out.splice(to, 0, gene);
  return out;
}

export function inversionMutation<T>(rng: SeededRandom, x: T[]): T[] {
  const out = [...x];
  const n = out.length;
  if (n < 2) return out;
  let i = rng.nextInt(0, n);
  let j = rng.nextInt(0, n);
  if (i > j) {
    const tmp = i;
    i = j;
    j = tmp;
  }
  if (i === j) {
    j = (i + 1) % n;
    if (i > j) {
      const tmp = i;
      i = j;
      j = tmp;
    }
  }
  while (i < j) {
    const tmp = out[i];
    out[i] = out[j];
    out[j] = tmp;
    i++;
    j--;
  }
  return out;
}

export function scrambleMutation<T>(rng: SeededRandom, x: T[]): T[] {
  const out = [...x];
  const n = out.length;
  if (n < 2) return out;
  const [c1, c2] = twoCutPoints(rng, n);
  const sub = out.slice(c1, c2 + 1);
  rng.shuffle(sub);
  for (let i = c1; i <= c2; i++) {
    out[i] = sub[i - c1];
  }
  return out;
}

/**
 * Single 2-opt local improvement pass on a closed tour given a symmetric distance matrix.
 */
export function twoOptPass(order: number[], distances: number[][]): number[] {
  const tour = [...order];
  const n = tour.length;
  if (n < 4) return tour;

  let improved = true;
  while (improved) {
    improved = false;
    for (let i = 0; i < n - 1; i++) {
      const a = tour[i];
      const b = tour[(i + 1) % n];
      for (let j = i + 2; j < n; j++) {
        if (i === 0 && j === n - 1) continue;
        const c = tour[j];
        const d = tour[(j + 1) % n];
        const before = distances[a][b] + distances[c][d];
        const after = distances[a][c] + distances[b][d];
        if (after + 1e-12 < before) {
          let l = i + 1;
          let r = j;
          while (l < r) {
            const tmp = tour[l];
            tour[l] = tour[r];
            tour[r] = tmp;
            l++;
            r--;
          }
          improved = true;
        }
      }
    }
  }
  return tour;
}
