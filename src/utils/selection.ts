import { SeededRandom } from "./random";

export interface FitnessItem {
  fitness: number;
}

export function isBetterFitness(a: number, b: number, toMax: boolean): boolean {
  return toMax ? a > b : a < b;
}

export function bestIndex<T extends FitnessItem>(items: T[], toMax: boolean): number {
  let idx = 0;
  for (let i = 1; i < items.length; i++) {
    if (isBetterFitness(items[i].fitness, items[idx].fitness, toMax)) {
      idx = i;
    }
  }
  return idx;
}

export function worstIndex<T extends FitnessItem>(items: T[], toMax: boolean): number {
  let idx = 0;
  for (let i = 1; i < items.length; i++) {
    if (isBetterFitness(items[idx].fitness, items[i].fitness, toMax)) {
      idx = i;
    }
  }
  return idx;
}

export function tournamentSelect<T extends FitnessItem>(
  rng: SeededRandom,
  pop: T[],
  size: number,
  toMax: boolean
): T {
  const k = Math.max(1, Math.min(size, pop.length));
  let best = pop[rng.nextInt(0, pop.length)];
  for (let i = 1; i < k; i++) {
    const candidate = pop[rng.nextInt(0, pop.length)];
    if (isBetterFitness(candidate.fitness, best.fitness, toMax)) {
      best = candidate;
    }
  }
  return best;
}

export function rankSelect<T extends FitnessItem>(
  rng: SeededRandom,
  pop: T[],
  toMax: boolean
): T {
  const n = pop.length;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) =>
    toMax ? pop[a].fitness - pop[b].fitness : pop[b].fitness - pop[a].fitness
  );
  // Rank 1 (worst) .. n (best)
  const totalRank = (n * (n + 1)) / 2;
  let r = rng.next() * totalRank;
  for (let rank = 1; rank <= n; rank++) {
    r -= rank;
    if (r <= 0) return pop[order[rank - 1]];
  }
  return pop[order[n - 1]];
}

/** Stochastic universal sampling over fitness ranks (1 = worst .. N = best). */
export function susSelect(
  rng: SeededRandom,
  fitnesses: number[],
  toMax: boolean,
  count: number = fitnesses.length
): number[] {
  const n = fitnesses.length;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) =>
    toMax ? fitnesses[a] - fitnesses[b] : fitnesses[b] - fitnesses[a]
  );
  const totalRank = (n * (n + 1)) / 2;
  const step = totalRank / count;
  const start = rng.next() * step;
  const selected: number[] = [];
  let cumulative = 0;
  let rankIdx = 0;
  for (let i = 0; i < count; i++) {
    const pointer = start + i * step;
    while (rankIdx < n - 1 && cumulative + (rankIdx + 1) < pointer) {
      cumulative += rankIdx + 1;
      rankIdx++;
    }
    selected.push(order[rankIdx]);
  }
  return selected;
}

export function truncate<T extends FitnessItem>(
  solutions: T[],
  count: number,
  toMax: boolean
): T[] {
  return [...solutions]
    .sort((a, b) => (toMax ? b.fitness - a.fitness : a.fitness - b.fitness))
    .slice(0, Math.max(0, Math.min(count, solutions.length)));
}
