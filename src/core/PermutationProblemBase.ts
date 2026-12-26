import { IProblem } from "./IProblem";
import { repairPermutation } from "../utils/permutation";

/**
 * Base class for permutation-encoded combinatorial gold standards (TSP, QAP, Flow-shop, etc.).
 */
export abstract class PermutationProblemBase extends IProblem {
  readonly n: number;
  readonly alphabet: number[];

  constructor(n: number) {
    super();
    this.n = n;
    this.alphabet = Array.from({ length: n }, (_, i) => i);
  }

  getPossibleCategories(): number[][] {
    return Array.from({ length: this.n }, () => [...this.alphabet]);
  }

  isValid(point: number[]): boolean {
    if (point.length !== this.n) return false;
    const seen = new Set<number>();
    for (let i = 0; i < this.n; i++) {
      const v = point[i];
      if (!Number.isInteger(v) || v < 0 || v >= this.n || seen.has(v)) {
        return false;
      }
      seen.add(v);
    }
    return true;
  }

  repairFunction(point: number[]): number[] {
    return repairPermutation(point, this.alphabet);
  }

  preprocessFunction(point: number[]): number[] {
    return [...point];
  }

  abstract objectiveFunction(point: number[]): number | false;
}
