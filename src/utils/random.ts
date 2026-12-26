export class SeededRandom {
  private state: number;

  constructor(seed: number) {
    this.state = seed;
  }

  /** Uniform float in [0, 1). */
  next(): number {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Uniform integer in half-open interval [min, max). */
  nextInt(min: number, max: number): number {
    return Math.floor(this.next() * (max - min)) + min;
  }

  /** Uniform integer in closed interval [min, max]. */
  nextIntInclusive(min: number, max: number): number {
    return Math.floor(this.next() * (max - min + 1)) + min;
  }

  /** Uniform float in half-open interval [min, max). */
  nextFloat(min: number = 0, max: number = 1): number {
    return this.next() * (max - min) + min;
  }

  /** Cauchy(x0, gamma) sample via inverse CDF. */
  nextCauchy(x0: number = 0, gamma: number = 1): number {
    let u = this.next();
    while (u <= 1e-12 || u >= 1 - 1e-12) {
      u = this.next();
    }
    return x0 + gamma * Math.tan(Math.PI * (u - 0.5));
  }

  /** Exponential(lambda) sample with mean 1 / lambda. */
  nextExponential(lambda: number = 1): number {
    let u = this.next();
    while (u <= 1e-15) {
      u = this.next();
    }
    return -Math.log(u) / lambda;
  }

  /** Pick `count` distinct indices in [0, poolSize) excluding `exclude`. */
  pickDistinct(count: number, exclude: number | number[], poolSize: number): number[] {
    const excluded = new Set(Array.isArray(exclude) ? exclude : [exclude]);
    const availableCount = poolSize - excluded.size;
    if (count > availableCount) {
      throw new Error(
        `Cannot pick ${count} distinct indices from pool of size ${poolSize} excluding ${excluded.size}`
      );
    }
    const picked: number[] = [];
    if (count * 3 < poolSize) {
      while (picked.length < count) {
        const idx = this.nextInt(0, poolSize);
        if (!excluded.has(idx)) {
          excluded.add(idx);
          picked.push(idx);
        }
      }
      return picked;
    }
    const pool: number[] = [];
    for (let i = 0; i < poolSize; i++) {
      if (!excluded.has(i)) pool.push(i);
    }
    for (let i = 0; i < count; i++) {
      const j = i + this.nextInt(0, pool.length - i);
      const tmp = pool[i];
      pool[i] = pool[j];
      pool[j] = tmp;
      picked.push(pool[i]);
    }
    return picked;
  }

  shuffle<T>(array: T[]): T[] {
    for (let i = array.length - 1; i > 0; i--) {
      const j = Math.floor(this.next() * (i + 1));
      const tmp = array[i];
      array[i] = array[j];
      array[j] = tmp;
    }
    return array;
  }

  choice<T>(array: T[]): T {
    return array[Math.floor(this.next() * array.length)];
  }

  randomArray(length: number, min: number = 0, max: number = 1): number[] {
    const result: number[] = new Array(length);
    for (let i = 0; i < length; i++) {
      result[i] = this.nextFloat(min, max);
    }
    return result;
  }

  normal(mean: number = 0, std: number = 1): number {
    const u1 = this.next() || 1e-15;
    const u2 = this.next();
    const z0 = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    return z0 * std + mean;
  }

  normalArray(length: number, mean: number = 0, std: number = 1): number[] {
    const result: number[] = new Array(length);
    for (let i = 0; i < length; i++) {
      result[i] = this.normal(mean, std);
    }
    return result;
  }

  choiceWeighted(probabilities: number[]): number {
    const r = this.next();
    let cumulative = 0;
    for (let i = 0; i < probabilities.length; i++) {
      cumulative += probabilities[i];
      if (r <= cumulative) return i;
    }
    return probabilities.length - 1;
  }
}
