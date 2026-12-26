import { SeededRandom } from "../utils/random";
import { twoOptPass } from "../utils/permutation";

export interface TSPInstanceData {
  n: number;
  cities: [number, number][];
  distances: number[][];
  twoOptTour: number[];
  twoOptLength: number;
}

export function generateTSPInstance(
  n: number,
  seed: number,
  citiesOpt?: [number, number][],
  distancesOpt?: number[][]
): TSPInstanceData {
  let cities: [number, number][];
  let distances: number[][];

  if (Array.isArray(distancesOpt) && distancesOpt.length > 0) {
    distances = distancesOpt.map((r) => r.map(Number));
    const count = distances.length;
    cities = Array.isArray(citiesOpt) && citiesOpt.length === count
      ? citiesOpt.map((c) => [Number(c[0]), Number(c[1])] as [number, number])
      : Array.from({ length: count }, (_, i) => [
          50 + 40 * Math.cos((2 * Math.PI * i) / count),
          50 + 40 * Math.sin((2 * Math.PI * i) / count),
        ] as [number, number]);
  } else {
    if (Array.isArray(citiesOpt) && citiesOpt.length > 0) {
      cities = citiesOpt.map((c) => [Number(c[0]), Number(c[1])] as [number, number]);
    } else {
      const rng = new SeededRandom(seed);
      cities = Array.from({ length: n }, () => [
        rng.nextFloat(0, 100),
        rng.nextFloat(0, 100),
      ] as [number, number]);
    }
    const count = cities.length;
    distances = Array.from({ length: count }, (_, i) =>
      Array.from({ length: count }, (_, j) => {
        if (i === j) return 0;
        const dx = cities[i][0] - cities[j][0];
        const dy = cities[i][1] - cities[j][1];
        return Math.sqrt(dx * dx + dy * dy);
      })
    );
  }

  const count = distances.length;
  // Nearest-neighbor + 2-opt baseline for tests/reference
  const visited = new Uint8Array(count);
  const nn: number[] = [0];
  visited[0] = 1;
  let curr = 0;
  for (let step = 1; step < count; step++) {
    let bestJ = -1;
    let bestD = Infinity;
    for (let j = 0; j < count; j++) {
      if (!visited[j] && distances[curr][j] < bestD) {
        bestD = distances[curr][j];
        bestJ = j;
      }
    }
    visited[bestJ] = 1;
    nn.push(bestJ);
    curr = bestJ;
  }
  const twoOptTour = twoOptPass(nn, distances);
  const twoOptLength = evalTSPTour(twoOptTour, distances);
  return { n: count, cities, distances, twoOptTour, twoOptLength };
}

export function evalTSPTour(tour: number[], distances: number[][]): number {
  const n = tour.length;
  let total = 0;
  for (let i = 0; i < n; i++) {
    total += distances[tour[i]][tour[(i + 1) % n]];
  }
  return total;
}

export function generateQAPInstance(
  n: number,
  seed: number,
  flowsOpt?: number[][],
  distancesOpt?: number[][]
): { n: number; flows: number[][]; distances: number[][] } {
  const rng = new SeededRandom(seed);
  const flows =
    Array.isArray(flowsOpt) && flowsOpt.length > 0
      ? flowsOpt.map((r) => r.map(Number))
      : Array.from({ length: n }, () => new Array<number>(n).fill(0));
  if (!flowsOpt) {
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const w = rng.next() < 0.6 ? rng.nextIntInclusive(1, 20) : 0;
        flows[i][j] = w;
        flows[j][i] = w;
      }
    }
  }
  const count = flows.length;
  const distances =
    Array.isArray(distancesOpt) && distancesOpt.length === count
      ? distancesOpt.map((r) => r.map(Number))
      : Array.from({ length: count }, () => new Array<number>(count).fill(0));
  if (!distancesOpt || distancesOpt.length !== count) {
    const coords = Array.from({ length: count }, () => [
      rng.nextFloat(0, 50),
      rng.nextFloat(0, 50),
    ]);
    for (let i = 0; i < count; i++) {
      for (let j = i + 1; j < count; j++) {
        const d = Math.hypot(coords[i][0] - coords[j][0], coords[i][1] - coords[j][1]);
        distances[i][j] = d;
        distances[j][i] = d;
      }
    }
  }
  return { n: count, flows, distances };
}

export function evalQAP(perm: number[], flows: number[][], distances: number[][]): number {
  const n = perm.length;
  let total = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (flows[i][j] !== 0) {
        total += flows[i][j] * distances[perm[i]][perm[j]];
      }
    }
  }
  return total;
}

export function generateFlowshopInstance(
  n: number,
  m: number,
  seed: number,
  procOpt?: number[][]
): { n: number; m: number; processingTimes: number[][] } {
  if (Array.isArray(procOpt) && procOpt.length > 0 && Array.isArray(procOpt[0])) {
    const mat = procOpt.map((r) => r.map(Number));
    return { n: mat.length, m: mat[0].length, processingTimes: mat };
  }
  const rng = new SeededRandom(seed);
  const processingTimes = Array.from({ length: n }, () =>
    Array.from({ length: m }, () => rng.nextIntInclusive(1, 20))
  );
  return { n, m, processingTimes };
}

export function evalFlowshopMakespan(order: number[], processingTimes: number[][]): number {
  const n = order.length;
  const m = processingTimes[0].length;
  const completion = new Array<number>(m).fill(0);
  for (let k = 0; k < n; k++) {
    const job = processingTimes[order[k]];
    completion[0] += job[0];
    for (let mach = 1; mach < m; mach++) {
      completion[mach] = Math.max(completion[mach], completion[mach - 1]) + job[mach];
    }
  }
  return completion[m - 1];
}

export function evalNQueens(cols: number[]): number {
  const n = cols.length;
  let conflicts = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (cols[i] === cols[j] || Math.abs(cols[i] - cols[j]) === j - i) {
        conflicts++;
      }
    }
  }
  return conflicts;
}

export function generateRandomGraph(
  n: number,
  p: number,
  seed: number,
  edgesOpt?: [number, number][],
  weightsOpt?: number[]
): { n: number; edges: [number, number][]; edgeWeights: number[] } {
  if (Array.isArray(edgesOpt) && edgesOpt.length > 0) {
    const edges = edgesOpt.map((e) => [Number(e[0]), Number(e[1])] as [number, number]);
    const edgeWeights =
      Array.isArray(weightsOpt) && weightsOpt.length === edges.length
        ? weightsOpt.map(Number)
        : edges.map(() => 1);
    return { n, edges, edgeWeights };
  }
  const rng = new SeededRandom(seed);
  const edges: [number, number][] = [];
  const edgeWeights: number[] = [];
  for (let u = 0; u < n; u++) {
    for (let v = u + 1; v < n; v++) {
      if (rng.next() < p) {
        edges.push([u, v]);
        edgeWeights.push(1);
      }
    }
  }
  // Ensure at least a spanning path if graph is empty
  if (edges.length === 0 && n >= 2) {
    for (let u = 0; u < n - 1; u++) {
      edges.push([u, u + 1]);
      edgeWeights.push(1);
    }
  }
  return { n, edges, edgeWeights };
}

export function evalMaxCut(bits: number[], edges: [number, number][], edgeWeights: number[]): number {
  let cut = 0;
  for (let i = 0; i < edges.length; i++) {
    const [u, v] = edges[i];
    if (bits[u] !== bits[v]) cut += edgeWeights[i];
  }
  return cut;
}

export function evalLABSMerit(seq: number[]): number {
  const n = seq.length;
  let energy = 0;
  for (let k = 1; k < n; k++) {
    let ck = 0;
    for (let i = 0; i < n - k; i++) {
      ck += seq[i] * seq[i + k];
    }
    energy += ck * ck;
  }
  return energy === 0 ? n * n : (n * n) / (2 * energy);
}

export function generateBinPackingSizes(
  n: number,
  capacity: number,
  seed: number,
  sizesOpt?: number[]
): number[] {
  if (Array.isArray(sizesOpt) && sizesOpt.length > 0) {
    return sizesOpt.map(Number);
  }
  const rng = new SeededRandom(seed);
  const maxItem = Math.max(1, Math.floor(capacity * 0.6));
  return Array.from({ length: n }, () => rng.nextIntInclusive(1, maxItem));
}

export function firstFitBins(order: number[], sizes: number[], capacity: number): number {
  const loads: number[] = [];
  for (const idx of order) {
    const sz = sizes[idx];
    let placed = false;
    for (let b = 0; b < loads.length; b++) {
      if (loads[b] + sz <= capacity + 1e-12) {
        loads[b] += sz;
        placed = true;
        break;
      }
    }
    if (!placed) loads.push(sz);
  }
  return loads.length;
}

export function generatePartitionData(
  numDims: number,
  seed: number,
  dataOpt?: number[]
): number[] {
  if (Array.isArray(dataOpt) && dataOpt.length > 0) {
    return dataOpt.map(Number);
  }
  const rng = new SeededRandom(seed);
  return Array.from({ length: numDims }, () => rng.nextIntInclusive(1, numDims * 10));
}

export function evalPartitionK(groups: number[], data: number[], k: number): number {
  const sums = new Array<number>(k).fill(0);
  for (let i = 0; i < data.length; i++) {
    const g = Math.max(0, Math.min(k - 1, groups[i]));
    sums[g] += data[i];
  }
  let mn = Infinity;
  let mx = -Infinity;
  for (const s of sums) {
    if (s < mn) mn = s;
    if (s > mx) mx = s;
  }
  return mx - mn;
}
