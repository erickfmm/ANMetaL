import type { GoldStandardInstance, GoldStandardPluginImpl } from "../../../core/types";
import { SeededRandom } from "../../../utils/random";

const maxSatPlugin: GoldStandardPluginImpl = {
  create(params = {}): GoldStandardInstance {
    const numVars = Math.max(4, Math.floor(Number(params.numVariables ?? 30)));
    const numClauses = Math.max(4, Math.floor(Number(params.numClauses ?? Math.round(numVars * 4.3))));
    const k = Math.max(2, Math.min(numVars, Math.floor(Number(params.k ?? 3))));
    const seed = Number(params.seed ?? 0);

    let clauses: number[][];
    let planted: number[] | null = null;
    if (Array.isArray(params.clauses) && params.clauses.length > 0) {
      clauses = (params.clauses as number[][]).map((c) => c.map(Number));
    } else {
      const rng = new SeededRandom(seed);
      planted = Array.from({ length: numVars }, () => (rng.next() < 0.5 ? 1 : 0));
      clauses = [];
      for (let c = 0; c < numClauses; c++) {
        const vars = rng.pickDistinct(k, [], numVars);
        const clause = vars.map((v) => (rng.next() < 0.5 ? v + 1 : -(v + 1)));
        // Guarantee planted assignment satisfies every clause
        const sat = clause.some((lit) => (lit > 0 ? planted![lit - 1] === 1 : planted![-lit - 1] === 0));
        if (!sat) {
          const flipIdx = rng.nextInt(0, k);
          clause[flipIdx] = -clause[flipIdx];
        }
        clauses.push(clause);
      }
    }

    const categorics = Array.from({ length: numVars }, () => ["0", "1"]);
    return {
      id: "maxsat",
      domain: "categorical",
      representation: "binary",
      ndims: numVars,
      numVariables: numVars,
      numClauses: clauses.length,
      clauses,
      plantedAssignment: planted,
      toMax: false,
      optimizationType: "min",
      theoreticalOptimum: 0,
      categorics,
      objectiveFunction: (point: (number | string)[]) => {
        const bits = point.map((v) => (String(v) === "1" ? 1 : 0));
        let unsat = 0;
        for (const clause of clauses) {
          let satisfied = false;
          for (const lit of clause) {
            if (lit > 0 ? bits[lit - 1] === 1 : bits[-lit - 1] === 0) {
              satisfied = true;
              break;
            }
          }
          if (!satisfied) unsat++;
        }
        return unsat;
      },
      preprocessFunction: (point: any[]) => point,
      repairFunction: (point: any[]) => point,
    };
  },
};
export default maxSatPlugin;
