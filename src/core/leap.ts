import type { ParameterDefinition } from "./types";

export interface LeapOptions {
  stagnationVariation: number;
  itsStagnation: number | null;
  leapPercentage: number;
}

export class StagnationDetector {
  private tau = 1;
  private previous: number | null = null;

  constructor(private readonly opts: LeapOptions) {}

  /** Call once per iteration after the algorithm's own update. Returns true when a leap must be performed. */
  check(iteration: number, bestFitness: number): boolean {
    if (
      this.opts.itsStagnation === null ||
      this.opts.itsStagnation <= 0 ||
      iteration !== this.tau * this.opts.itsStagnation
    ) {
      return false;
    }
    const variation =
      this.previous === null || this.previous === 0
        ? Math.abs(bestFitness - (this.previous ?? 0)) === 0
          ? 0
          : Infinity
        : Math.abs(this.previous - bestFitness) / Math.abs(this.previous);
    this.previous = bestFitness;
    this.tau += 1;
    return variation < this.opts.stagnationVariation;
  }

  reset(): void {
    this.tau = 1;
    this.previous = null;
  }
}

export const LEAP_PARAMETERS: ParameterDefinition[] = [
  {
    name: "stagnationVariation",
    type: "float",
    default: 0.2,
    min: 0,
    max: 1,
    step: 0.01,
    group: "algorithm",
    label: { en: "Stagnation Variation", es: "Variación de Estancamiento" },
    description: {
      en: "Minimum relative fitness change required before triggering a random leap.",
      es: "Cambio relativo mínimo en el fitness requerido antes de activar un salto aleatorio.",
    },
  },
  {
    name: "itsStagnation",
    type: "integer",
    default: 5,
    min: 1,
    step: 1,
    nullable: true,
    group: "algorithm",
    label: { en: "Stagnation Iterations", es: "Iteraciones de Estancamiento" },
    description: {
      en: "Interval of iterations between stagnation checks (null disables leaps).",
      es: "Intervalo de iteraciones entre comprobaciones de estancamiento (null desactiva los saltos).",
    },
  },
  {
    name: "leapPercentage",
    type: "float",
    default: 0.5,
    min: 0,
    max: 1,
    step: 0.01,
    group: "algorithm",
    label: { en: "Leap Percentage", es: "Porcentaje de Salto" },
    description: {
      en: "Fraction of the population randomly repositioned when stagnation is detected.",
      es: "Fracción de la población reubicada aleatoriamente cuando se detecta estancamiento.",
    },
  },
];

export const LEAP_TAGS = ["leap"] as const;
