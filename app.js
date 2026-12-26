(function () {
  "use strict";

  // =========================================================================
  // 1. Utilities
  // =========================================================================
  function id$(id) {
    return document.getElementById(id);
  }

  function esc(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function clamp(v, min, max) {
    let out = v;
    if (Number.isFinite(min) && out < min) out = min;
    if (Number.isFinite(max) && out > max) out = max;
    return out;
  }

  function debounce(fn, ms) {
    let timer = null;
    return function (...args) {
      if (timer) clearTimeout(timer);
      timer = setTimeout(() => {
        timer = null;
        fn.apply(this, args);
      }, ms);
    };
  }

  function formatNumber(n, digits) {
    if (!Number.isFinite(n)) return '—';
    return n.toFixed(digits !== undefined ? digits : 6);
  }

  function formatGap(best, opt) {
    if (!Number.isFinite(best) || !Number.isFinite(opt)) return '—';
    const gap = Math.abs(best - opt);
    return gap < 0.001 ? gap.toExponential(2) : gap.toFixed(6);
  }

  function hexToRgb(hex) {
    const clean = String(hex || '#000000').replace('#', '');
    if (clean.length !== 6) return [0, 0, 0];
    return [
      parseInt(clean.slice(0, 2), 16),
      parseInt(clean.slice(2, 4), 16),
      parseInt(clean.slice(4, 6), 16)
    ];
  }

  function lerpColor(c1, c2, ratio) {
    return [
      Math.round(c1[0] + (c2[0] - c1[0]) * ratio),
      Math.round(c1[1] + (c2[1] - c1[1]) * ratio),
      Math.round(c1[2] + (c2[2] - c1[2]) * ratio)
    ];
  }

  function luminance(hex) {
    const [r, g, b] = hexToRgb(hex).map((c) => {
      const s = c / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }

  function val(id) {
    const el = id$(id);
    if (!el) return '';
    return el.type === 'number' || el.type === 'range' ? parseFloat(el.value) : el.value;
  }

  // =========================================================================
  // 2. Storage
  // =========================================================================
  const STORE_PREFIX = 'anmetal-viz.v1.';

  const store = {
    get(key, fallback) {
      try {
        const raw = localStorage.getItem(STORE_PREFIX + key);
        return raw === null ? fallback : raw;
      } catch (e) {
        return fallback;
      }
    },
    set(key, value) {
      try {
        localStorage.setItem(STORE_PREFIX + key, String(value));
      } catch (e) { /* storage unavailable */ }
    },
    getJSON(key, fallback) {
      try {
        const raw = localStorage.getItem(STORE_PREFIX + key);
        if (raw === null) return fallback;
        return JSON.parse(raw);
      } catch (e) {
        return fallback;
      }
    },
    setJSON(key, value) {
      try {
        localStorage.setItem(STORE_PREFIX + key, JSON.stringify(value));
      } catch (e) { /* storage unavailable */ }
    },
    remove(key) {
      try {
        localStorage.removeItem(STORE_PREFIX + key);
      } catch (e) { /* storage unavailable */ }
    }
  };

  // =========================================================================
  // 3. I18N
  // =========================================================================
  const I18N = {
    en: {
      'app.title': 'ANMetaL Visualizer',
      'app.subtitle': 'Plugin-driven metaheuristic optimization visualization',
      'app.subtitleCounts': '{total} plugins · {mh} metaheuristics · {opt} numeric optimizers · {gs} gold standard problems',
      'lang.label': 'Language',
      'theme.toDark': 'Switch to dark theme',
      'theme.toLight': 'Switch to light theme',
      'help.open': 'Help',
      'help.title': 'Help',
      'help.close': 'Close',

      'tab.graph': 'Iteration graph',
      'tab.graph.desc': 'Population position on the objective landscape at every iteration, in 2D or 3D, with optional traces and a fitness heatmap.',
      'tab.trajectory': 'Trajectory',
      'tab.trajectory.desc': 'Best-fitness convergence curves of several algorithms on the same problem, plus a final comparison.',
      'tab.categorical': 'Categorical',
      'tab.categorical.desc': 'Category assigned to each dimension of every individual in the population, together with its fitness and problem view.',
      'tab.optimizer': 'Numeric optimizers',
      'tab.optimizer.desc': 'Scalar root-finding, ODE integration, and numerical quadrature algorithms evaluated interactively on preset or custom functions.',

      'section.algorithm': 'Algorithm',
      'section.algorithms': 'Algorithms',
      'section.optimizer': 'Numeric optimizer',
      'section.function': 'Function & preset',
      'section.problem': 'Problem (gold standard)',
      'section.algoParams': 'Algorithm parameters',
      'section.problemParams': 'Problem parameters',
      'section.run': 'Run settings',
      'section.viz': 'Visualization',
      'section.playback': 'Playback',
      'section.export': 'Export',
      'section.references': 'References',
      'section.collapse': 'Collapse section',
      'section.expand': 'Expand section',

      'algo.noParams': 'No tunable parameters',
      'algo.filterPlaceholder': 'Filter algorithms…',
      'algo.presetTop': 'Top mix',
      'algo.clearAll': 'Clear',
      'group.evolutionary': 'Evolutionary & DE',
      'group.eda': 'Estimation of Distribution',
      'group.swarm': 'Swarm Intelligence',
      'group.physics': 'Physics & Music',
      'group.trajectory': 'Trajectory & Direct Search',
      'group.categorical': 'Categorical / Combinatorial',
      'group.nphard-real': 'NP-Hard (Real-Encoded)',
      'group.nonlinear-nd': 'N-D Nonlinear Benchmarks',
      'group.nonlinear-fixed': 'Fixed-Dimension Multimodal',
      'group.nonlinear-2d': '2D Nonlinear Benchmarks',
      'group.nonlinear-1d': '1D Nonlinear Benchmarks',
      'group.permutation': 'Permutation Problems',
      'group.binary': 'Binary Problems',
      'group.discrete': 'Discrete / Assignment Problems',
      'group.root-finding': 'Root-Finding',
      'group.ode': 'ODE Solvers',
      'group.quadrature': 'Numerical Quadrature',
      'compat.perm': 'This algorithm requires a permutation problem (TSP, N-Queens, QAP, Flow-Shop).',
      'compat.tsp': 'Ant Colony System requires a problem with a distance matrix (TSP).',
      'compat.binary': 'Binary PSO requires a binary problem (Knapsack, Max-Cut, MAX-SAT, Set Cover, LABS, QKP, MKP).',
      'chip.min': 'minimize',
      'chip.max': 'maximize',
      'chip.dims': '{n}D',
      'chip.dimsN': 'N dimensions',
      'chip.optimum': 'optimum {v}',
      'chip.optimumUnknown': 'optimum unknown',
      'chip.limits': 'limits {v}',

      'field.seed': 'Seed',
      'field.iterations': 'Iterations',
      'field.population': 'Population',
      'field.fps': 'FPS',
      'field.maxEvaluations': 'Max evaluations (0 = off)',
      'field.seed.desc': 'Pseudo-random seed for reproducible runs.',
      'field.seed.descProblem': 'Pseudo-random seed for reproducible runs. It also fixes the problem instance, because this problem generates its data from a seed.',
      'field.iterations.desc': 'Maximum number of iterations to execute.',
      'field.population.desc': 'Number of candidate solutions in the population (0 = auto for CMA-ES).',
      'field.fps.desc': 'Frames per second used by Play and by the exported videos.',
      'field.maxEvaluations.desc': 'Optional objective-evaluation budget cap for fair cross-algorithm comparison. Set 0 for unlimited.',

      'field.plotType': 'Plot type',
      'field.plotType.desc': '2D draws the landscape as axes; 3D adds fitness as height.',
      'field.traces': 'Traces',
      'field.traces.desc': 'Lines that connect the previous positions of each candidate solution.',
      'traces.none': 'None',
      'traces.all': 'All iterations',
      'traces.smooth': 'Smooth',
      'field.heatmap': 'Fitness heatmap',
      'field.heatmap.desc': 'Paints every visited point with a color that depends on its fitness.',
      'heatmap.brush': 'Brush size',
      'heatmap.brush.desc': 'Radius of each painted point, in data units.',
      'heatmap.low': 'Low color',
      'heatmap.high': 'High color',
      'heatmap.opacity': 'Opacity',
      'heatmap.slope': 'Gradient slope',
      'heatmap.slope.desc': 'Shape of the color gradient: low values emphasize low fitness, high values emphasize high fitness.',
      'field.cattype': 'Category display',
      'field.cattype.desc': 'How each category is drawn (or use Problem view for TSP tour, N-Queens board, and graph layouts).',
      'cattype.problem': 'Problem view (auto)',
      'cattype.character': 'Character',
      'cattype.color': 'Color',
      'cattype.number': 'Number',
      'cattype.value': 'Value',
      'cattype.colorvalue': 'Color + value',

      'param.default': 'default {v}',
      'param.range': 'range {min} – {max}',
      'param.min': 'min {min}',
      'param.max': 'max {max}',
      'param.reset': 'Reset to default',
      'param.nullable': 'Leave empty to use null.',
      'param.on': 'On',
      'param.off': 'Off',
      'param.jsonPlaceholder': 'Leave empty to use the default',
      'param.jsonInvalid': 'Invalid value: {msg}',
      'param.function': 'This parameter is a function and cannot be edited here.',
      'param.clamped': 'Value outside the allowed range: adjusted to {v}.',
      'param.fixErrors': 'Fix the highlighted parameters before running.',

      'run': 'Run optimization',
      'run.running': 'Running…',
      'play': 'Play',
      'stop': 'Stop',
      'export.zip': 'Download ZIP (images)',
      'export.zip.busy': 'Generating ZIP…',
      'export.webm': 'Download video (WebM)',
      'export.webm.busy': 'Recording…',
      'export.mp4': 'Download video (MP4)',
      'export.mp4.busy': 'Recording MP4…',
      'export.note': 'Exports use the active theme.',
      'reset': 'Reset to defaults',
      'empty.action': 'Run optimization',

      'result.iteration': 'Iteration',
      'result.evaluations': 'Evaluations',
      'result.bestFitness': 'Best fitness',
      'result.optimum': 'Theoretical optimum',
      'result.gap': 'Gap',
      'result.algorithm': 'Algorithm',
      'result.algorithms': 'Algorithms',
      'result.problem': 'Problem',
      'result.dimensions': 'Search dimensions',
      'result.result': 'Result',
      'result.exact': 'Reference value',
      'result.error': 'Absolute error',
      'result.residual': 'Residual |f(x*)|',
      'result.elapsed': 'Time',
      'result.frame': 'Iteration {i} · frame {n} of {total}',
      'result.frameTrajectory': 'Iteration {n} of {total}',

      'empty.graph.title': 'Nothing to draw yet',
      'empty.graph.text': 'Run the optimization to draw the population on the landscape.',
      'empty.trajectory.title': 'Nothing to compare yet',
      'empty.trajectory.text': 'Pick at least one algorithm and run to compare its convergence curves.',
      'empty.categorical.title': 'Nothing to show yet',
      'empty.categorical.text': 'Run the optimization to display the categories of the population.',
      'empty.optimizer.title': 'Ready to compute',
      'empty.optimizer.text': 'Choose a numeric optimizer, pick a preset or enter a custom expression, and click Compute.',

      'opt.preset': 'Preset problem',
      'opt.expr': 'Function f(x)',
      'opt.expr.desc': 'JavaScript expression in x (Math.* functions available, e.g. x*x - 2 or Math.sin(x)).',
      'opt.expr.odeDesc': 'JavaScript expression for dy/dx = f(x, y) (e.g. y or y * (1 - y)).',
      'opt.dexpr': "First derivative f'(x)",
      'opt.d2expr': "Second derivative f''(x)",
      'opt.compute': 'Compute',
      'opt.rootPlot': 'Root-finding · {algo}',
      'opt.odePlot': 'ODE integration · {algo}',
      'opt.quadPlot': 'Numerical quadrature · {algo}',
      'opt.computedRoot': 'Computed root',
      'opt.numericSol': 'Numerical solution',
      'opt.exactSol': 'Analytical reference',
      'opt.integrand': 'f(x)',
      'opt.shadedArea': 'Integrated area',

      'chart.graphTitle': '{algo} · {problem} · Iteration {i}',
      'chart.axis.x': 'x',
      'chart.axis.y': 'y',
      'chart.trajectory': 'Convergence trajectories',
      'chart.semilog': 'Semi-log convergence',
      'chart.comparison': 'Convergence comparison',
      'chart.final': 'Best fitness per algorithm',
      'chart.axis.iteration': 'Iteration',
      'chart.axis.best': 'Best fitness',
      'chart.fitness': 'Fitness',
      'chart.fitnessIter': 'Fitness · Iteration {i}',
      'chart.individual': 'Individual',

      'ref.original': 'Original',
      'ref.source': 'Source',
      'ref.alternative': 'Alternative',
      'ref.related': 'Related',
      'ref.retracted': 'Retracted',
      'ref.retractionNotice': 'Retraction notice',
      'ref.none': 'This plugin declares no references.',
      'ref.copy': 'Copy citations',
      'ref.bib': 'Download .bib',
      'ref.bibNote': 'BibTeX entry types are inferred from the venue. Review them before use. Retracted sources are left out.',
      'ref.doi': 'DOI',

      'msg.noAlgo': 'Select at least one algorithm.',
      'msg.mp4Unsupported': 'This browser cannot record MP4. Downloading WebM instead.',
      'msg.error': 'Error: {msg}',
      'msg.runDone': 'Run finished: {n} frames.',
      'msg.copied': 'Copied {n} citations.',
      'msg.copiedSkipped': 'Copied {n} citations; {m} retracted sources were left out.',
      'msg.copyFailed': 'Could not copy to the clipboard.',
      'msg.nothingToCopy': 'There are no citable references.',
      'msg.bibSaved': 'Saved {n} BibTeX entries.',
      'msg.settingsReset': 'Settings restored to their defaults.',
      'msg.libMissing.title': 'ANMetaL could not be loaded',
      'msg.libMissing.text': 'Neither anmetal.min.js nor dist/anmetal.min.js was found next to this page. Run “npm run build” in the repository, or copy the bundle from dist/.',
      'msg.cdnMissing.title': 'Some libraries are missing',
      'msg.cdnMissing.text': 'These libraries could not be loaded and the interface cannot start: {list}. Check the Internet connection and reload the page.',

      'help.intro': 'This page visualizes the metaheuristics and the benchmark problems of the ANMetaL library. Algorithms, problems, their parameters and their references are read from the library plugin registry, so the interface updates itself when the library grows.',
      'help.tab.graph': 'Iteration graph. Choose an algorithm and a 2D problem, run the optimization and step through the frames with the slider or with Play. Each star is one candidate solution. Traces connect its previous positions, and the heatmap colors every visited point by fitness.',
      'help.tab.trajectory': 'Trajectory. Pick several algorithms and compare how their best fitness evolves on the same problem instance. The slider cuts the curves at a given iteration, and the last chart compares the best value reached by each algorithm.',
      'help.tab.categorical': 'Categorical. Shows the category of every dimension of every individual in the population as a grid, or switches to a problem-specific canvas (TSP tour map, N-Queens chessboard, Graph Coloring / Max-Cut layout) next to the fitness bar chart.',
      'help.tab.optimizer': 'Numeric optimizers. Run scalar root-finding (Newton, Bisection, Secant, Brent, Halley), ODE solvers (Euler, Heun, RK4, Dormand-Prince), and numerical quadrature (Trapezoid, Simpson) on preset or custom JavaScript functions.',
      'help.params': 'Parameters. Algorithm and problem parameters come from each plugin. Under every field you can see its description, its default value and, when defined, its allowed range. Use the reset button to go back to the default value. A field that accepts null can be left empty.',
      'help.run': 'Run settings. The seed makes a run reproducible. Iterations and Population are passed to every selected algorithm. FPS is the playback speed and also the frame rate of the exported videos.',
      'help.export': 'Export. The ZIP contains one PNG per frame. Videos are recorded with the MediaRecorder of the browser: if it cannot record MP4, a WebM file is downloaded instead. Images and videos use the theme that is active when exporting.',
      'help.references': 'References. Each plugin declares its bibliographic references with their role: the original work that introduced the method, the source used for this implementation, alternative formulations and related work. Sources flagged as retracted are marked, and they are left out when copying citations or downloading BibTeX.',
      'help.shortcuts': 'Keyboard shortcuts',
      'help.shortcuts.intro': 'They only work when the focus is not on a field or a button.',
      'help.key.space': 'Space',
      'help.key.space.action': 'Play or stop',
      'help.key.left': '←',
      'help.key.left.action': 'Previous iteration',
      'help.key.right': '→',
      'help.key.right.action': 'Next iteration',
      'help.key.home': 'Home / End',
      'help.key.home.action': 'First / last iteration',
      'help.key.r': 'R',
      'help.key.r.action': 'Run the optimization',
      'help.key.help': '?',
      'help.key.help.action': 'Open this help',
      'help.about': 'About the library',
      'help.about.text': 'ANMetaL (Another Numeric optimization and Metaheuristics Library) is a zero-dependency, plugin-driven TypeScript library. Source code and documentation:'
    },

    es: {
      'app.title': 'ANMetaL Visualizer',
      'app.subtitle': 'Visualización de optimización metaheurística basada en plugins',
      'app.subtitleCounts': '{total} plugins · {mh} metaheurísticas · {opt} optimizadores numéricos · {gs} problemas de referencia',
      'lang.label': 'Idioma',
      'theme.toDark': 'Cambiar a tema oscuro',
      'theme.toLight': 'Cambiar a tema claro',
      'help.open': 'Ayuda',
      'help.title': 'Ayuda',
      'help.close': 'Cerrar',

      'tab.graph': 'Gráfico por iteración',
      'tab.graph.desc': 'Posición de la población sobre el paisaje de la función objetivo en cada iteración, en 2D o 3D, con trazas opcionales y un mapa de calor del fitness.',
      'tab.trajectory': 'Trayectoria',
      'tab.trajectory.desc': 'Curvas de convergencia del mejor fitness de varios algoritmos sobre el mismo problema, más una comparación final.',
      'tab.categorical': 'Categórico',
      'tab.categorical.desc': 'Categoría asignada a cada dimensión de cada individuo de la población, junto con su fitness y vista de problema.',
      'tab.optimizer': 'Optimizadores numéricos',
      'tab.optimizer.desc': 'Algoritmos escalares de búsqueda de raíces, integración de EDO y cuadratura numérica sobre funciones predefinidas o personalizadas.',

      'section.algorithm': 'Algoritmo',
      'section.algorithms': 'Algoritmos',
      'section.optimizer': 'Optimizador numérico',
      'section.function': 'Función y ejemplo',
      'section.problem': 'Problema (benchmark de referencia)',
      'section.algoParams': 'Parámetros del algoritmo',
      'section.problemParams': 'Parámetros del problema',
      'section.run': 'Ajustes de ejecución',
      'section.viz': 'Visualización',
      'section.playback': 'Reproducción',
      'section.export': 'Exportar',
      'section.references': 'Referencias',
      'section.collapse': 'Plegar la sección',
      'section.expand': 'Desplegar la sección',

      'algo.noParams': 'Sin parámetros ajustables',
      'algo.filterPlaceholder': 'Filtrar algoritmos…',
      'algo.presetTop': 'Selección base',
      'algo.clearAll': 'Limpiar',
      'group.evolutionary': 'Evolutivos y DE',
      'group.eda': 'Estimación de distribución',
      'group.swarm': 'Inteligencia de enjambre',
      'group.physics': 'Física y música',
      'group.trajectory': 'Trayectoria y búsqueda directa',
      'group.categorical': 'Categórico / Combinatorio',
      'group.nphard-real': 'NP-Hard (codificación real)',
      'group.nonlinear-nd': 'Benchmarks no lineales N-D',
      'group.nonlinear-fixed': 'Multimodales de dimensión fija',
      'group.nonlinear-2d': 'Benchmarks no lineales 2D',
      'group.nonlinear-1d': 'Benchmarks no lineales 1D',
      'group.permutation': 'Problemas de permutación',
      'group.binary': 'Problemas binarios',
      'group.discrete': 'Problemas discretos / asignación',
      'group.root-finding': 'Búsqueda de raíces',
      'group.ode': 'Integración de EDO',
      'group.quadrature': 'Cuadratura numérica',
      'compat.perm': 'Este algoritmo requiere un problema de permutación (TSP, N-Reinas, QAP, Flow-Shop).',
      'compat.tsp': 'Ant Colony System requiere un problema con matriz de distancias (TSP).',
      'compat.binary': 'PSO binario requiere un problema binario (Mochila, Max-Cut, MAX-SAT, Set Cover, LABS, QKP, MKP).',
      'chip.min': 'minimizar',
      'chip.max': 'maximizar',
      'chip.dims': '{n}D',
      'chip.dimsN': 'N dimensiones',
      'chip.optimum': 'óptimo {v}',
      'chip.optimumUnknown': 'óptimo desconocido',
      'chip.limits': 'límites {v}',

      'field.seed': 'Semilla',
      'field.iterations': 'Iteraciones',
      'field.population': 'Población',
      'field.fps': 'FPS',
      'field.maxEvaluations': 'Máx. evaluaciones (0 = libre)',
      'field.seed.desc': 'Semilla pseudoaleatoria para ejecuciones reproducibles.',
      'field.seed.descProblem': 'Semilla pseudoaleatoria para ejecuciones reproducibles. También fija la instancia del problema, porque este problema genera sus datos a partir de una semilla.',
      'field.iterations.desc': 'Número máximo de iteraciones que se ejecutan.',
      'field.population.desc': 'Número de soluciones candidatas de la población (0 = automático para CMA-ES).',
      'field.fps.desc': 'Fotogramas por segundo que usan Play y los vídeos exportados.',
      'field.maxEvaluations.desc': 'Límite opcional de evaluaciones de la función objetivo para comparaciones justas. Usa 0 para ilimitado.',

      'field.plotType': 'Tipo de gráfico',
      'field.plotType.desc': '2D dibuja el paisaje como ejes; 3D añade el fitness como altura.',
      'field.traces': 'Trazas',
      'field.traces.desc': 'Líneas que unen las posiciones anteriores de cada solución candidata.',
      'traces.none': 'Ninguna',
      'traces.all': 'Todas las iteraciones',
      'traces.smooth': 'Suavizadas',
      'field.heatmap': 'Mapa de calor del fitness',
      'field.heatmap.desc': 'Pinta cada punto visitado con un color que depende de su fitness.',
      'heatmap.brush': 'Tamaño de pincel',
      'heatmap.brush.desc': 'Radio de cada punto pintado, en unidades de datos.',
      'heatmap.low': 'Color inferior',
      'heatmap.high': 'Color superior',
      'heatmap.opacity': 'Opacidad',
      'heatmap.slope': 'Pendiente del gradiente',
      'heatmap.slope.desc': 'Forma del degradado: los valores bajos resaltan el fitness bajo y los altos, el fitness alto.',
      'field.cattype': 'Visualización de categorías',
      'field.cattype.desc': 'Cómo se dibuja cada categoría (o usa Vista del problema para rutas TSP, tablero N-Reinas y grafos).',
      'cattype.problem': 'Vista del problema (auto)',
      'cattype.character': 'Carácter',
      'cattype.color': 'Color',
      'cattype.number': 'Número',
      'cattype.value': 'Valor',
      'cattype.colorvalue': 'Color + valor',

      'param.default': 'por defecto {v}',
      'param.range': 'rango {min} – {max}',
      'param.min': 'mín. {min}',
      'param.max': 'máx. {max}',
      'param.reset': 'Volver al valor por defecto',
      'param.nullable': 'Déjalo vacío para usar null.',
      'param.on': 'Activado',
      'param.off': 'Desactivado',
      'param.jsonPlaceholder': 'Déjalo vacío para usar el valor por defecto',
      'param.jsonInvalid': 'Valor no válido: {msg}',
      'param.function': 'Este parámetro es una función y no se puede editar aquí.',
      'param.clamped': 'Valor fuera del rango permitido: ajustado a {v}.',
      'param.fixErrors': 'Corrige los parámetros resaltados antes de ejecutar.',

      'run': 'Ejecutar optimización',
      'run.running': 'Ejecutando…',
      'play': 'Reproducir',
      'stop': 'Detener',
      'export.zip': 'Descargar ZIP (imágenes)',
      'export.zip.busy': 'Generando ZIP…',
      'export.webm': 'Descargar vídeo (WebM)',
      'export.webm.busy': 'Grabando…',
      'export.mp4': 'Descargar vídeo (MP4)',
      'export.mp4.busy': 'Grabando MP4…',
      'export.note': 'Las exportaciones usan el tema activo.',
      'reset': 'Restablecer valores por defecto',
      'empty.action': 'Ejecutar optimización',

      'result.iteration': 'Iteración',
      'result.evaluations': 'Evaluaciones',
      'result.bestFitness': 'Mejor fitness',
      'result.optimum': 'Óptimo teórico',
      'result.gap': 'Diferencia',
      'result.algorithm': 'Algoritmo',
      'result.algorithms': 'Algoritmos',
      'result.problem': 'Problema',
      'result.dimensions': 'Dimensiones de búsqueda',
      'result.result': 'Resultado',
      'result.exact': 'Valor de referencia',
      'result.error': 'Error absoluto',
      'result.residual': 'Residuo |f(x*)|',
      'result.elapsed': 'Tiempo',
      'result.frame': 'Iteración {i} · fotograma {n} de {total}',
      'result.frameTrajectory': 'Iteración {n} de {total}',

      'empty.graph.title': 'Todavía no hay nada que dibujar',
      'empty.graph.text': 'Ejecuta la optimización para dibujar la población sobre el paisaje.',
      'empty.trajectory.title': 'Todavía no hay nada que comparar',
      'empty.trajectory.text': 'Elige al menos un algoritmo y ejecuta para comparar sus curvas de convergencia.',
      'empty.categorical.title': 'Todavía no hay nada que mostrar',
      'empty.categorical.text': 'Ejecuta la optimización para mostrar las categorías de la población.',
      'empty.optimizer.title': 'Listo para calcular',
      'empty.optimizer.text': 'Elige un optimizador numérico, selecciona un ejemplo o escribe una expresión y pulsa Calcular.',

      'opt.preset': 'Problema de ejemplo',
      'opt.expr': 'Función f(x)',
      'opt.expr.desc': 'Expresión JavaScript en x (funciones Math.* disponibles, p. ej. x*x - 2 o Math.sin(x)).',
      'opt.expr.odeDesc': 'Expresión JavaScript para dy/dx = f(x, y) (p. ej. y o y * (1 - y)).',
      'opt.dexpr': "Primera derivada f'(x)",
      'opt.d2expr': "Segunda derivada f''(x)",
      'opt.compute': 'Calcular',
      'opt.rootPlot': 'Búsqueda de raíces · {algo}',
      'opt.odePlot': 'Integración de EDO · {algo}',
      'opt.quadPlot': 'Cuadratura numérica · {algo}',
      'opt.computedRoot': 'Raíz calculada',
      'opt.numericSol': 'Solución numérica',
      'opt.exactSol': 'Referencia analítica',
      'opt.integrand': 'f(x)',
      'opt.shadedArea': 'Área integrada',

      'chart.graphTitle': '{algo} · {problem} · Iteración {i}',
      'chart.axis.x': 'x',
      'chart.axis.y': 'y',
      'chart.trajectory': 'Trayectorias de convergencia',
      'chart.semilog': 'Convergencia semilogarítmica',
      'chart.comparison': 'Comparación de convergencia',
      'chart.final': 'Mejor fitness por algoritmo',
      'chart.axis.iteration': 'Iteración',
      'chart.axis.best': 'Mejor fitness',
      'chart.fitness': 'Fitness',
      'chart.fitnessIter': 'Fitness · Iteración {i}',
      'chart.individual': 'Individuo',

      'ref.original': 'Original',
      'ref.source': 'Fuente',
      'ref.alternative': 'Alternativa',
      'ref.related': 'Relacionado',
      'ref.retracted': 'Retractada',
      'ref.retractionNotice': 'Aviso de retractación',
      'ref.none': 'Este plugin no declara referencias.',
      'ref.copy': 'Copiar citas',
      'ref.bib': 'Descargar .bib',
      'ref.bibNote': 'El tipo de entrada BibTeX se deduce del medio de publicación. Revísalo antes de usarlo. Las fuentes retractadas se omiten.',
      'ref.doi': 'DOI',

      'msg.noAlgo': 'Selecciona al menos un algoritmo.',
      'msg.mp4Unsupported': 'Este navegador no puede grabar MP4. Se descargará WebM en su lugar.',
      'msg.error': 'Error: {msg}',
      'msg.runDone': 'Ejecución terminada: {n} fotogramas.',
      'msg.copied': '{n} citas copiadas.',
      'msg.copiedSkipped': '{n} citas copiadas; se omitieron {m} fuentes retractadas.',
      'msg.copyFailed': 'No se pudo copiar al portapapeles.',
      'msg.nothingToCopy': 'No hay referencias que se puedan citar.',
      'msg.bibSaved': '{n} entradas BibTeX guardadas.',
      'msg.settingsReset': 'Ajustes restablecidos a sus valores por defecto.',
      'msg.libMissing.title': 'No se pudo cargar ANMetaL',
      'msg.libMissing.text': 'No se encontró anmetal.min.js ni dist/anmetal.min.js junto a esta página. Ejecuta «npm run build» en el repositorio o copia el bundle desde dist/.',
      'msg.cdnMissing.title': 'Faltan algunas librerías',
      'msg.cdnMissing.text': 'Estas librerías no pudieron cargarse y la interfaz no puede arrancar: {list}. Comprueba la conexión a Internet y recarga la página.',

      'help.intro': 'Esta página visualiza las metaheurísticas y los problemas de referencia de la librería ANMetaL. Los algoritmos, los problemas, sus parámetros y sus referencias se leen del registro de plugins de la librería, así que la interfaz se actualiza sola cuando la librería crece.',
      'help.tab.graph': 'Gráfico por iteración. Elige un algoritmo y un problema 2D, ejecuta la optimización y recorre los fotogramas con el deslizador o con Play. Cada estrella es una solución candidata. Las trazas unen sus posiciones anteriores y el mapa de calor colorea cada punto visitado según su fitness.',
      'help.tab.trajectory': 'Trayectoria. Elige varios algoritmos y compara cómo evoluciona su mejor fitness sobre la misma instancia del problema. El deslizador corta las curvas en una iteración dada y el último gráfico compara el mejor valor alcanzado por cada algoritmo.',
      'help.tab.categorical': 'Categórico. Muestra la categoría de cada dimensión de cada individuo como cuadrícula, o cambia a una vista específica del problema (mapa de ruta TSP, tablero N-Reinas, grafo de Coloreado / Max-Cut) junto al gráfico de barras de fitness.',
      'help.tab.optimizer': 'Optimizadores numéricos. Ejecuta búsqueda escalar de raíces (Newton, Bisección, Secante, Brent, Halley), integradores de EDO (Euler, Heun, RK4, Dormand-Prince) y cuadratura numérica (Trapecio, Simpson) sobre funciones de ejemplo o expresiones JavaScript personalizadas.',
      'help.params': 'Parámetros. Los parámetros del algoritmo y del problema provienen de cada plugin. Bajo cada campo verás su descripción, su valor por defecto y, si está definido, su rango permitido. Usa el botón de restablecer para volver al valor por defecto. Un campo que admite null puede dejarse vacío.',
      'help.run': 'Ajustes de ejecución. La semilla hace que una ejecución sea reproducible. Iteraciones y Población se pasan a todos los algoritmos seleccionados. FPS es la velocidad de reproducción y también la tasa de fotogramas de los vídeos exportados.',
      'help.export': 'Exportar. El ZIP contiene un PNG por fotograma. Los vídeos se graban con MediaRecorder del navegador: si no puede grabar MP4, se descarga un archivo WebM en su lugar. Las imágenes y los vídeos usan el tema que esté activo al exportar.',
      'help.references': 'Referencias. Cada plugin declara sus referencias bibliográficas con su función: el trabajo original que presentó el método, la fuente usada para esta implementación, formulaciones alternativas y trabajos relacionados. Las fuentes marcadas como retractadas se señalan y se omiten al copiar citas o descargar BibTeX.',
      'help.shortcuts': 'Atajos de teclado',
      'help.shortcuts.intro': 'Solo funcionan cuando el foco no está en un campo ni en un botón.',
      'help.key.space': 'Espacio',
      'help.key.space.action': 'Reproducir o detener',
      'help.key.left': '←',
      'help.key.left.action': 'Iteración anterior',
      'help.key.right': '→',
      'help.key.right.action': 'Iteración siguiente',
      'help.key.home': 'Inicio / Fin',
      'help.key.home.action': 'Primera / última iteración',
      'help.key.r': 'R',
      'help.key.r.action': 'Ejecutar la optimización',
      'help.key.help': '?',
      'help.key.help.action': 'Abrir esta ayuda',
      'help.about': 'Acerca de la librería',
      'help.about.text': 'ANMetaL (Another Numeric optimization and Metaheuristics Library) es una librería de TypeScript sin dependencias y basada en plugins. Código fuente y documentación:'
    }
  };

  function validateI18nKeys() {
    const enKeys = new Set(Object.keys(I18N.en));
    const esKeys = new Set(Object.keys(I18N.es));
    const missingInEs = [...enKeys].filter((k) => !esKeys.has(k));
    const missingInEn = [...esKeys].filter((k) => !enKeys.has(k));
    if (missingInEs.length) console.error('[i18n] keys missing in es:', missingInEs);
    if (missingInEn.length) console.error('[i18n] keys missing in en:', missingInEn);
  }

  let currentLang = 'en';

  const state = {
    lang: 'en',
    theme: 'light',
    tab: 'graph',
    settings: { graph: {}, trajectory: {}, categorical: {}, optimizer: {} }
  };

  function t(key, vars) {
    const table = I18N[currentLang] || I18N.en;
    let text = table[key] !== undefined ? table[key] : I18N.en[key];
    if (text === undefined) {
      console.error('[i18n] missing key:', key);
      return key;
    }
    if (vars) {
      for (const [k, v] of Object.entries(vars)) {
        text = text.split('{' + k + '}').join(String(v));
      }
    }
    return text;
  }

  function ptext(localized) {
    if (!localized) return '';
    if (typeof localized === 'string') return localized;
    if (A && typeof A.getLocalizedText === 'function') {
      return A.getLocalizedText(localized, currentLang);
    }
    return localized[currentLang] || localized.en || '';
  }

  function isInsideBusy(el) {
    return Boolean(el.closest && el.closest('[aria-busy="true"]'));
  }

  function applyI18n() {
    document.querySelectorAll('[data-i18n]').forEach((el) => {
      if (isInsideBusy(el)) return;
      el.textContent = t(el.dataset.i18n);
    });
    document.querySelectorAll('[data-i18n-title]').forEach((el) => {
      if (isInsideBusy(el)) return;
      el.title = t(el.dataset.i18nTitle);
    });
    document.querySelectorAll('[data-i18n-aria]').forEach((el) => {
      if (isInsideBusy(el)) return;
      el.setAttribute('aria-label', t(el.dataset.i18nAria));
    });
    document.querySelectorAll('[data-i18n-placeholder]').forEach((el) => {
      if (isInsideBusy(el)) return;
      el.setAttribute('placeholder', t(el.dataset.i18nPlaceholder));
    });
  }

  function populateTranslatableSelects() {
    const tracesEl = id$('g-traces');
    if (tracesEl) {
      const prev = tracesEl.value || 'none';
      tracesEl.textContent = '';
      [
        ['none', 'traces.none'],
        ['all', 'traces.all'],
        ['smooth', 'traces.smooth']
      ].forEach(([v, k]) => {
        const opt = document.createElement('option');
        opt.value = v;
        opt.textContent = t(k);
        if (v === prev) opt.selected = true;
        tracesEl.appendChild(opt);
      });
    }

    const catEl = id$('c-cattype');
    if (catEl) {
      const prev = catEl.value || 'problem';
      catEl.textContent = '';
      [
        ['problem', 'cattype.problem'],
        ['character', 'cattype.character'],
        ['color', 'cattype.color'],
        ['number', 'cattype.number'],
        ['value', 'cattype.value'],
        ['colorvalue', 'cattype.colorvalue']
      ].forEach(([v, k]) => {
        const opt = document.createElement('option');
        opt.value = v;
        opt.textContent = t(k);
        if (v === prev) opt.selected = true;
        catEl.appendChild(opt);
      });
    }
  }

  function updateTabDesc() {
    const descEl = id$('tab-desc');
    if (descEl) {
      descEl.textContent = t('tab.' + state.tab + '.desc');
    }
  }

  function updateHeaderSubtitle() {
    const sub = id$('header-subtitle');
    if (!sub) return;
    if (registry) {
      const mh = REAL_ALGOS.length + CAT_ALGOS.length;
      const opt = OPT_LIST.length;
      const gs = registry.listGoldStandards().length;
      sub.textContent = t('app.subtitleCounts', { total: mh + opt + gs, mh, opt, gs });
    } else {
      sub.textContent = t('app.subtitle');
    }
  }

  function setLang(lang) {
    const target = lang === 'es' ? 'es' : 'en';
    const snaps = {
      graph: snapshotTab('graph'),
      trajectory: snapshotTab('trajectory'),
      categorical: snapshotTab('categorical'),
      optimizer: snapshotTab('optimizer')
    };

    currentLang = target;
    state.lang = target;
    document.documentElement.setAttribute('lang', target);
    document.title = t('app.title');
    const langSel = id$('lang-select');
    if (langSel && langSel.value !== target) langSel.value = target;
    store.set('lang', target);

    applyI18n();
    updateHeaderSubtitle();
    populateTranslatableSelects();

    buildGraph(snaps.graph);
    buildTrajectory(snaps.trajectory);
    buildCategorical(snaps.categorical);
    buildOptimizer(snaps.optimizer);

    applySettings('graph', snaps.graph);
    applySettings('trajectory', snaps.trajectory);
    applySettings('categorical', snaps.categorical);
    applySettings('optimizer', snaps.optimizer);

    updateAllSectionHeadTitles();
    updateThemeButton();
    updateTabDesc();
    renderHelpBody();

    if (gHistory.length > 0 && transports.graph) {
      const idx = parseInt(id$('g-slider').value, 10) || 0;
      gRenderFrame(idx);
      transports.graph.sync();
    }
    if (tHistoryMaxIter > 0 && transports.trajectory) {
      const idx = parseInt(id$('t-slider').value, 10) || 0;
      tRenderCharts(idx);
      transports.trajectory.sync();
    }
    if (cHistory.length > 0 && transports.categorical) {
      const idx = parseInt(id$('c-slider').value, 10) || 0;
      cRenderFrame(idx);
      transports.categorical.sync();
    }
    if (oLastRenderPayload) {
      renderOptimizerResult(oLastRenderPayload);
    }
    syncMobileBar();
  }

  // =========================================================================
  // 4. Theme
  // =========================================================================
  const ICON_SUN = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>';
  const ICON_MOON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function updateThemeButton() {
    const btn = id$('theme-toggle');
    if (!btn) return;
    const isDark = state.theme === 'dark';
    const label = t(isDark ? 'theme.toLight' : 'theme.toDark');
    btn.innerHTML = isDark ? ICON_SUN : ICON_MOON;
    btn.setAttribute('aria-pressed', String(isDark));
    btn.setAttribute('aria-label', label);
    btn.title = label;
  }

  function applyChartTheme() {
    if (!window.Chart) return;
    Chart.defaults.color = cssVar('--chart-text');
    Chart.defaults.borderColor = cssVar('--chart-grid');
    if (Chart.defaults.plugins && Chart.defaults.plugins.title) {
      Chart.defaults.plugins.title.color = cssVar('--chart-title');
    }
    if (Chart.defaults.plugins && Chart.defaults.plugins.legend && Chart.defaults.plugins.legend.labels) {
      Chart.defaults.plugins.legend.labels.color = cssVar('--chart-text');
    }
  }

  function redrawAllActiveCharts() {
    if (gHistory.length > 0) {
      gColors = seededColors(gLastSeed, gLastPop);
      if (threeSceneObj && window.THREE) {
        threeSceneObj.background = new THREE.Color(cssVar('--scene-bg'));
      }
      const idx = parseInt(id$('g-slider').value, 10) || 0;
      gRenderFrame(idx);
    }
    if (tHistoryMaxIter > 0) {
      const idx = parseInt(id$('t-slider').value, 10) || 0;
      tRenderCharts(idx);
    }
    if (cHistory.length > 0) {
      const idx = parseInt(id$('c-slider').value, 10) || 0;
      cRenderFrame(idx);
    }
    if (oLastRenderPayload) {
      renderOptimizerResult(oLastRenderPayload);
    }
  }

  function applyTheme(theme, persist) {
    state.theme = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.classList.toggle('dark', state.theme === 'dark');
    if (persist) store.set('theme', state.theme);
    updateThemeButton();
    applyChartTheme();
    redrawAllActiveCharts();
  }

  function toggleTheme() {
    applyTheme(state.theme === 'dark' ? 'light' : 'dark', true);
  }

  // =========================================================================
  // 5. Toasts
  // =========================================================================
  function toast(msg, type, timeoutMs) {
    const container = id$('toasts');
    if (!container) return;
    const kind = type || 'info';
    const ms = timeoutMs !== undefined ? timeoutMs : 4000;

    while (container.children.length >= 4) {
      container.removeChild(container.firstElementChild);
    }

    const el = document.createElement('div');
    el.className = 'toast toast--' + kind;
    el.textContent = msg;
    const dismiss = () => {
      if (el.parentNode) el.parentNode.removeChild(el);
    };
    el.addEventListener('click', dismiss);
    container.appendChild(el);

    if (ms > 0) {
      setTimeout(dismiss, ms);
    }
  }

  // =========================================================================
  // 6. Registry & Plugin Discovery (initialized in init())
  // =========================================================================
  let A = null;
  let registry = null;
  let REAL_ALGOS = [];
  let CAT_ALGOS = [];
  let OPT_LIST = [];
  let PROB_2D_LIST = [];
  let PROB_NPHARD_REAL = [];
  let PROB_TRAJ_LIST = [];
  let PROB_CAT_LIST = [];

  const DEFAULT_TRAJ_ALGOS = ['de', 'lshade', 'cmaes', 'pso', 'gwo', 'woa', 'random-search'];

  const REAL_ALGO_GROUPS = ['evolutionary', 'eda', 'swarm', 'physics', 'trajectory'];
  const TRAJ_PROB_GROUPS = ['nphard-real', 'nonlinear-nd', 'nonlinear-fixed', 'nonlinear-2d', 'nonlinear-1d'];
  const CAT_PROB_GROUPS = ['permutation', 'binary', 'discrete'];
  const OPT_GROUPS = ['root-finding', 'ode', 'quadrature'];

  const EVO_IDS = new Set(['de', 'de-with-leap', 'lshade', 'cmaes', 'cmaes-with-leap', 'es', 'one-plus-one-es', 'ga-real', 'memetic', 'bbo', 'scatter']);
  const EDA_IDS = new Set(['umda', 'umda-with-leap', 'emna', 'cem']);
  const PHYS_IDS = new Set(['blackhole', 'gsa', 'bbbc', 'harmony']);
  const TRAJ_IDS = new Set(['greedy', 'greedy-with-leap', 'sa', 'sa-with-leap', 'hc', 'ils', 'tabu', 'nelder-mead', 'hooke-jeeves', 'random-search']);
  const PERM_PROB_IDS = new Set(['tsp', 'nqueens', 'qap', 'flowshop']);
  const BIN_PROB_IDS = new Set(['knapsack-categorical', 'maxcut', 'maxsat', 'setcover', 'labs', 'qknapsack', 'mknap']);

  function classifyRealAlgo(pl) {
    const id = pl.meta.id;
    if (EVO_IDS.has(id)) return 'evolutionary';
    if (EDA_IDS.has(id)) return 'eda';
    if (PHYS_IDS.has(id)) return 'physics';
    if (TRAJ_IDS.has(id)) return 'trajectory';
    return 'swarm';
  }

  function classifyTrajProblem(pl) {
    const sc = pl.meta.subcategory || '';
    if (sc === 'nphard-real') return 'nphard-real';
    if (pl.meta.dimensions === 'n') return 'nonlinear-nd';
    if (pl.meta.dimensions === 2) return 'nonlinear-2d';
    if (pl.meta.dimensions === 1) return 'nonlinear-1d';
    return 'nonlinear-fixed';
  }

  function classifyCatProblem(pl) {
    const id = pl.meta.id;
    if (PERM_PROB_IDS.has(id)) return 'permutation';
    if (BIN_PROB_IDS.has(id)) return 'binary';
    return 'discrete';
  }

  function classifyOptimizer(pl) {
    const sc = pl.meta.subcategory || '';
    if (sc === 'root-finding') return 'root-finding';
    if (sc === 'integration') return 'quadrature';
    return 'ode';
  }

  const PROBLEM_PARAM_INITIAL_OVERRIDES = {
    trajectory: {
      'partition-real': { numDims: 500 },
      'subset-real': { numDims: 500 }
    },
    categorical: {
      'knapsack-categorical': {
        knapsackCapacity: 100,
        totalPossibleElements: 20,
        maxCost: 20,
        maxValue: 20
      }
    }
  };

  function seededColors(seed, n) {
    const rng = new A.SeededRandom(seed);
    const lightness = cssVar('--particle-lightness') || '42%';
    const colors = [];
    for (let i = 0; i < n; i++) {
      const hue = Math.floor(rng.next() * 360);
      const sat = Math.floor(62 + rng.next() * 24);
      colors.push(`hsl(${hue}, ${sat}%, ${lightness})`);
    }
    return colors;
  }

  // =========================================================================
  // 7. Parameters (render, validate, clamp, collect)
  // =========================================================================
  function defsOf(pluginId, group) {
    const plugin = registry.get(pluginId);
    if (!plugin || !plugin.parameters || !Array.isArray(plugin.parameters.parameters)) return [];
    return plugin.parameters.parameters.filter((p) => p.group === group);
  }

  function fieldId(prefix, name) {
    return `${prefix}-${name}`;
  }

  function formatDefaultValue(def) {
    if (def.type === 'boolean') return def.default ? t('param.on') : t('param.off');
    if (def.type === 'select' && Array.isArray(def.options)) {
      const found = def.options.find((o) => String(o.value) === String(def.default));
      return found ? (ptext(found.label) || String(found.value)) : String(def.default ?? '');
    }
    if (Array.isArray(def.default)) return JSON.stringify(def.default);
    if (def.default === null || def.default === undefined) return 'null';
    return String(def.default);
  }

  function buildMetaText(def) {
    const parts = [];
    if (def.default !== undefined) {
      parts.push(t('param.default', { v: formatDefaultValue(def) }));
    }
    const hasMin = Number.isFinite(def.min);
    const hasMax = Number.isFinite(def.max);
    if (hasMin && hasMax) {
      parts.push(t('param.range', { min: def.min, max: def.max }));
    } else if (hasMin) {
      parts.push(t('param.min', { min: def.min }));
    } else if (hasMax) {
      parts.push(t('param.max', { max: def.max }));
    }
    return parts.join(' · ');
  }

  function isDifferentFromDefault(def, inputEl) {
    if (def.type === 'boolean') {
      return Boolean(inputEl.checked) !== Boolean(def.default);
    }
    if (def.type === 'array' || def.type === 'matrix') {
      const raw = inputEl.value.trim();
      if (raw === '') return false;
      if (def.default === undefined || def.default === null) return true;
      return raw !== JSON.stringify(def.default);
    }
    if (def.type === 'string' || def.type === 'select') {
      return inputEl.value !== (def.default !== undefined && def.default !== null ? String(def.default) : '');
    }
    const raw = inputEl.value.trim();
    if (raw === '') {
      if (def.nullable) return def.default !== null && def.default !== undefined;
      return false;
    }
    const num = def.type === 'integer' ? parseInt(raw, 10) : parseFloat(raw);
    if (!Number.isFinite(num)) return true;
    if (def.default === undefined || def.default === null) return true;
    return Math.abs(num - Number(def.default)) > 1e-12;
  }

  function parseMatrixInput(raw) {
    const trimmed = raw.trim();
    if (!trimmed) return { ok: true, omit: true };
    if (trimmed.startsWith('[')) {
      let parsed;
      try {
        parsed = JSON.parse(trimmed);
      } catch (err) {
        return { ok: false, error: err.message };
      }
      if (!Array.isArray(parsed) || parsed.length === 0 || !parsed.every((row) => Array.isArray(row) && row.length > 0)) {
        return { ok: false, error: 'Expected a 2D array' };
      }
      return { ok: true, value: parsed };
    }
    const lines = trimmed.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    if (lines.length === 0) return { ok: true, omit: true };
    const matrix = [];
    for (const line of lines) {
      const tokens = line.split(/[\s,;]+/).filter(Boolean);
      if (tokens.length === 0) return { ok: false, error: 'Empty row' };
      const row = tokens.map((tok) => {
        const num = Number(tok);
        if (!Number.isFinite(num)) return tok;
        return num;
      });
      matrix.push(row);
    }
    const width = matrix[0].length;
    if (!matrix.every((row) => row.length === width)) {
      return { ok: false, error: 'Rows have inconsistent lengths' };
    }
    return { ok: true, value: matrix };
  }

  function parseArrayInput(raw) {
    const trimmed = raw.trim();
    if (!trimmed) return { ok: true, omit: true };
    let parsed;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      return { ok: false, error: err.message };
    }
    if (!Array.isArray(parsed)) {
      return { ok: false, error: 'Expected a JSON array' };
    }
    return { ok: true, value: parsed };
  }

  function renderParamField({ container, def, fieldId: fid, value }) {
    const wrapper = document.createElement('div');
    wrapper.className = 'field';
    wrapper.dataset.param = def.name;
    wrapper.dataset.type = def.type;

    const labelText = ptext(def.label) || def.name;
    const descBase = ptext(def.description) || '';
    const descFull = def.nullable ? (descBase ? `${descBase} ${t('param.nullable')}` : t('param.nullable')) : descBase;
    if (descFull) wrapper.title = descFull;

    const head = document.createElement('div');
    head.className = 'field-head';

    const label = document.createElement('label');
    label.className = 'field-label';
    label.htmlFor = fid;
    label.textContent = labelText;
    head.appendChild(label);

    const metaText = buildMetaText(def);
    if (metaText) {
      const meta = document.createElement('span');
      meta.className = 'field-meta';
      meta.textContent = metaText;
      head.appendChild(meta);
    }

    const resetBtn = document.createElement('button');
    resetBtn.type = 'button';
    resetBtn.className = 'field-reset';
    resetBtn.textContent = '↺';
    resetBtn.title = t('param.reset');
    resetBtn.setAttribute('aria-label', t('param.reset'));
    resetBtn.hidden = true;
    head.appendChild(resetBtn);

    wrapper.appendChild(head);

    const control = document.createElement('div');
    control.className = 'field-control';

    const errEl = document.createElement('p');
    errEl.className = 'field-error';
    errEl.hidden = true;

    let mainInput = null;
    let rangeInput = null;
    let boolStateEl = null;

    const hasValue = value !== undefined;
    const initVal = hasValue ? value : def.default;

    if (def.type === 'function') {
      const note = document.createElement('p');
      note.className = 'field-readonly';
      note.textContent = t('param.function');
      wrapper.appendChild(note);
    } else if (def.type === 'boolean') {
      control.className = 'field-control field-control--bool';
      const sw = document.createElement('label');
      sw.className = 'toggle-switch';
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.id = fid;
      cb.checked = Boolean(initVal);
      const sl = document.createElement('span');
      sl.className = 'toggle-slider';
      sw.appendChild(cb);
      sw.appendChild(sl);

      boolStateEl = document.createElement('span');
      boolStateEl.className = 'bool-state';
      boolStateEl.textContent = cb.checked ? t('param.on') : t('param.off');

      control.appendChild(sw);
      control.appendChild(boolStateEl);
      wrapper.appendChild(control);
      mainInput = cb;

      cb.addEventListener('change', () => {
        boolStateEl.textContent = cb.checked ? t('param.on') : t('param.off');
        resetBtn.hidden = !isDifferentFromDefault(def, cb);
      });
    } else if (def.type === 'array' || def.type === 'matrix') {
      const ta = document.createElement('textarea');
      ta.id = fid;
      ta.className = 'ctrl-textarea';
      ta.rows = def.type === 'matrix' ? 9 : 2;
      ta.placeholder = t('param.jsonPlaceholder');
      if (hasValue && value !== null && value !== '') {
        ta.value = typeof value === 'string' ? value : JSON.stringify(value);
      }
      control.appendChild(ta);
      wrapper.appendChild(control);
      mainInput = ta;

      const validateText = () => {
        const res = def.type === 'matrix' ? parseMatrixInput(ta.value) : parseArrayInput(ta.value);
        if (!res.ok) {
          errEl.textContent = t('param.jsonInvalid', { msg: res.error });
          errEl.hidden = false;
          ta.setAttribute('aria-invalid', 'true');
        } else {
          errEl.textContent = '';
          errEl.hidden = true;
          ta.removeAttribute('aria-invalid');
        }
        resetBtn.hidden = !isDifferentFromDefault(def, ta);
      };
      ta.addEventListener('input', validateText);
      ta.addEventListener('change', validateText);
    } else if (def.type === 'select') {
      const sel = document.createElement('select');
      sel.id = fid;
      sel.className = 'ctrl-select';
      const opts = Array.isArray(def.options) ? def.options : [];
      opts.forEach((optDef) => {
        const o = document.createElement('option');
        o.value = String(optDef.value);
        o.textContent = ptext(optDef.label) || String(optDef.value);
        if (initVal !== undefined && String(optDef.value) === String(initVal)) {
          o.selected = true;
        }
        sel.appendChild(o);
      });
      control.appendChild(sel);
      wrapper.appendChild(control);
      mainInput = sel;

      sel.addEventListener('change', () => {
        resetBtn.hidden = !isDifferentFromDefault(def, sel);
      });
    } else if (def.type === 'string') {
      const inp = document.createElement('input');
      inp.type = 'text';
      inp.id = fid;
      inp.className = 'ctrl-input';
      inp.value = initVal !== undefined && initVal !== null ? String(initVal) : '';
      control.appendChild(inp);
      wrapper.appendChild(control);
      mainInput = inp;

      inp.addEventListener('input', () => {
        resetBtn.hidden = !isDifferentFromDefault(def, inp);
      });
    } else {
      // integer or float
      const step = def.step !== undefined ? def.step : (def.type === 'float' ? 0.01 : 1);
      const hasBounds = def.type === 'float' && Number.isFinite(def.min) && Number.isFinite(def.max);

      const numInp = document.createElement('input');
      numInp.type = 'number';
      numInp.id = fid;
      numInp.className = 'ctrl-input';
      numInp.step = String(step);
      if (Number.isFinite(def.min)) numInp.min = String(def.min);
      if (Number.isFinite(def.max)) numInp.max = String(def.max);
      if (initVal === null) {
        numInp.value = '';
      } else if (initVal !== undefined) {
        numInp.value = String(initVal);
      }

      if (hasBounds) {
        control.className = 'field-control field-control--range';
        rangeInput = document.createElement('input');
        rangeInput.type = 'range';
        rangeInput.className = 'ctrl-range';
        rangeInput.min = String(def.min);
        rangeInput.max = String(def.max);
        rangeInput.step = String(step);
        rangeInput.setAttribute('aria-label', labelText);
        const startNum = Number.isFinite(Number(initVal)) ? Number(initVal) : def.min;
        rangeInput.value = String(clamp(startNum, def.min, def.max));

        rangeInput.addEventListener('input', () => {
          numInp.value = rangeInput.value;
          resetBtn.hidden = !isDifferentFromDefault(def, numInp);
          numInp.dispatchEvent(new Event('input', { bubbles: true }));
        });
        rangeInput.addEventListener('change', () => {
          numInp.value = rangeInput.value;
          numInp.dispatchEvent(new Event('change', { bubbles: true }));
        });
        control.appendChild(rangeInput);
      }

      control.appendChild(numInp);
      wrapper.appendChild(control);
      mainInput = numInp;

      numInp.addEventListener('input', () => {
        const parsed = def.type === 'integer' ? parseInt(numInp.value, 10) : parseFloat(numInp.value);
        if (rangeInput && Number.isFinite(parsed)) {
          rangeInput.value = String(clamp(parsed, def.min, def.max));
        }
        resetBtn.hidden = !isDifferentFromDefault(def, numInp);
      });

      numInp.addEventListener('change', () => {
        const raw = numInp.value.trim();
        if (raw === '') {
          if (!def.nullable) {
            const fallback = def.default !== undefined && def.default !== null ? def.default : (Number.isFinite(def.min) ? def.min : 0);
            numInp.value = String(fallback);
            if (rangeInput) rangeInput.value = String(clamp(fallback, def.min, def.max));
          }
          resetBtn.hidden = !isDifferentFromDefault(def, numInp);
          return;
        }
        const parsed = def.type === 'integer' ? parseInt(raw, 10) : parseFloat(raw);
        if (!Number.isFinite(parsed)) {
          const fallback = def.default !== undefined && def.default !== null ? def.default : 0;
          numInp.value = String(fallback);
          if (rangeInput) rangeInput.value = String(clamp(fallback, def.min, def.max));
          resetBtn.hidden = !isDifferentFromDefault(def, numInp);
          return;
        }
        const clamped = clamp(parsed, def.min, def.max);
        if (clamped !== parsed) {
          numInp.value = String(clamped);
          toast(t('param.clamped', { v: clamped }), 'warning');
        } else if (def.type === 'integer' && String(parsed) !== raw) {
          numInp.value = String(parsed);
        }
        if (rangeInput) rangeInput.value = String(clamp(clamped, def.min, def.max));
        resetBtn.hidden = !isDifferentFromDefault(def, numInp);
      });
    }

    if (mainInput) {
      resetBtn.hidden = !isDifferentFromDefault(def, mainInput);
      resetBtn.addEventListener('click', () => {
        if (def.type === 'boolean') {
          mainInput.checked = Boolean(def.default);
          if (boolStateEl) boolStateEl.textContent = mainInput.checked ? t('param.on') : t('param.off');
        } else if (def.type === 'array' || def.type === 'matrix') {
          mainInput.value = '';
          errEl.textContent = '';
          errEl.hidden = true;
          mainInput.removeAttribute('aria-invalid');
        } else if (def.default === null || def.default === undefined) {
          mainInput.value = '';
        } else {
          mainInput.value = String(def.default);
          if (rangeInput) rangeInput.value = String(clamp(Number(def.default), def.min, def.max));
        }
        resetBtn.hidden = true;
        mainInput.dispatchEvent(new Event('change', { bubbles: true }));
      });
    }

    if (descFull) {
      const descEl = document.createElement('p');
      descEl.className = 'field-desc';
      descEl.textContent = descFull;
      wrapper.appendChild(descEl);
    }

    wrapper.appendChild(errEl);
    container.appendChild(wrapper);
  }

  function readParamField(def, fid) {
    if (def.type === 'function') {
      return { ok: true, omit: def.default === undefined, value: def.default };
    }
    const el = id$(fid);
    if (!el) {
      return { ok: true, omit: def.default === undefined, value: def.default };
    }
    if (def.type === 'boolean') {
      return { ok: true, value: Boolean(el.checked) };
    }
    if (def.type === 'select') {
      return { ok: true, value: el.value };
    }
    if (def.type === 'string') {
      const s = el.value;
      return { ok: true, value: s === '' && def.default !== undefined ? def.default : s };
    }
    if (def.type === 'array' || def.type === 'matrix') {
      const res = def.type === 'matrix' ? parseMatrixInput(el.value) : parseArrayInput(el.value);
      const fieldEl = el.closest('.field');
      const errEl = fieldEl ? fieldEl.querySelector('.field-error') : null;
      if (!res.ok) {
        if (errEl) {
          errEl.textContent = t('param.jsonInvalid', { msg: res.error });
          errEl.hidden = false;
        }
        el.setAttribute('aria-invalid', 'true');
        return { ok: false };
      }
      if (errEl) {
        errEl.textContent = '';
        errEl.hidden = true;
      }
      el.removeAttribute('aria-invalid');
      return res;
    }

    // integer / float
    const raw = el.value.trim();
    if (raw === '') {
      if (def.nullable) return { ok: true, value: null };
      const fallback = def.default !== undefined && def.default !== null ? def.default : (Number.isFinite(def.min) ? def.min : 0);
      return { ok: true, value: fallback };
    }
    const parsed = def.type === 'integer' ? parseInt(raw, 10) : parseFloat(raw);
    if (!Number.isFinite(parsed)) {
      const fallback = def.default !== undefined && def.default !== null ? def.default : 0;
      return { ok: true, value: fallback };
    }
    return { ok: true, value: clamp(parsed, def.min, def.max) };
  }

  function collectParams(pluginId, group, prefix, skipNames) {
    const defs = defsOf(pluginId, group);
    const out = {};
    let hasError = false;
    for (const def of defs) {
      if (skipNames && skipNames.has(def.name)) continue;
      const res = readParamField(def, fieldId(prefix, def.name));
      if (!res.ok) {
        hasError = true;
      } else if (!res.omit) {
        out[def.name] = res.value;
      }
    }
    if (hasError) {
      toast(t('param.fixErrors'), 'error');
      return null;
    }
    return out;
  }

  function readRunInt(elId, fallback) {
    const el = id$(elId);
    if (!el) return fallback;
    const n = parseInt(el.value, 10);
    if (!Number.isFinite(n)) return fallback;
    const min = el.min !== '' ? parseInt(el.min, 10) : NaN;
    const max = el.max !== '' ? parseInt(el.max, 10) : NaN;
    return clamp(n, min, max);
  }

  function updateRunSettingsMeta(prefix, algoIds, problemId) {
    const algos = Array.isArray(algoIds) ? algoIds : [algoIds];
    const probDefs = problemId ? defsOf(problemId, 'problem') : [];
    const probHasSeed = probDefs.some((d) => d.name === 'seed');

    const map = [
      { key: 'seed', input: `${prefix}-seed`, label: `${prefix}-seed-label`, desc: `${prefix}-seed-desc`, info: `${prefix}-seed-info`, fallbackLabel: 'field.seed', fallbackDesc: 'field.seed.desc' },
      { key: 'iterations', input: `${prefix}-iters`, label: `${prefix}-iters-label`, desc: `${prefix}-iters-desc`, info: `${prefix}-iters-info`, fallbackLabel: 'field.iterations', fallbackDesc: 'field.iterations.desc' },
      { key: 'population', input: `${prefix}-pop`, label: `${prefix}-pop-label`, desc: `${prefix}-pop-desc`, info: `${prefix}-pop-info`, fallbackLabel: 'field.population', fallbackDesc: 'field.population.desc' },
      { key: 'fps', input: `${prefix}-fps`, label: `${prefix}-fps-label`, desc: `${prefix}-fps-desc`, info: `${prefix}-fps-info`, fallbackLabel: 'field.fps', fallbackDesc: 'field.fps.desc' },
      { key: 'maxEvaluations', input: `${prefix}-maxevals`, label: `${prefix}-maxevals-label`, desc: `${prefix}-maxevals-desc`, info: `${prefix}-maxevals-info`, fallbackLabel: 'field.maxEvaluations', fallbackDesc: 'field.maxEvaluations.desc' }
    ];

    for (const item of map) {
      const inp = id$(item.input);
      const lbl = id$(item.label);
      const dsc = id$(item.desc);
      const inf = id$(item.info);
      if (!inp || !lbl || !dsc) continue;

      if (item.key === 'fps') {
        lbl.textContent = t('field.fps');
        const txt = t('field.fps.desc');
        dsc.textContent = txt;
        inp.title = txt;
        inp.min = '1';
        inp.max = '60';
        inp.step = '1';
        if (inf) inf.setAttribute('aria-label', t('field.fps'));
        continue;
      }
      if (item.key === 'maxEvaluations') {
        lbl.textContent = t('field.maxEvaluations');
        const txt = t('field.maxEvaluations.desc');
        dsc.textContent = txt;
        inp.title = txt;
        inp.min = '0';
        inp.step = '100';
        if (inf) inf.setAttribute('aria-label', t('field.maxEvaluations'));
        continue;
      }

      let firstDef = null;
      let maxMin = -Infinity;
      let minMax = Infinity;
      for (const aId of algos) {
        if (!aId) continue;
        const cDefs = defsOf(aId, 'common');
        const found = cDefs.find((d) => d.name === item.key);
        if (found) {
          if (!firstDef) firstDef = found;
          if (Number.isFinite(found.min) && found.min > maxMin) maxMin = found.min;
          if (Number.isFinite(found.max) && found.max < minMax) minMax = found.max;
        }
      }

      const labelText = firstDef && firstDef.label ? ptext(firstDef.label) : t(item.fallbackLabel);
      let descText;
      if (item.key === 'seed' && probHasSeed) {
        descText = t('field.seed.descProblem');
      } else {
        descText = firstDef && firstDef.description ? ptext(firstDef.description) : t(item.fallbackDesc);
      }

      lbl.textContent = labelText;
      dsc.textContent = descText;
      inp.title = descText;
      if (inf) inf.setAttribute('aria-label', labelText);

      if (maxMin > -Infinity) inp.min = String(maxMin);
      else inp.removeAttribute('min');
      if (minMax < Infinity) inp.max = String(minMax);
      else inp.removeAttribute('max');
      inp.step = firstDef && firstDef.step !== undefined ? String(firstDef.step) : '1';
    }
  }

  function initRunInfoButtons() {
    document.querySelectorAll('.info-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const targetId = btn.getAttribute('aria-controls');
        const target = id$(targetId);
        if (!target) return;
        const nextOpen = target.hidden;
        target.hidden = !nextOpen;
        btn.setAttribute('aria-expanded', String(nextOpen));
      });
    });

    ['g-seed', 'g-iters', 'g-pop', 'g-fps', 'g-maxevals', 't-seed', 't-iters', 't-pop', 't-fps', 't-maxevals', 'c-seed', 'c-iters', 'c-pop', 'c-fps', 'c-maxevals'].forEach((elId) => {
      const inp = id$(elId);
      if (!inp) return;
      inp.addEventListener('change', () => {
        const parsed = parseInt(inp.value, 10);
        if (!Number.isFinite(parsed)) return;
        const min = inp.min !== '' ? parseInt(inp.min, 10) : NaN;
        const max = inp.max !== '' ? parseInt(inp.max, 10) : NaN;
        const clamped = clamp(parsed, min, max);
        if (clamped !== parsed) {
          inp.value = String(clamped);
          toast(t('param.clamped', { v: clamped }), 'warning');
        }
      });
    });
  }

  // =========================================================================
  // 8. Collapsible Sections
  // =========================================================================
  let sectionState = {};

  function updateSectionHeadTitle(section) {
    const head = section.querySelector(':scope > .side-section-head');
    if (!head) return;
    const isOpen = section.classList.contains('open');
    head.setAttribute('aria-expanded', String(isOpen));
    head.title = t(isOpen ? 'section.collapse' : 'section.expand');
  }

  function updateAllSectionHeadTitles() {
    document.querySelectorAll('.side-section').forEach(updateSectionHeadTitle);
  }

  function setSectionOpen(section, isOpen, persist) {
    section.classList.toggle('open', Boolean(isOpen));
    updateSectionHeadTitle(section);
    if (persist && section.id) {
      const defaultOpen = section.dataset.defaultOpen !== 'false';
      if (Boolean(isOpen) === defaultOpen) {
        delete sectionState[section.id];
      } else {
        sectionState[section.id] = Boolean(isOpen);
      }
      store.setJSON('sections', sectionState);
    }
  }

  function initCollapsibles() {
    const saved = store.getJSON('sections', {});
    sectionState = saved && typeof saved === 'object' ? saved : {};
    document.querySelectorAll('.side-section').forEach((section) => {
      const defaultOpen = section.dataset.defaultOpen !== 'false';
      const initialOpen = Object.prototype.hasOwnProperty.call(sectionState, section.id)
        ? Boolean(sectionState[section.id])
        : defaultOpen;
      setSectionOpen(section, initialOpen, false);

      const head = section.querySelector(':scope > .side-section-head');
      if (head) {
        head.addEventListener('click', () => {
          setSectionOpen(section, !section.classList.contains('open'), true);
        });
      }
    });
  }

  // =========================================================================
  // 9. Per-Tab UI Builders
  // =========================================================================
  function populateSelect(selectEl, pluginsList, preferredId) {
    const prev = preferredId || selectEl.value;
    selectEl.textContent = '';
    const valid = pluginsList.some((pl) => pl.meta.id === prev);
    pluginsList.forEach((pl, idx) => {
      const opt = document.createElement('option');
      opt.value = pl.meta.id;
      opt.textContent = `${pl.meta.shortName} — ${ptext(pl.meta.name)}`;
      if ((valid && pl.meta.id === prev) || (!valid && idx === 0)) {
        opt.selected = true;
      }
      selectEl.appendChild(opt);
    });
  }

  function populateGroupedSelect(selectEl, pluginsList, groupOrder, groupFn, preferredId) {
    const prev = preferredId || selectEl.value;
    selectEl.textContent = '';
    const valid = pluginsList.some((pl) => pl.meta.id === prev);
    const buckets = new Map();
    for (const g of groupOrder) buckets.set(g, []);
    for (const pl of pluginsList) {
      const g = groupFn(pl);
      if (!buckets.has(g)) buckets.set(g, []);
      buckets.get(g).push(pl);
    }
    let firstSelected = false;
    for (const [g, list] of buckets.entries()) {
      if (list.length === 0) continue;
      const og = document.createElement('optgroup');
      og.label = t('group.' + g);
      list.forEach((pl) => {
        const opt = document.createElement('option');
        opt.value = pl.meta.id;
        opt.textContent = `${pl.meta.shortName} — ${ptext(pl.meta.name)}`;
        if ((valid && pl.meta.id === prev) || (!valid && !firstSelected)) {
          opt.selected = true;
          firstSelected = true;
        }
        og.appendChild(opt);
      });
      selectEl.appendChild(og);
    }
  }

  function formatLimits(lim) {
    if (!lim) return '';
    const fmt = (v) => (Array.isArray(v) ? `[${v.join(', ')}]` : String(v));
    return `min: ${fmt(lim.min)}, max: ${fmt(lim.max)}`;
  }

  function renderProblemChips(containerId, probId) {
    const container = id$(containerId);
    if (!container) return;
    container.textContent = '';
    const prob = registry.get(probId);
    if (!prob) return;
    const m = prob.meta;

    const addChip = (text) => {
      const chip = document.createElement('span');
      chip.className = 'chip';
      chip.textContent = text;
      container.appendChild(chip);
    };

    if (m.optimizationType === 'max') addChip(t('chip.max'));
    else if (m.optimizationType === 'min') addChip(t('chip.min'));

    if (typeof m.dimensions === 'number') {
      addChip(t('chip.dims', { n: m.dimensions }));
    } else if (m.dimensions === 'n') {
      addChip(t('chip.dimsN'));
    }

    if (typeof m.theoreticalOptimum === 'number') {
      addChip(t('chip.optimum', { v: m.theoreticalOptimum }));
    } else if (m.theoreticalOptimum === null) {
      addChip(t('chip.optimumUnknown'));
    }

    if (m.defaultLimits) {
      addChip(t('chip.limits', { v: formatLimits(m.defaultLimits) }));
    }
  }

  function sharedCommonParamNames(algoIds) {
    const names = new Set();
    const list = Array.isArray(algoIds) ? algoIds : [algoIds];
    for (const aId of list) {
      if (!aId) continue;
      for (const d of defsOf(aId, 'common')) names.add(d.name);
    }
    return names;
  }

  function renderProblemParams(tabKey, prefix, sectionId, containerId, problemId, algoIds, storedValues) {
    const section = id$(sectionId);
    const container = id$(containerId);
    if (!container) return;
    container.textContent = '';

    const shared = sharedCommonParamNames(algoIds);
    const defs = defsOf(problemId, 'problem').filter((d) => !shared.has(d.name));

    if (defs.length === 0) {
      if (section) section.hidden = true;
      return;
    }
    if (section) section.hidden = false;

    const overrides = (PROBLEM_PARAM_INITIAL_OVERRIDES[tabKey] && PROBLEM_PARAM_INITIAL_OVERRIDES[tabKey][problemId]) || {};
    const saved = storedValues || (state.settings[tabKey] && state.settings[tabKey].problemParamsById && state.settings[tabKey].problemParamsById[problemId]) || {};

    defs.forEach((def) => {
      let initialVal;
      if (Object.prototype.hasOwnProperty.call(saved, def.name)) {
        initialVal = saved[def.name];
      } else if (Object.prototype.hasOwnProperty.call(overrides, def.name)) {
        initialVal = overrides[def.name];
      }
      renderParamField({
        container,
        def,
        fieldId: fieldId(prefix, def.name),
        value: initialVal
      });
    });
  }

  function renderAlgoParams(containerId, prefix, algoId, savedValues) {
    const container = id$(containerId);
    if (!container) return;
    container.textContent = '';
    const defs = defsOf(algoId, 'algorithm');
    if (defs.length === 0) {
      const p = document.createElement('p');
      p.className = 'ctrl-desc';
      p.textContent = t('algo.noParams');
      container.appendChild(p);
      return;
    }
    defs.forEach((def) => {
      const valInit = savedValues && Object.prototype.hasOwnProperty.call(savedValues, def.name)
        ? savedValues[def.name]
        : undefined;
      renderParamField({
        container,
        def,
        fieldId: fieldId(prefix, def.name),
        value: valInit
      });
    });
  }

  // ---- Tab 1 builders ----
  function updateGraphDescriptions() {
    const algo = registry.get(val('g-algo'));
    const prob = registry.get(val('g-problem'));
    if (algo) id$('g-algo-desc').textContent = ptext(algo.meta.description);
    if (prob) id$('g-problem-desc').textContent = ptext(prob.meta.description);
    renderProblemChips('g-problem-chips', val('g-problem'));
    updateRunSettingsMeta('g', val('g-algo'), val('g-problem'));
  }

  function buildGraph(snap) {
    const algoId = (snap && snap.algo) || 'de';
    const probId = (snap && snap.problem) || 'goldsteinprice';
    populateGroupedSelect(id$('g-algo'), REAL_ALGOS, REAL_ALGO_GROUPS, classifyRealAlgo, algoId);
    populateSelect(id$('g-problem'), PROB_2D_LIST, probId);
    const chosenAlgo = val('g-algo');
    const chosenProb = val('g-problem');
    updateGraphDescriptions();
    const algoSaved = snap && snap.algoParams ? snap.algoParams[chosenAlgo] : (state.settings.graph.algoParams && state.settings.graph.algoParams[chosenAlgo]);
    renderAlgoParams('g-algo-params', 'gp', chosenAlgo, algoSaved);
    const probSaved = snap && snap.problemParamsById && snap.problemParamsById[chosenProb] ? snap.problemParamsById[chosenProb] : (snap && snap.problemParams);
    renderProblemParams('graph', 'gpp', 'g-sec-problemParams', 'g-problem-params', chosenProb, chosenAlgo, probSaved);
    renderReferences('graph');
  }

  // ---- Tab 2 builders ----
  function getCheckedTrajectoryAlgos() {
    return Array.from(document.querySelectorAll('.t-algo-cb:checked')).map((cb) => cb.value);
  }

  function updateTrajectoryMeta() {
    const probId = val('t-problem');
    const prob = registry.get(probId);
    if (prob) id$('t-problem-desc').textContent = ptext(prob.meta.description);
    renderProblemChips('t-problem-chips', probId);
    const checked = getCheckedTrajectoryAlgos();
    const badge = id$('t-algo-count');
    if (badge) badge.textContent = String(checked.length);
    updateRunSettingsMeta('t', checked, probId);
  }

  function filterTrajectoryAlgoCheckboxes() {
    const inp = id$('t-algo-filter');
    const q = inp ? inp.value.trim().toLowerCase() : '';
    document.querySelectorAll('#t-algos .algo-group-block').forEach((block) => {
      let visibleCount = 0;
      block.querySelectorAll('label').forEach((lbl) => {
        const hay = (lbl.dataset.search || '').toLowerCase();
        const show = !q || hay.includes(q);
        lbl.hidden = !show;
        if (show) visibleCount++;
      });
      block.hidden = visibleCount === 0;
    });
  }

  function buildTrajectory(snap) {
    const probId = (snap && snap.problem) || 'ackley';
    populateGroupedSelect(id$('t-problem'), PROB_TRAJ_LIST, TRAJ_PROB_GROUPS, classifyTrajProblem, probId);
    const chosenProb = val('t-problem');

    const checkedList = (snap && Array.isArray(snap.algos)) ? snap.algos : DEFAULT_TRAJ_ALGOS;
    const checkedSet = new Set(checkedList);
    const openAccordions = new Set(
      Array.from(document.querySelectorAll('#t-algo-accordions .accordion-header.open')).map((h) => h.dataset.algo)
    );

    const wrap = id$('t-algos');
    const accWrap = id$('t-algo-accordions');
    wrap.textContent = '';
    accWrap.textContent = '';

    const grouped = new Map();
    for (const g of REAL_ALGO_GROUPS) grouped.set(g, []);
    REAL_ALGOS.forEach((pl) => {
      const g = classifyRealAlgo(pl);
      if (!grouped.has(g)) grouped.set(g, []);
      grouped.get(g).push(pl);
    });

    for (const [g, list] of grouped.entries()) {
      if (list.length === 0) continue;
      const block = document.createElement('div');
      block.className = 'algo-group-block';
      const title = document.createElement('p');
      title.className = 'algo-group-title';
      title.textContent = t('group.' + g);
      block.appendChild(title);

      const checksRow = document.createElement('div');
      checksRow.className = 'algo-checks';

      list.forEach((pl) => {
        const a = pl.meta.id;
        const isChecked = checkedSet.has(a);

        const lbl = document.createElement('label');
        lbl.title = `${pl.meta.shortName} — ${ptext(pl.meta.name)}: ${ptext(pl.meta.description)}`;
        lbl.dataset.search = `${a} ${pl.meta.shortName} ${ptext(pl.meta.name)}`;
        const cb = document.createElement('input');
        cb.type = 'checkbox';
        cb.className = 't-algo-cb';
        cb.value = a;
        cb.checked = isChecked;
        lbl.appendChild(cb);
        lbl.appendChild(document.createTextNode(' ' + pl.meta.shortName));
        checksRow.appendChild(lbl);

        const wrapper = document.createElement('div');
        wrapper.id = `t-acc-wrap-${a}`;
        wrapper.hidden = !isChecked;

        const header = document.createElement('button');
        header.type = 'button';
        header.className = 'accordion-header' + (openAccordions.has(a) ? ' open' : '');
        header.dataset.algo = a;
        header.setAttribute('aria-expanded', String(openAccordions.has(a)));
        const nameSpan = document.createElement('span');
        nameSpan.textContent = pl.meta.shortName;
        const arrowSpan = document.createElement('span');
        arrowSpan.className = 'arrow';
        arrowSpan.setAttribute('aria-hidden', 'true');
        arrowSpan.textContent = '▼';
        header.appendChild(nameSpan);
        header.appendChild(arrowSpan);

        const body = document.createElement('div');
        body.className = 'accordion-body' + (openAccordions.has(a) ? ' open' : '');

        header.addEventListener('click', () => {
          const nowOpen = header.classList.toggle('open');
          body.classList.toggle('open', nowOpen);
          header.setAttribute('aria-expanded', String(nowOpen));
        });

        const algoSaved = snap && snap.algoParams && snap.algoParams[a]
          ? snap.algoParams[a]
          : (state.settings.trajectory.algoParams && state.settings.trajectory.algoParams[a]);

        const params = defsOf(a, 'algorithm');
        if (params.length === 0) {
          const emptyP = document.createElement('p');
          emptyP.className = 'ctrl-desc';
          emptyP.textContent = t('algo.noParams');
          body.appendChild(emptyP);
        } else {
          params.forEach((def) => {
            const valInit = algoSaved && Object.prototype.hasOwnProperty.call(algoSaved, def.name)
              ? algoSaved[def.name]
              : undefined;
            renderParamField({
              container: body,
              def,
              fieldId: fieldId(`tp-${a}`, def.name),
              value: valInit
            });
          });
        }

        wrapper.appendChild(header);
        wrapper.appendChild(body);
        accWrap.appendChild(wrapper);
      });

      block.appendChild(checksRow);
      wrap.appendChild(block);
    }

    filterTrajectoryAlgoCheckboxes();

    const probSaved = snap && snap.problemParamsById && snap.problemParamsById[chosenProb]
      ? snap.problemParamsById[chosenProb]
      : (snap && snap.problemParams);
    renderProblemParams('trajectory', 'tpp', 't-sec-problemParams', 't-problem-params', chosenProb, getCheckedTrajectoryAlgos(), probSaved);
    updateTrajectoryMeta();
    renderReferences('trajectory');
  }

  // ---- Tab 3 builders ----
  function checkCategoricalCompat(algoId, probId) {
    if (algoId === 'ga-permutation' && !PERM_PROB_IDS.has(probId)) {
      return t('compat.perm');
    }
    if (algoId === 'acs' && probId !== 'tsp') {
      return t('compat.tsp');
    }
    if (algoId === 'bpso' && !BIN_PROB_IDS.has(probId)) {
      return t('compat.binary');
    }
    return '';
  }

  function updateCategoricalDescriptions() {
    const algoId = val('c-algo');
    const probId = val('c-problem');
    const algo = registry.get(algoId);
    const prob = registry.get(probId);
    if (algo) id$('c-algo-desc').textContent = ptext(algo.meta.description);
    if (prob) id$('c-problem-desc').textContent = ptext(prob.meta.description);
    renderProblemChips('c-problem-chips', probId);
    const warn = id$('c-compat-warn');
    if (warn) {
      const msg = checkCategoricalCompat(algoId, probId);
      warn.textContent = msg;
      warn.hidden = !msg;
    }
    updateRunSettingsMeta('c', algoId, probId);
  }

  function buildCategorical(snap) {
    const algoId = (snap && snap.algo) || 'ga-permutation';
    const probId = (snap && snap.problem) || 'tsp';
    populateSelect(id$('c-algo'), CAT_ALGOS, algoId);
    populateGroupedSelect(id$('c-problem'), PROB_CAT_LIST, CAT_PROB_GROUPS, classifyCatProblem, probId);
    const chosenAlgo = val('c-algo');
    const chosenProb = val('c-problem');
    updateCategoricalDescriptions();
    const algoSaved = snap && snap.algoParams ? snap.algoParams[chosenAlgo] : (state.settings.categorical.algoParams && state.settings.categorical.algoParams[chosenAlgo]);
    renderAlgoParams('c-algo-params', 'cp', chosenAlgo, algoSaved);
    const probSaved = snap && snap.problemParamsById && snap.problemParamsById[chosenProb]
      ? snap.problemParamsById[chosenProb]
      : (snap && snap.problemParams);
    renderProblemParams('categorical', 'cpp', 'c-sec-problemParams', 'c-problem-params', chosenProb, chosenAlgo, probSaved);
    renderReferences('categorical');
  }

  // =========================================================================
  // 10. References, Citations, and BibTeX
  // =========================================================================
  function pluginsForReferences(tabKey) {
    if (tabKey === 'graph') {
      return [registry.get(val('g-algo')), registry.get(val('g-problem'))].filter(Boolean);
    }
    if (tabKey === 'trajectory') {
      const algos = getCheckedTrajectoryAlgos().map((id) => registry.get(id));
      return [...algos, registry.get(val('t-problem'))].filter(Boolean);
    }
    if (tabKey === 'optimizer') {
      return [registry.get(val('o-algo'))].filter(Boolean);
    }
    return [registry.get(val('c-algo')), registry.get(val('c-problem'))].filter(Boolean);
  }

  function formatDisplayAuthors(authors) {
    if (!Array.isArray(authors) || authors.length === 0) return '';
    if (authors.length === 1) return authors[0];
    if (authors.length === 2) return `${authors[0]} & ${authors[1]}`;
    return `${authors.slice(0, -1).join(', ')} & ${authors[authors.length - 1]}`;
  }

  function formatApaAuthor(fullName) {
    const parts = String(fullName || '').trim().split(/\s+/);
    if (parts.length <= 1) return parts[0] || '';
    const surname = parts[parts.length - 1];
    const given = parts.slice(0, -1).join(' ');
    return `${surname}, ${given}`;
  }

  function formatApaAuthors(authors) {
    if (!Array.isArray(authors) || authors.length === 0) return '';
    const formatted = authors.map(formatApaAuthor);
    if (formatted.length === 1) return formatted[0];
    if (formatted.length === 2) return `${formatted[0]}, & ${formatted[1]}`;
    return `${formatted.slice(0, -1).join(', ')}, & ${formatted[formatted.length - 1]}`;
  }

  function formatApaCitation(ref) {
    const authors = formatApaAuthors(ref.authors);
    const year = ref.year !== undefined ? `(${ref.year})` : '';
    const title = ref.title || '';
    const venue = ref.venue ? ` ${ref.venue}.` : '';
    const doi = ref.doi ? ` https://doi.org/${ref.doi}` : '';
    return `${authors} ${year}. ${title}.${venue}${doi}`.replace(/\s+/g, ' ').trim();
  }

  function escapeBibValue(str) {
    return String(str || '')
      .replace(/\\/g, '\\textbackslash{}')
      .replace(/&/g, '\\&')
      .replace(/%/g, '\\%')
      .replace(/\$/g, '\\$')
      .replace(/#/g, '\\#')
      .replace(/_/g, '\\_');
  }

  function inferBibType(venue) {
    const v = String(venue || '').toLowerCase();
    if (/(proceedings|conference|congress|workshop|symposium)/.test(v)) {
      return { type: 'inproceedings', field: 'booktitle' };
    }
    if (v.includes('pp.')) {
      return { type: 'incollection', field: 'booktitle' };
    }
    if (/(press|publisher|springer|elsevier|wiley|heidelberg)/.test(v)) {
      return { type: 'book', field: 'publisher' };
    }
    return { type: 'article', field: 'journal' };
  }

  function bibBaseKey(ref) {
    const first = Array.isArray(ref.authors) && ref.authors.length ? ref.authors[0] : 'unknown';
    const parts = String(first).trim().split(/\s+/);
    const surname = parts[parts.length - 1] || 'unknown';
    const cleanSurname = surname
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .toLowerCase()
      .replace(/[^a-z0-9]/g, '');
    return `${cleanSurname || 'ref'}${ref.year || ''}`;
  }

  function formatBibEntry(ref, key) {
    const { type, field } = inferBibType(ref.venue);
    const authors = Array.isArray(ref.authors) ? ref.authors.map(escapeBibValue).join(' and ') : '';
    const rows = [
      ['author', `{${authors}}`],
      ['title', `{{${escapeBibValue(ref.title)}}}`],
      [field, `{${escapeBibValue(ref.venue)}}`],
      ['year', `{${ref.year !== undefined ? String(ref.year) : ''}}`],
      ['doi', `{${ref.doi || ''}}`]
    ];
    const maxLen = Math.max(...rows.map(([k]) => k.length));
    const lines = rows.map(([k, v], idx) => {
      const comma = idx < rows.length - 1 ? ',' : '';
      return `  ${k.padEnd(maxLen, ' ')} = ${v}${comma}`;
    });
    return `@${type}{${key},\n${lines.join('\n')}\n}`;
  }

  function formatBibTeX(refs) {
    const usedKeys = new Map();
    const entries = refs.map((ref) => {
      const base = bibBaseKey(ref);
      let key = base;
      if (usedKeys.has(base)) {
        const count = usedKeys.get(base);
        usedKeys.set(base, count + 1);
        key = base + String.fromCharCode(96 + count); // a, b, c...
      } else {
        usedKeys.set(base, 1);
      }
      return formatBibEntry(ref, key);
    });
    return entries.join('\n\n');
  }

  function collectCitableReferences(tabKey) {
    const plugins = pluginsForReferences(tabKey);
    const seen = new Set();
    const citable = [];
    let skippedRetracted = 0;

    for (const pl of plugins) {
      const refs = Array.isArray(pl.meta.references) ? pl.meta.references : [];
      for (const ref of refs) {
        const doiKey = String(ref.doi || `${ref.title}|${ref.year}`).toLowerCase();
        if (seen.has(doiKey)) continue;
        seen.add(doiKey);
        if (ref.retracted) {
          skippedRetracted++;
        } else {
          citable.push(ref);
        }
      }
    }
    return { citable, skippedRetracted };
  }

  function buildRefItem(ref) {
    const li = document.createElement('li');
    li.className = 'ref-item' + (ref.retracted ? ' ref-item--retracted' : '');
    if (ref.role) li.dataset.role = ref.role;

    const roleKey = {
      original: 'ref.original',
      source: 'ref.source',
      alternative: 'ref.alternative',
      related: 'ref.related'
    }[ref.role] || 'ref.related';

    const roleBadge = document.createElement('span');
    roleBadge.className = `ref-role ref-role--${ref.role || 'related'}`;
    roleBadge.textContent = t(roleKey);
    li.appendChild(roleBadge);

    if (ref.retracted) {
      const retBadge = document.createElement('span');
      retBadge.className = 'ref-role ref-role--retracted';
      retBadge.textContent = t('ref.retracted');
      li.appendChild(retBadge);
    }

    const textSpan = document.createElement('span');
    textSpan.className = 'ref-text';

    const authStr = formatDisplayAuthors(ref.authors);
    const yearStr = ref.year !== undefined ? ` (${ref.year}). ` : '. ';
    textSpan.appendChild(document.createTextNode(authStr + yearStr));

    if (ref.doi) {
      const link = document.createElement('a');
      link.className = 'ref-link';
      link.href = `https://doi.org/${encodeURI(ref.doi)}`;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      link.textContent = ref.title || ref.doi;
      textSpan.appendChild(link);
    } else {
      textSpan.appendChild(document.createTextNode(ref.title || ''));
    }

    textSpan.appendChild(document.createTextNode('. '));

    if (ref.venue) {
      const em = document.createElement('em');
      em.textContent = ref.venue;
      textSpan.appendChild(em);
    }

    if (ref.retracted && ref.retractionDoi) {
      const retLink = document.createElement('a');
      retLink.className = 'ref-retraction-link';
      retLink.href = `https://doi.org/${encodeURI(ref.retractionDoi)}`;
      retLink.target = '_blank';
      retLink.rel = 'noopener noreferrer';
      retLink.textContent = t('ref.retractionNotice');
      textSpan.appendChild(retLink);
    }

    li.appendChild(textSpan);
    return li;
  }

  function showManualCopyDialog(text) {
    const dlg = id$('copy-dialog');
    const ta = id$('copy-textarea');
    if (!dlg || !ta) return;
    ta.value = text;
    if (typeof dlg.showModal === 'function') {
      dlg.showModal();
    } else {
      dlg.setAttribute('open', '');
    }
    ta.focus();
    ta.select();
  }

  async function copyCitations(tabKey) {
    const { citable, skippedRetracted } = collectCitableReferences(tabKey);
    if (citable.length === 0) {
      toast(t('msg.nothingToCopy'), 'warning');
      return;
    }
    const text = citable.map(formatApaCitation).join('\n');

    let copied = false;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      try {
        await navigator.clipboard.writeText(text);
        copied = true;
      } catch (e) { /* fall through */ }
    }
    if (!copied) {
      try {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.focus();
        ta.select();
        copied = document.execCommand('copy');
        document.body.removeChild(ta);
      } catch (e) { /* fall through */ }
    }

    if (copied) {
      if (skippedRetracted > 0) {
        toast(t('msg.copiedSkipped', { n: citable.length, m: skippedRetracted }), 'success');
      } else {
        toast(t('msg.copied', { n: citable.length }), 'success');
      }
    } else {
      toast(t('msg.copyFailed'), 'warning');
      showManualCopyDialog(text);
    }
  }

  function downloadBib(tabKey) {
    const { citable } = collectCitableReferences(tabKey);
    if (citable.length === 0) {
      toast(t('msg.nothingToCopy'), 'warning');
      return;
    }
    const iso = new Date().toISOString();
    const header = `% Generated by ANMetaL Visualizer on ${iso}. Entry types are inferred from the venue; review before use.\n\n`;
    const content = header + formatBibTeX(citable) + '\n';
    const blob = new Blob([content], { type: 'application/x-bibtex;charset=utf-8' });
    saveAs(blob, `anmetal_references_${tabKey}.bib`);
    toast(t('msg.bibSaved', { n: citable.length }), 'success');
  }

  function renderReferences(tabKey) {
    const prefix = tabKey === 'graph' ? 'g' : tabKey === 'trajectory' ? 't' : tabKey === 'optimizer' ? 'o' : 'c';
    const container = id$(`${prefix}-references`);
    const countBadge = id$(`${prefix}-ref-count`);
    if (!container) return;
    container.textContent = '';

    const plugins = pluginsForReferences(tabKey);
    let totalCount = 0;

    plugins.forEach((pl) => {
      const group = document.createElement('div');
      group.className = 'ref-group';

      const title = document.createElement('h4');
      title.className = 'ref-group-title';
      title.appendChild(document.createTextNode(pl.meta.shortName));
      const fullSpan = document.createElement('span');
      fullSpan.textContent = ptext(pl.meta.name);
      title.appendChild(fullSpan);
      group.appendChild(title);

      const refs = Array.isArray(pl.meta.references) ? pl.meta.references : [];
      totalCount += refs.length;
      if (refs.length === 0) {
        const p = document.createElement('p');
        p.className = 'ref-none';
        p.textContent = t('ref.none');
        group.appendChild(p);
      } else {
        const ol = document.createElement('ol');
        ol.className = 'ref-list';
        refs.forEach((ref) => ol.appendChild(buildRefItem(ref)));
        group.appendChild(ol);
      }

      container.appendChild(group);
    });

    if (countBadge) countBadge.textContent = String(totalCount);

    const { citable } = collectCitableReferences(tabKey);
    const actions = document.createElement('div');
    actions.className = 'ref-actions';

    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'btn btn-outline btn-sm';
    copyBtn.textContent = t('ref.copy');
    copyBtn.disabled = citable.length === 0;
    copyBtn.addEventListener('click', () => {
      copyCitations(tabKey);
      copyBtn.blur();
    });

    const bibBtn = document.createElement('button');
    bibBtn.type = 'button';
    bibBtn.className = 'btn btn-outline btn-sm';
    bibBtn.textContent = t('ref.bib');
    bibBtn.title = t('ref.bibNote');
    bibBtn.disabled = citable.length === 0;
    bibBtn.addEventListener('click', () => {
      downloadBib(tabKey);
      bibBtn.blur();
    });

    actions.appendChild(copyBtn);
    actions.appendChild(bibBtn);
    container.appendChild(actions);
  }

  // =========================================================================
  // 11. Shared Playback Transport
  // =========================================================================
  const transports = {};

  function createTransport({ prefix, fpsInput, frameCount, renderFrame, labelFor }) {
    let interval = null;
    const slider = id$(`${prefix}-slider`);
    const label = id$(`${prefix}-slider-label`);
    const playBtn = id$(`${prefix}-play`);
    const stopBtn = id$(`${prefix}-stop`);
    const exportBtns = [id$(`${prefix}-dl-zip`), id$(`${prefix}-dl-webm`), id$(`${prefix}-dl-mp4`)];

    function sync() {
      const total = frameCount();
      const idx = parseInt(slider.value, 10) || 0;
      if (total > 0) {
        label.textContent = labelFor(idx, total);
      } else {
        label.textContent = '0 / 0';
      }
      syncMobileBar();
    }

    function stop() {
      if (interval) {
        clearInterval(interval);
        interval = null;
      }
      syncMobileBar();
    }

    function play() {
      const total = frameCount();
      if (total <= 0) return;
      stop();
      const fps = readRunInt(fpsInput, 10) || 10;
      let idx = parseInt(slider.value, 10) || 0;
      interval = setInterval(() => {
        const curTotal = frameCount();
        if (curTotal <= 0) {
          stop();
          return;
        }
        idx = (idx + 1) % curTotal;
        slider.value = String(idx);
        renderFrame(idx);
        sync();
      }, 1000 / fps);
      syncMobileBar();
    }

    function toggle() {
      if (interval) stop();
      else play();
    }

    function step(delta) {
      const total = frameCount();
      if (total <= 0) return;
      stop();
      const cur = parseInt(slider.value, 10) || 0;
      const next = clamp(cur + delta, 0, total - 1);
      slider.value = String(next);
      renderFrame(next);
      sync();
    }

    function goTo(targetIdx) {
      const total = frameCount();
      if (total <= 0) return;
      stop();
      const next = clamp(targetIdx, 0, total - 1);
      slider.value = String(next);
      renderFrame(next);
      sync();
    }

    function setFrames(n, startIdx) {
      stop();
      const hasFrames = n > 0;
      slider.min = '0';
      slider.max = String(hasFrames ? n - 1 : 0);
      slider.value = String(hasFrames ? clamp(startIdx || 0, 0, n - 1) : 0);
      slider.disabled = !hasFrames;
      playBtn.disabled = !hasFrames;
      stopBtn.disabled = !hasFrames;
      exportBtns.forEach((b) => { if (b) b.disabled = !hasFrames; });
      if (hasFrames) {
        renderFrame(parseInt(slider.value, 10));
      }
      sync();
    }

    slider.addEventListener('input', () => {
      const idx = parseInt(slider.value, 10) || 0;
      renderFrame(idx);
      sync();
    });

    playBtn.addEventListener('click', () => {
      play();
      playBtn.blur();
    });

    stopBtn.addEventListener('click', () => {
      stop();
      stopBtn.blur();
    });

    return {
      setFrames,
      step,
      goTo,
      play,
      stop,
      toggle,
      sync,
      isPlaying: () => Boolean(interval)
    };
  }

  // =========================================================================
  // Stat Strip Helper
  // =========================================================================
  function renderStatStrip(containerId, items, legendItems) {
    const container = id$(containerId);
    if (!container) return;
    container.textContent = '';

    items.forEach(([label, value]) => {
      const cell = document.createElement('div');
      cell.className = 'stat';
      const lbl = document.createElement('span');
      lbl.className = 'stat-label';
      lbl.textContent = label;
      const valEl = document.createElement('span');
      valEl.className = 'stat-value';
      valEl.textContent = String(value);
      cell.appendChild(lbl);
      cell.appendChild(valEl);
      container.appendChild(cell);
    });

    if (legendItems && legendItems.length) {
      const legend = document.createElement('div');
      legend.className = 'stat-legend';
      legendItems.forEach(({ color, name, value }) => {
        const item = document.createElement('span');
        item.className = 'stat-legend-item';
        const dot = document.createElement('span');
        dot.className = 'stat-dot';
        dot.style.backgroundColor = color;
        item.appendChild(dot);
        item.appendChild(document.createTextNode(`${name}: ${value}`));
        legend.appendChild(item);
      });
      container.appendChild(legend);
    }
  }

  // =========================================================================
  // 12. Tab 1: Iteration Graph
  // =========================================================================
  let gHistory = [];
  let gChart = null;
  let gColors = [];
  let gLastProblem = null;
  let gLastAlgoId = 'abc';
  let gLastProbId = 'goldsteinprice';
  let gLastSeed = 0;
  let gLastPop = 30;

  const canvasBgPlugin = {
    id: 'canvasBg',
    beforeDraw(chart) {
      const { ctx, width, height } = chart;
      ctx.save();
      ctx.globalCompositeOperation = 'destination-over';
      ctx.fillStyle = cssVar('--canvas-bg') || '#ffffff';
      ctx.fillRect(0, 0, width, height);
      ctx.restore();
    }
  };

  const heatmapPlugin = {
    id: 'heatmapOverlay',
    beforeDraw(chart) {
      if (!chart._heatmapData) return;
      const { ctx, chartArea, scales } = chart;
      if (!chartArea) return;
      const hd = chart._heatmapData;
      ctx.save();
      ctx.globalAlpha = hd.opacity;
      ctx.globalCompositeOperation = 'source-over';
      for (const pt of hd.points) {
        const px = scales.x.getPixelForValue(pt.x);
        const py = scales.y.getPixelForValue(pt.y);
        if (
          px < chartArea.left - hd.brushPx ||
          px > chartArea.right + hd.brushPx ||
          py < chartArea.top - hd.brushPx ||
          py > chartArea.bottom + hd.brushPx
        ) {
          continue;
        }
        const grad = ctx.createRadialGradient(px, py, 0, px, py, hd.brushPx);
        const [r, g, b] = pt.rgb;
        grad.addColorStop(0, `rgba(${r},${g},${b},1)`);
        grad.addColorStop(0.5, `rgba(${r},${g},${b},0.5)`);
        grad.addColorStop(1, `rgba(${r},${g},${b},0)`);
        ctx.fillStyle = grad;
        ctx.fillRect(px - hd.brushPx, py - hd.brushPx, hd.brushPx * 2, hd.brushPx * 2);
      }
      ctx.restore();
    }
  };

  let threeRenderer = null;
  let threeCamera = null;
  let threeSceneObj = null;
  let threeResizeObserver = null;

  function init3D() {
    const container = id$('chart3d-container');
    if (threeRenderer) {
      container.textContent = '';
    }
    const w = container.clientWidth || 600;
    const h = container.clientHeight || 500;
    threeSceneObj = new THREE.Scene();
    threeSceneObj.background = new THREE.Color(cssVar('--scene-bg') || '#f1f5f9');
    threeCamera = new THREE.PerspectiveCamera(50, w / h, 0.1, 1000);
    threeCamera.position.set(30, 30, 30);
    threeCamera.lookAt(0, 0, 0);
    threeRenderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    threeRenderer.setSize(w, h);
    container.appendChild(threeRenderer.domElement);

    threeSceneObj.add(new THREE.AmbientLight(0x404040, 2));
    const dirLight = new THREE.DirectionalLight(0xffffff, 1);
    dirLight.position.set(10, 20, 10);
    threeSceneObj.add(dirLight);

    let isDragging = false;
    let prevX = 0;
    let prevY = 0;
    threeRenderer.domElement.addEventListener('mousedown', (e) => {
      isDragging = true;
      prevX = e.clientX;
      prevY = e.clientY;
    });
    window.addEventListener('mouseup', () => {
      isDragging = false;
    });
    threeRenderer.domElement.addEventListener('mousemove', (e) => {
      if (!isDragging) return;
      const spherical = new THREE.Spherical().setFromVector3(threeCamera.position);
      spherical.theta -= (e.clientX - prevX) * 0.01;
      spherical.phi = Math.max(0.1, Math.min(Math.PI - 0.1, spherical.phi - (e.clientY - prevY) * 0.01));
      threeCamera.position.setFromSpherical(spherical);
      threeCamera.lookAt(0, 0, 0);
      prevX = e.clientX;
      prevY = e.clientY;
      threeRenderer.render(threeSceneObj, threeCamera);
    });
    threeRenderer.domElement.addEventListener('wheel', (e) => {
      const spherical = new THREE.Spherical().setFromVector3(threeCamera.position);
      spherical.radius = Math.max(5, spherical.radius + e.deltaY * 0.05);
      threeCamera.position.setFromSpherical(spherical);
      threeCamera.lookAt(0, 0, 0);
      threeRenderer.render(threeSceneObj, threeCamera);
      e.preventDefault();
    }, { passive: false });

    if (typeof ResizeObserver !== 'undefined' && !threeResizeObserver) {
      threeResizeObserver = new ResizeObserver(() => {
        if (!threeRenderer || !threeCamera || !threeSceneObj) return;
        const nw = container.clientWidth;
        const nh = container.clientHeight;
        if (nw > 0 && nh > 0) {
          threeRenderer.setSize(nw, nh);
          threeCamera.aspect = nw / nh;
          threeCamera.updateProjectionMatrix();
          threeRenderer.render(threeSceneObj, threeCamera);
        }
      });
      threeResizeObserver.observe(container);
    }
  }

  function resolve2DLimits(limits) {
    const minX = Array.isArray(limits.min) ? limits.min[0] : limits.min;
    const minY = Array.isArray(limits.min) ? limits.min[1] : limits.min;
    const maxX = Array.isArray(limits.max) ? limits.max[0] : limits.max;
    const maxY = Array.isArray(limits.max) ? limits.max[1] : limits.max;
    return { minX, minY, maxX, maxY };
  }

  function render2D(idx, limits, traces, algoLabel, probLabel) {
    const d = gHistory[idx];
    const { minX, minY, maxX, maxY } = resolve2DLimits(limits);
    const datasets = [];
    for (let i = 0; i < d.points.length; i++) {
      const color = gColors[i % gColors.length];
      const ds = {
        label: `P${i}`,
        data: [{ x: d.points[i][0], y: d.points[i][1] }],
        backgroundColor: color,
        borderColor: color,
        pointRadius: 5,
        pointStyle: 'star',
        showLine: false
      };
      if (traces === 'all') {
        const tracePts = [];
        for (let j = 0; j <= idx; j++) {
          const pt = gHistory[j].points[i];
          if (pt) tracePts.push({ x: pt[0], y: pt[1] });
        }
        if (tracePts.length > 1) {
          datasets.push({ label: `_trace_${i}`, data: tracePts, borderColor: color, borderWidth: 1, pointRadius: 0, showLine: true, tension: 0 });
        }
      } else if (traces === 'smooth') {
        const tracePts = [];
        for (let j = 0; j <= idx; j++) {
          const pt = gHistory[j].points[i];
          if (pt) tracePts.push({ x: pt[0], y: pt[1] });
        }
        if (tracePts.length > 1) {
          datasets.push({ label: `_trace_${i}`, data: tracePts, borderColor: color, borderWidth: 1.5, pointRadius: 0, showLine: true, tension: 0.4 });
        }
      } else if (idx > 0) {
        const prev = gHistory[idx - 1].points[i];
        if (prev) {
          datasets.push({
            label: `_line_${i}`,
            data: [{ x: prev[0], y: prev[1] }, { x: d.points[i][0], y: d.points[i][1] }],
            borderColor: color,
            borderWidth: 1,
            pointRadius: 0,
            showLine: true,
            borderDash: [4, 4]
          });
        }
      }
      datasets.push(ds);
    }

    if (gChart) gChart.destroy();
    const ctx = id$('g-chart2d').getContext('2d');
    gChart = new Chart(ctx, {
      type: 'scatter',
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          x: {
            min: minX,
            max: maxX,
            title: { display: true, text: t('chart.axis.x') }
          },
          y: {
            min: minY,
            max: maxY,
            title: { display: true, text: t('chart.axis.y') }
          }
        },
        plugins: {
          title: {
            display: true,
            text: t('chart.graphTitle', { algo: algoLabel, problem: probLabel, i: d.iteration }),
            font: { size: 14 }
          },
          legend: { display: false },
          tooltip: { enabled: true }
        }
      }
    });

    if (id$('g-heatmap-toggle').checked) {
      const brushSize = parseFloat(id$('g-heatmap-brush').value) || 0.5;
      const cStart = hexToRgb(id$('g-heatmap-cstart').value);
      const cEnd = hexToRgb(id$('g-heatmap-cend').value);
      const hmOpacity = parseFloat(id$('g-heatmap-opacity').value) || 0.4;
      const slope = parseFloat(id$('g-heatmap-slope').value) || 0.5;
      const slopeExp = Math.log(0.5) / Math.log(Math.max(0.01, Math.min(0.99, slope)));
      const allFits = gHistory.flatMap((h) => h.fitnesses);
      const fMin = Math.min(...allFits);
      const fMax = Math.max(...allFits);
      const fRange = fMax - fMin || 1;
      const xRange = maxX - minX;
      const yRange = maxY - minY;
      const brushPx = (brushSize / Math.max(xRange, yRange)) * (gChart.chartArea ? gChart.chartArea.width : 500) || 30;
      const heatPts = [];
      for (let fi = 0; fi <= idx; fi++) {
        const hd = gHistory[fi];
        for (let pi = 0; pi < hd.points.length; pi++) {
          const ratio = (hd.fitnesses[pi] - fMin) / fRange;
          const tAdj = Math.pow(Math.max(0, Math.min(1, ratio)), slopeExp);
          heatPts.push({ x: hd.points[pi][0], y: hd.points[pi][1], rgb: lerpColor(cStart, cEnd, tAdj) });
        }
      }
      gChart._heatmapData = { points: heatPts, opacity: hmOpacity, brushPx: Math.max(5, brushPx) };
    } else {
      gChart._heatmapData = null;
    }
    gChart.update('none');
  }

  function render3D(idx, limits, traces) {
    if (!threeRenderer) init3D();
    threeSceneObj.background = new THREE.Color(cssVar('--scene-bg') || '#f1f5f9');
    const container = id$('chart3d-container');
    if (container.clientWidth > 0 && container.clientHeight > 0) {
      threeRenderer.setSize(container.clientWidth, container.clientHeight);
      threeCamera.aspect = container.clientWidth / container.clientHeight;
      threeCamera.updateProjectionMatrix();
    }

    while (threeSceneObj.children.length > 2) {
      threeSceneObj.remove(threeSceneObj.children[threeSceneObj.children.length - 1]);
    }
    const d = gHistory[idx];
    const { minX, minY, maxX, maxY } = resolve2DLimits(limits);
    const xRange = maxX - minX || 1;
    const yRange = maxY - minY || 1;
    const allFits = gHistory.flatMap((h) => h.fitnesses);
    const fMin = Math.min(...allFits);
    const fMax = Math.max(...allFits);
    const fRange = fMax - fMin || 1;
    const scale = 20;

    for (let i = 0; i < d.points.length; i++) {
      const colorStr = gColors[i % gColors.length];
      const threeColor = new THREE.Color(colorStr);
      const px = ((d.points[i][0] - minX) / xRange - 0.5) * scale;
      const py = ((d.points[i][1] - minY) / yRange - 0.5) * scale;
      const pz = ((d.fitnesses[i] - fMin) / fRange - 0.5) * scale;
      const mesh = new THREE.Mesh(
        new THREE.SphereGeometry(0.3, 8, 8),
        new THREE.MeshPhongMaterial({ color: threeColor })
      );
      mesh.position.set(px, pz, py);
      threeSceneObj.add(mesh);

      if (traces !== 'none') {
        const pts = [];
        const startJ = traces === 'smooth' ? Math.max(0, idx - 10) : 0;
        for (let j = startJ; j <= idx; j++) {
          const hp = gHistory[j].points[i];
          const hf = gHistory[j].fitnesses[i];
          if (!hp || hf === undefined) continue;
          pts.push(new THREE.Vector3(
            ((hp[0] - minX) / xRange - 0.5) * scale,
            ((hf - fMin) / fRange - 0.5) * scale,
            ((hp[1] - minY) / yRange - 0.5) * scale
          ));
        }
        if (pts.length > 1) {
          threeSceneObj.add(new THREE.Line(
            new THREE.BufferGeometry().setFromPoints(pts),
            new THREE.LineBasicMaterial({ color: threeColor, transparent: true, opacity: 0.5 })
          ));
        }
      } else if (idx > 0) {
        const prev = gHistory[idx - 1].points[i];
        const pf = gHistory[idx - 1].fitnesses[i];
        if (prev && pf !== undefined) {
          threeSceneObj.add(new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([
              new THREE.Vector3(
                ((prev[0] - minX) / xRange - 0.5) * scale,
                ((pf - fMin) / fRange - 0.5) * scale,
                ((prev[1] - minY) / yRange - 0.5) * scale
              ),
              new THREE.Vector3(px, pz, py)
            ]),
            new THREE.LineBasicMaterial({ color: threeColor, transparent: true, opacity: 0.7 })
          ));
        }
      }
    }
    threeSceneObj.add(new THREE.AxesHelper(scale));

    if (id$('g-heatmap-toggle').checked) {
      const cStart = hexToRgb(id$('g-heatmap-cstart').value);
      const cEnd = hexToRgb(id$('g-heatmap-cend').value);
      const brushSize = parseFloat(id$('g-heatmap-brush').value) || 0.5;
      const hmOpacity = parseFloat(id$('g-heatmap-opacity').value) || 0.4;
      const slope = parseFloat(id$('g-heatmap-slope').value) || 0.5;
      const slopeExp = Math.log(0.5) / Math.log(Math.max(0.01, Math.min(0.99, slope)));
      const brushScale = (brushSize / Math.max(xRange, yRange)) * scale;
      const heatGeo = new THREE.PlaneGeometry(brushScale * 2, brushScale * 2);
      for (let fi = 0; fi <= idx; fi++) {
        const hd = gHistory[fi];
        for (let pi = 0; pi < hd.points.length; pi++) {
          const ratio = (hd.fitnesses[pi] - fMin) / fRange;
          const rgb = lerpColor(cStart, cEnd, Math.pow(Math.max(0, Math.min(1, ratio)), slopeExp));
          const hMesh = new THREE.Mesh(heatGeo, new THREE.MeshBasicMaterial({
            color: new THREE.Color(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255),
            transparent: true,
            opacity: hmOpacity * 0.6,
            side: THREE.DoubleSide
          }));
          hMesh.rotation.x = -Math.PI / 2;
          hMesh.position.set(
            ((hd.points[pi][0] - minX) / xRange - 0.5) * scale,
            -scale * 0.5,
            ((hd.points[pi][1] - minY) / yRange - 0.5) * scale
          );
          threeSceneObj.add(hMesh);
        }
      }
    }
    threeRenderer.render(threeSceneObj, threeCamera);
  }

  function gRenderFrame(idx) {
    if (idx < 0 || idx >= gHistory.length) return;
    const d = gHistory[idx];
    const is3d = val('g-plottype') === '3d';
    const algoPlugin = registry.get(gLastAlgoId) || registry.get(val('g-algo'));
    const probPlugin = registry.get(gLastProbId) || registry.get(val('g-problem'));
    const traces = val('g-traces');
    const limits = gLastProblem.limits;

    const opt = probPlugin.meta.theoreticalOptimum;
    const optStr = typeof opt === 'number' ? String(opt) : '—';
    const stats = [
      [t('result.iteration'), d.iteration],
      [t('result.bestFitness'), formatNumber(d.bestFitness, 6)],
      [t('result.optimum'), optStr],
      [t('result.gap'), formatGap(d.bestFitness, opt)]
    ];
    if (typeof d.evaluations === 'number') {
      stats.push([t('result.evaluations'), d.evaluations]);
    }
    stats.push(
      [t('result.algorithm'), algoPlugin.meta.shortName],
      [t('result.problem'), probPlugin.meta.shortName]
    );
    renderStatStrip('g-stats', stats);

    if (is3d) {
      id$('g-chart2d').style.display = 'none';
      id$('chart3d-container').style.display = 'block';
      render3D(idx, limits, traces);
    } else {
      id$('g-chart2d').style.display = 'block';
      id$('chart3d-container').style.display = 'none';
      render2D(idx, limits, traces, algoPlugin.meta.shortName, probPlugin.meta.shortName);
    }
  }

  function setBusy(btn, busy, busyKey, idleKey) {
    if (!btn) return;
    btn.disabled = busy;
    if (busy) {
      btn.setAttribute('aria-busy', 'true');
      btn.textContent = t(busyKey);
    } else {
      btn.removeAttribute('aria-busy');
      btn.textContent = t(idleKey);
    }
  }

  function runGraph() {
    if (transports.graph) transports.graph.stop();
    const algoId = val('g-algo');
    const probId = val('g-problem');
    const seed = readRunInt('g-seed', 0);
    const iters = readRunInt('g-iters', 50);
    const pop = readRunInt('g-pop', 30);
    const maxEvals = readRunInt('g-maxevals', 0);

    const algoParams = collectParams(algoId, 'algorithm', 'gp');
    if (algoParams === null) return;
    const shared = sharedCommonParamNames(algoId);
    const probParams = collectParams(probId, 'problem', 'gpp', shared);
    if (probParams === null) return;
    if (defsOf(probId, 'problem').some((d) => shared.has(d.name) && d.name === 'seed')) {
      probParams.seed = seed;
    }

    const runBtn = id$('g-run');
    setBusy(runBtn, true, 'run.running', 'run');
    id$('g-progress').style.width = '0%';

    setTimeout(() => {
      try {
        const probPlugin = registry.getGoldStandard(probId);
        const algoPlugin = registry.getMetaheuristic(algoId);
        gLastProblem = Object.keys(probParams).length ? probPlugin.create(probParams) : probPlugin.create();
        gLastAlgoId = algoId;
        gLastProbId = probId;
        gLastSeed = seed;

        gHistory = [];
        const runOpts = {
          iterations: iters,
          population: pop,
          seed,
          ...algoParams
        };
        if (maxEvals > 0) runOpts.maxEvaluations = maxEvals;
        const gen = algoPlugin.runYielded(gLastProblem, runOpts);
        for (const result of gen) {
          gHistory.push(result);
          id$('g-progress').style.width = Math.min(100, (gHistory.length / (iters + 2)) * 100) + '%';
        }

        const maxPop = Math.max(pop, 1, ...gHistory.map((h) => (h.points ? h.points.length : 0)));
        gLastPop = maxPop;
        gColors = seededColors(seed, maxPop);
        id$('g-empty').hidden = true;
        id$('g-chart-area').hidden = false;
        transports.graph.setFrames(gHistory.length, 0);
        toast(t('msg.runDone', { n: gHistory.length }), 'success');
      } catch (e) {
        toast(t('msg.error', { msg: e.message }), 'error');
        console.error(e);
      }
      setBusy(runBtn, false, 'run.running', 'run');
      id$('g-progress').style.width = '100%';
    }, 50);
  }

  async function gCaptureAllFrames() {
    const is3d = val('g-plottype') === '3d';
    const frames = [];
    const origIdx = parseInt(id$('g-slider').value, 10) || 0;
    for (let i = 0; i < gHistory.length; i++) {
      gRenderFrame(i);
      await new Promise((r) => setTimeout(r, 20));
      frames.push(is3d ? threeRenderer.domElement.toDataURL('image/png') : gChart.toBase64Image());
    }
    gRenderFrame(origIdx);
    return frames;
  }

  // =========================================================================
  // 13. Tab 2: Trajectory
  // =========================================================================
  const TRAJ_COLORS = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#42d4f4', '#f032e6', '#469990', '#9a6324', '#800000', '#808000', '#000075', '#e6beff', '#fabed4', '#bfef45', '#ffd8b1', '#aaffc3', '#ffe119', '#008080', '#dc143c'];
  let tData = {};
  let tCharts = [null, null, null, null];
  let tHistoryMaxIter = 0;
  let tLastProbId = 'partition-real';
  let tLastDims = 502;

  function tRenderCharts(upToIter) {
    const algoKeys = Object.keys(tData);
    if (algoKeys.length === 0) return;
    const maxIter = upToIter !== undefined ? upToIter : tHistoryMaxIter - 1;
    tCharts.forEach((c) => { if (c) c.destroy(); });

    const iterLabels = Array.from({ length: maxIter + 1 }, (_, i) => i + 1);

    tCharts[0] = new Chart(id$('t-chart1').getContext('2d'), {
      type: 'line',
      data: {
        labels: iterLabels,
        datasets: algoKeys.map((algo, idx) => ({
          label: algo,
          data: tData[algo].fitnesses.slice(0, maxIter + 1),
          borderColor: TRAJ_COLORS[idx % TRAJ_COLORS.length],
          borderWidth: 2,
          pointRadius: 2,
          fill: false,
          tension: 0.1
        }))
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          x: { title: { display: true, text: t('chart.axis.iteration') } },
          y: { title: { display: true, text: t('chart.axis.best') } }
        },
        plugins: {
          title: { display: true, text: t('chart.trajectory'), font: { size: 13 } },
          legend: { position: 'bottom', labels: { boxWidth: 12, font: { size: 10 } } }
        }
      }
    });

    tCharts[1] = new Chart(id$('t-chart2').getContext('2d'), {
      type: 'line',
      data: {
        labels: iterLabels,
        datasets: algoKeys.map((algo, idx) => ({
          label: algo,
          data: tData[algo].fitnesses.slice(0, maxIter + 1).map((v) => (Math.abs(v) > 0 ? Math.log10(Math.abs(v)) : -20)),
          borderColor: TRAJ_COLORS[idx % TRAJ_COLORS.length],
          borderWidth: 2,
          pointRadius: 2,
          fill: false,
          tension: 0.1
        }))
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          x: { title: { display: true, text: t('chart.axis.iteration') } },
          y: { title: { display: true, text: 'log10(|fitness|)' } }
        },
        plugins: {
          title: { display: true, text: t('chart.semilog'), font: { size: 13 } },
          legend: { position: 'bottom', labels: { boxWidth: 12, font: { size: 10 } } }
        }
      }
    });

    tCharts[2] = new Chart(id$('t-chart3').getContext('2d'), {
      type: 'line',
      data: {
        labels: iterLabels,
        datasets: algoKeys.map((algo, idx) => ({
          label: algo,
          data: tData[algo].fitnesses.slice(0, maxIter + 1),
          borderColor: TRAJ_COLORS[idx % TRAJ_COLORS.length],
          backgroundColor: TRAJ_COLORS[idx % TRAJ_COLORS.length] + '20',
          borderWidth: 2,
          pointRadius: 3,
          pointBackgroundColor: TRAJ_COLORS[idx % TRAJ_COLORS.length],
          fill: false,
          tension: 0.2
        }))
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          x: { title: { display: true, text: t('chart.axis.iteration') } },
          y: { title: { display: true, text: t('chart.axis.best') } }
        },
        plugins: {
          title: { display: true, text: t('chart.comparison'), font: { size: 13 } },
          legend: { position: 'bottom', labels: { boxWidth: 12, font: { size: 10 } } }
        }
      }
    });

    const finalVals = algoKeys.map((algo) => {
      const f = tData[algo].fitnesses;
      return f[Math.min(maxIter, f.length - 1)];
    });
    tCharts[3] = new Chart(id$('t-chart4').getContext('2d'), {
      type: 'bar',
      data: {
        labels: algoKeys,
        datasets: [{
          label: t('chart.axis.best'),
          data: finalVals,
          backgroundColor: algoKeys.map((_, idx) => TRAJ_COLORS[idx % TRAJ_COLORS.length] + 'AA'),
          borderColor: algoKeys.map((_, idx) => TRAJ_COLORS[idx % TRAJ_COLORS.length]),
          borderWidth: 1
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          y: { title: { display: true, text: t('chart.axis.best') } },
          x: { ticks: { font: { size: 9 } } }
        },
        plugins: {
          title: { display: true, text: t('chart.final'), font: { size: 13 } },
          legend: { display: false }
        }
      }
    });

    const probPlugin = registry.get(tLastProbId) || registry.get(val('t-problem'));
    const legendItems = algoKeys.map((algo, idx) => ({
      color: TRAJ_COLORS[idx % TRAJ_COLORS.length],
      name: algo,
      value: formatNumber(finalVals[idx], 6)
    }));

    renderStatStrip(
      't-stats',
      [
        [t('result.iteration'), t('result.frameTrajectory', { n: maxIter + 1, total: tHistoryMaxIter })],
        [t('result.problem'), probPlugin.meta.shortName],
        [t('result.dimensions'), tLastDims],
        [t('result.algorithms'), algoKeys.length]
      ],
      legendItems
    );
  }

  function runTrajectory() {
    if (transports.trajectory) transports.trajectory.stop();
    const algoIds = getCheckedTrajectoryAlgos();
    if (algoIds.length === 0) {
      toast(t('msg.noAlgo'), 'warning');
      return;
    }

    const seed = readRunInt('t-seed', 115);
    const iters = readRunInt('t-iters', 50);
    const pop = readRunInt('t-pop', 20);
    const maxEvals = readRunInt('t-maxevals', 0);
    const probId = val('t-problem');

    const shared = sharedCommonParamNames(algoIds);
    const probParams = collectParams(probId, 'problem', 'tpp', shared);
    if (probParams === null) return;
    if (defsOf(probId, 'problem').some((d) => shared.has(d.name) && d.name === 'seed')) {
      probParams.seed = seed;
    }

    const algoParamsMap = {};
    for (const algoId of algoIds) {
      const p = collectParams(algoId, 'algorithm', `tp-${algoId}`);
      if (p === null) return;
      algoParamsMap[algoId] = p;
    }

    const runBtn = id$('t-run');
    setBusy(runBtn, true, 'run.running', 'run');
    id$('t-progress').style.width = '0%';

    setTimeout(() => {
      try {
        tData = {};
        tHistoryMaxIter = 0;
        tLastProbId = probId;
        const probPlugin = registry.getGoldStandard(probId);
        let done = 0;
        let lastInst = null;

        for (const algoId of algoIds) {
          try {
            const probInst = probPlugin.create({ ...probParams });
            lastInst = probInst;
            const algoPlugin = registry.getMetaheuristic(algoId);
            const iterations = [];
            const fitnesses = [];
            const runOpts = {
              iterations: iters,
              population: pop,
              seed,
              ...algoParamsMap[algoId]
            };
            if (maxEvals > 0) runOpts.maxEvaluations = maxEvals;
            for (const r of algoPlugin.runYielded(probInst, runOpts)) {
              iterations.push(r.iteration);
              fitnesses.push(r.bestFitness);
            }
            tData[algoPlugin.meta.shortName] = { algo: algoPlugin.meta.shortName, iterations, fitnesses };
            tHistoryMaxIter = Math.max(tHistoryMaxIter, iterations.length);
          } catch (e) {
            toast(t('msg.error', { msg: `${algoId}: ${e.message}` }), 'error');
            console.error(`${algoId} failed:`, e);
          }
          done++;
          id$('t-progress').style.width = ((done / algoIds.length) * 100) + '%';
        }

        tLastDims = lastInst && lastInst.ndims !== undefined ? lastInst.ndims : '—';
        if (tHistoryMaxIter > 0) {
          id$('t-empty').hidden = true;
          id$('t-chart-area').hidden = false;
          transports.trajectory.setFrames(tHistoryMaxIter, tHistoryMaxIter - 1);
          toast(t('msg.runDone', { n: tHistoryMaxIter }), 'success');
        }
      } catch (e) {
        toast(t('msg.error', { msg: e.message }), 'error');
        console.error(e);
      }
      setBusy(runBtn, false, 'run.running', 'run');
      id$('t-progress').style.width = '100%';
    }, 50);
  }

  async function tCaptureAllFrames() {
    const origIdx = parseInt(id$('t-slider').value, 10) || 0;
    const frames = [];
    const bg = cssVar('--canvas-bg') || '#ffffff';
    for (let i = 0; i < tHistoryMaxIter; i++) {
      tRenderCharts(i);
      await new Promise((r) => setTimeout(r, 30));
      const canvases = [id$('t-chart1'), id$('t-chart2'), id$('t-chart3'), id$('t-chart4')];
      const combined = document.createElement('canvas');
      combined.width = 1200;
      combined.height = 800;
      const ctx = combined.getContext('2d');
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, 1200, 800);
      const pos = [
        { x: 0, y: 0, w: 600, h: 400 },
        { x: 600, y: 0, w: 600, h: 400 },
        { x: 0, y: 400, w: 600, h: 400 },
        { x: 600, y: 400, w: 600, h: 400 }
      ];
      canvases.forEach((c, ci) => ctx.drawImage(c, pos[ci].x, pos[ci].y, pos[ci].w, pos[ci].h));
      frames.push(combined.toDataURL('image/png'));
    }
    tRenderCharts(origIdx);
    return frames;
  }

  // =========================================================================
  // 14. Tab 3: Categorical
  // =========================================================================
  let cHistory = [];
  let cChart = null;
  let cCatColors = {};
  let cLastProbId = 'tsp';
  let cLastProbInst = null;
  let cLastDims = 20;

  function cBuildCatColors(inst) {
    const uniqueCats = new Set();
    (inst.categorics || []).forEach((cl) => cl.forEach((c) => uniqueCats.add(c)));
    const sorted = [...uniqueCats].sort((a, b) => String(a).localeCompare(String(b)));
    const palette = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', '#42d4f4', '#f032e6', '#bfef45', '#fabed4', '#469990', '#9a6324'];
    cCatColors = {};
    sorted.forEach((c, i) => {
      cCatColors[c] = palette[i % palette.length];
    });
  }

  function cDrawProblemView(canvas, d, probInst, probId) {
    const ctx = canvas.getContext('2d');
    const bg = cssVar('--canvas-bg') || '#ffffff';
    const textCol = cssVar('--canvas-text') || '#000000';
    const lineCol = cssVar('--canvas-line') || '#cbd5e1';
    const accent = cssVar('--accent') || '#1d4ed8';
    const danger = cssVar('--danger') || '#dc2626';
    const success = cssVar('--success') || '#047857';

    const bestPt = Array.isArray(d.bestPoint) && d.bestPoint.length ? d.bestPoint : d.points[0];

    // 1. TSP 2D tour map
    if (probInst && Array.isArray(probInst.cities) && probInst.cities.length > 0) {
      const W = 560;
      const H = 500;
      const pad = 34;
      canvas.width = W;
      canvas.height = H;
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, W, H);

      const cities = probInst.cities;
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const [cx, cy] of cities) {
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;
      }
      const rx = maxX - minX || 1;
      const ry = maxY - minY || 1;
      const mapX = (x) => pad + ((x - minX) / rx) * (W - 2 * pad);
      const mapY = (y) => pad + ((y - minY) / ry) * (H - 2 * pad);

      // Draw closed tour
      ctx.strokeStyle = accent;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let i = 0; i < bestPt.length; i++) {
        const idx = Number(bestPt[i]);
        const c = cities[idx];
        if (!c) continue;
        const px = mapX(c[0]);
        const py = mapY(c[1]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.stroke();

      // Draw city nodes
      for (let i = 0; i < cities.length; i++) {
        const px = mapX(cities[i][0]);
        const py = mapY(cities[i][1]);
        ctx.fillStyle = i === Number(bestPt[0]) ? success : accent;
        ctx.beginPath();
        ctx.arc(px, py, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = bg;
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.fillStyle = textCol;
        ctx.font = '10px monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(String(i), px, py - 8);
      }
      return true;
    }

    // 2. N-Queens chessboard
    if (probId === 'nqueens' && bestPt && bestPt.length >= 4 && bestPt.length <= 32) {
      const n = bestPt.length;
      const size = Math.min(520, Math.max(320, n * 44));
      const cell = Math.floor((size - 20) / n);
      const boardPx = cell * n;
      canvas.width = boardPx + 20;
      canvas.height = boardPx + 20;
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      const rows = bestPt.map((v) => Number(v));
      const attacked = new Set();
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          if (rows[i] === rows[j] || Math.abs(rows[i] - rows[j]) === Math.abs(i - j)) {
            attacked.add(i);
            attacked.add(j);
          }
        }
      }

      const darkSq = state.theme === 'dark' ? '#334155' : '#cbd5e1';
      const lightSq = state.theme === 'dark' ? '#1e293b' : '#f8fafc';
      for (let r = 0; r < n; r++) {
        for (let c = 0; c < n; c++) {
          ctx.fillStyle = (r + c) % 2 === 0 ? lightSq : darkSq;
          ctx.fillRect(10 + c * cell, 10 + r * cell, cell, cell);
        }
      }
      ctx.strokeStyle = lineCol;
      ctx.strokeRect(10, 10, boardPx, boardPx);

      for (let col = 0; col < n; col++) {
        const row = rows[col];
        if (!Number.isInteger(row) || row < 0 || row >= n) continue;
        const cx = 10 + col * cell + cell / 2;
        const cy = 10 + row * cell + cell / 2;
        ctx.fillStyle = attacked.has(col) ? danger : success;
        ctx.beginPath();
        ctx.arc(cx, cy, cell * 0.36, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#ffffff';
        ctx.font = `bold ${Math.max(10, Math.floor(cell * 0.52))}px sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('♛', cx, cy + 1);
      }
      return true;
    }

    // 3. Graph Coloring / Max-Cut circular node-link layout
    if (probInst && Array.isArray(probInst.edges) && probInst.edges.length > 0 && bestPt && bestPt.length <= 64) {
      const n = bestPt.length;
      const W = 540;
      const H = 500;
      canvas.width = W;
      canvas.height = H;
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, W, H);

      const cx = W / 2;
      const cy = H / 2;
      const R = Math.min(W, H) * 0.40;
      const coords = [];
      for (let i = 0; i < n; i++) {
        const ang = (2 * Math.PI * i) / n - Math.PI / 2;
        coords.push([cx + R * Math.cos(ang), cy + R * Math.sin(ang)]);
      }

      const isMaxCut = probId === 'maxcut';
      for (const [u, v] of probInst.edges) {
        if (!coords[u] || !coords[v]) continue;
        const same = String(bestPt[u]) === String(bestPt[v]);
        if (isMaxCut) {
          ctx.strokeStyle = same ? lineCol : success;
          ctx.lineWidth = same ? 1 : 2;
        } else {
          ctx.strokeStyle = same ? danger : lineCol;
          ctx.lineWidth = same ? 2.2 : 1;
        }
        ctx.beginPath();
        ctx.moveTo(coords[u][0], coords[u][1]);
        ctx.lineTo(coords[v][0], coords[v][1]);
        ctx.stroke();
      }

      const nodeR = n > 30 ? 8 : 11;
      for (let i = 0; i < n; i++) {
        const [px, py] = coords[i];
        const col = cCatColors[bestPt[i]] || accent;
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(px, py, nodeR, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = bg;
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.fillStyle = col.startsWith('#') && luminance(col) > 0.5 ? '#000000' : '#ffffff';
        ctx.font = `bold ${nodeR - 1}px monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(i), px, py);
      }
      return true;
    }

    return false;
  }

  function cRenderFrame(idx) {
    if (idx < 0 || idx >= cHistory.length) return;
    const d = cHistory[idx];
    const cattype = val('c-cattype');
    const probPlugin = registry.get(cLastProbId) || registry.get(val('c-problem'));

    const opt = probPlugin.meta.theoreticalOptimum;
    const optStr = typeof opt === 'number' ? String(opt) : '—';
    const stats = [
      [t('result.iteration'), d.iteration],
      [t('result.bestFitness'), formatNumber(d.bestFitness, 6)],
      [t('result.optimum'), optStr],
      [t('result.gap'), formatGap(d.bestFitness, opt)]
    ];
    if (typeof d.evaluations === 'number') {
      stats.push([t('result.evaluations'), d.evaluations]);
    }
    stats.push(
      [t('result.problem'), probPlugin.meta.shortName],
      [t('result.dimensions'), cLastDims]
    );
    renderStatStrip('c-stats', stats);

    const popSize = d.points.length;
    const canvas = id$('c-canvas');
    const drewSpecialized = cattype === 'problem' && cDrawProblemView(canvas, d, cLastProbInst, cLastProbId);

    if (!drewSpecialized) {
      const effectiveType = cattype === 'problem' ? 'colorvalue' : cattype;
      const ndims = d.points[0].length;
      const cellW = Math.max(16, Math.min(30, 800 / ndims));
      const cellH = Math.max(14, Math.min(24, 500 / popSize));
      canvas.width = ndims * cellW + 4;
      canvas.height = popSize * cellH + 4;
      const ctx = canvas.getContext('2d');

      const canvasBg = cssVar('--canvas-bg') || '#ffffff';
      const canvasLine = cssVar('--canvas-line') || '#cbd5e1';
      const canvasText = cssVar('--canvas-text') || '#000000';

      ctx.fillStyle = canvasBg;
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      for (let i = 0; i < popSize; i++) {
        for (let j = 0; j < ndims; j++) {
          const val_ = d.points[i][j];
          const x = j * cellW + 2;
          const y = i * cellH + 2;
          const isColored = effectiveType === 'color' || effectiveType === 'colorvalue';
          const fillHex = isColored ? (cCatColors[val_] || canvasBg) : null;
          if (isColored) {
            ctx.fillStyle = fillHex;
            ctx.fillRect(x, y, cellW - 1, cellH - 1);
          }
          ctx.strokeStyle = canvasLine;
          ctx.strokeRect(x, y, cellW - 1, cellH - 1);
          if (effectiveType !== 'color') {
            const txt = effectiveType === 'character' ? String(val_)[0] : String(val_);
            if (isColored && fillHex && fillHex.startsWith('#')) {
              ctx.fillStyle = luminance(fillHex) > 0.5 ? '#000000' : '#ffffff';
            } else {
              ctx.fillStyle = canvasText;
            }
            ctx.font = `${Math.max(8, cellH * 0.6)}px monospace`;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(txt, x + cellW / 2, y + cellH / 2);
          }
        }
      }
    }

    if (cChart) cChart.destroy();
    const lightness = cssVar('--particle-lightness') || '42%';
    cChart = new Chart(id$('c-chart').getContext('2d'), {
      type: 'bar',
      data: {
        labels: d.fitnesses.map((_, i) => `S${i}`),
        datasets: [{
          label: t('chart.fitness'),
          data: d.fitnesses,
          backgroundColor: d.fitnesses.map((_, i) => `hsl(${Math.round((i * 360) / popSize) % 360}, 62%, ${lightness})`)
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        indexAxis: 'y',
        scales: {
          x: { title: { display: true, text: t('chart.fitness') } },
          y: {
            title: { display: true, text: t('chart.individual') },
            ticks: { font: { size: 9 } }
          }
        },
        plugins: {
          title: { display: true, text: t('chart.fitnessIter', { i: d.iteration }), font: { size: 12 } },
          legend: { display: false }
        }
      }
    });
  }

  function runCategorical() {
    if (transports.categorical) transports.categorical.stop();
    const algoId = val('c-algo');
    const probId = val('c-problem');
    const seed = readRunInt('c-seed', 0);
    const iters = readRunInt('c-iters', 50);
    const pop = readRunInt('c-pop', 20);
    const maxEvals = readRunInt('c-maxevals', 0);

    const algoParams = collectParams(algoId, 'algorithm', 'cp');
    if (algoParams === null) return;
    const shared = sharedCommonParamNames(algoId);
    const probParams = collectParams(probId, 'problem', 'cpp', shared);
    if (probParams === null) return;
    if (defsOf(probId, 'problem').some((d) => shared.has(d.name) && d.name === 'seed')) {
      probParams.seed = seed;
    }

    const runBtn = id$('c-run');
    setBusy(runBtn, true, 'run.running', 'run');

    setTimeout(() => {
      try {
        const probPlugin = registry.getGoldStandard(probId);
        const algoPlugin = registry.getMetaheuristic(algoId);
        const probInst = probPlugin.create(probParams);
        cLastProbId = probId;
        cLastProbInst = probInst;
        cLastDims = probInst.ndims !== undefined ? probInst.ndims : (probInst.categorics ? probInst.categorics.length : '—');
        cBuildCatColors(probInst);

        cHistory = [];
        const runOpts = {
          iterations: iters,
          population: pop,
          seed,
          verbose: false,
          ...algoParams
        };
        if (maxEvals > 0) runOpts.maxEvaluations = maxEvals;
        for (const r of algoPlugin.runYielded(probInst, runOpts)) {
          cHistory.push(r);
        }

        id$('c-empty').hidden = true;
        id$('c-chart-area').hidden = false;
        transports.categorical.setFrames(cHistory.length, 0);
        toast(t('msg.runDone', { n: cHistory.length }), 'success');
      } catch (e) {
        toast(t('msg.error', { msg: e.message }), 'error');
        console.error(e);
      }
      setBusy(runBtn, false, 'run.running', 'run');
    }, 50);
  }

  async function cCaptureAllFrames() {
    const origIdx = parseInt(id$('c-slider').value, 10) || 0;
    const frames = [];
    const bg = cssVar('--canvas-bg') || '#ffffff';
    for (let i = 0; i < cHistory.length; i++) {
      cRenderFrame(i);
      await new Promise((r) => setTimeout(r, 20));
      const popCanvas = id$('c-canvas');
      const fitCanvas = id$('c-chart');
      const combined = document.createElement('canvas');
      combined.width = popCanvas.width + 300;
      combined.height = Math.max(popCanvas.height, 500);
      const ctx = combined.getContext('2d');
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, combined.width, combined.height);
      ctx.drawImage(popCanvas, 0, 0);
      ctx.drawImage(fitCanvas, popCanvas.width + 10, 0, 280, combined.height);
      frames.push(combined.toDataURL('image/png'));
    }
    cRenderFrame(origIdx);
    return frames;
  }

  // =========================================================================
  // 14b. Tab 4: Numeric Optimizers
  // =========================================================================
  const OPT_PRESETS = {
    'root-finding': [
      {
        id: 'sqrt2',
        label: { en: '√2: f(x) = x² − 2', es: '√2: f(x) = x² − 2' },
        expr: 'x * x - 2',
        dexpr: '2 * x',
        d2expr: '2',
        exact: Math.SQRT2,
        params: { xStart: 0, xEnd: 2, x0: 1, x1: 2 }
      },
      {
        id: 'dottie',
        label: { en: 'Dottie: f(x) = cos(x) − x', es: 'Dottie: f(x) = cos(x) − x' },
        expr: 'Math.cos(x) - x',
        dexpr: '-Math.sin(x) - 1',
        d2expr: '-Math.cos(x)',
        exact: 0.7390851332151607,
        params: { xStart: 0, xEnd: 1, x0: 0, x1: 1 }
      },
      {
        id: 'cubic',
        label: { en: 'Cubic: f(x) = x³ − x − 2', es: 'Cúbica: f(x) = x³ − x − 2' },
        expr: 'x * x * x - x - 2',
        dexpr: '3 * x * x - 1',
        d2expr: '6 * x',
        exact: 1.5213797068045676,
        params: { xStart: 1, xEnd: 2, x0: 1, x1: 2 }
      },
      {
        id: 'exp3x',
        label: { en: 'Transcendental: f(x) = eˣ − 3x', es: 'Trascendente: f(x) = eˣ − 3x' },
        expr: 'Math.exp(x) - 3 * x',
        dexpr: 'Math.exp(x) - 3',
        d2expr: 'Math.exp(x)',
        exact: 0.6190612867359452,
        params: { xStart: 0, xEnd: 1, x0: 0, x1: 1 }
      }
    ],
    ode: [
      {
        id: 'exp',
        label: { en: 'Exponential: dy/dx = y, y(0) = 1', es: 'Exponencial: dy/dx = y, y(0) = 1' },
        expr: 'y',
        exactFn: (x) => Math.exp(x),
        params: { xStart: 0, xEnd: 1, y0: 1 }
      },
      {
        id: 'logistic',
        label: { en: 'Logistic: dy/dx = y(1 − y), y(0) = 0.1', es: 'Logística: dy/dx = y(1 − y), y(0) = 0.1' },
        expr: 'y * (1 - y)',
        exactFn: (x) => 1 / (1 + 9 * Math.exp(-x)),
        params: { xStart: 0, xEnd: 5, y0: 0.1 }
      },
      {
        id: 'decay',
        label: { en: 'Damped: dy/dx = −y + sin(x), y(0) = 1', es: 'Amortiguada: dy/dx = −y + sin(x), y(0) = 1' },
        expr: '-y + Math.sin(x)',
        exactFn: (x) => 1.5 * Math.exp(-x) + 0.5 * (Math.sin(x) - Math.cos(x)),
        params: { xStart: 0, xEnd: 4, y0: 1 }
      },
      {
        id: 'cosine',
        label: { en: 'Oscillator: dy/dx = cos(x), y(0) = 0', es: 'Oscilador: dy/dx = cos(x), y(0) = 0' },
        expr: 'Math.cos(x)',
        exactFn: (x) => Math.sin(x),
        params: { xStart: 0, xEnd: 1.5707963267948966, y0: 0 }
      }
    ],
    quadrature: [
      {
        id: 'sinpi',
        label: { en: '∫₀^π sin(x) dx = 2', es: '∫₀^π sin(x) dx = 2' },
        expr: 'Math.sin(x)',
        exact: 2,
        params: { xStart: 0, xEnd: 3.141592653589793 }
      },
      {
        id: 'xcube',
        label: { en: '∫₀¹ x³ dx = 0.25', es: '∫₀¹ x³ dx = 0.25' },
        expr: 'x * x * x',
        exact: 0.25,
        params: { xStart: 0, xEnd: 1 }
      },
      {
        id: 'expx',
        label: { en: '∫₀¹ eˣ dx = e − 1', es: '∫₀¹ eˣ dx = e − 1' },
        expr: 'Math.exp(x)',
        exact: Math.E - 1,
        params: { xStart: 0, xEnd: 1 }
      },
      {
        id: 'pi',
        label: { en: '∫₀¹ 4 / (1 + x²) dx = π', es: '∫₀¹ 4 / (1 + x²) dx = π' },
        expr: '4 / (1 + x * x)',
        exact: Math.PI,
        params: { xStart: 0, xEnd: 1 }
      }
    ]
  };

  let oChart = null;
  let oLastRenderPayload = null;

  function compileExpr(expr, args) {
    const clean = String(expr || '').trim();
    if (!clean) throw new Error('Expression cannot be empty');
    return new Function(...args, `"use strict"; return (${clean});`);
  }

  function activeOptimizerGroup(algoId) {
    const pl = registry.get(algoId);
    return pl ? classifyOptimizer(pl) : 'root-finding';
  }

  function populateOptimizerPresets(group, preferredPresetId) {
    const sel = id$('o-preset');
    if (!sel) return;
    const list = OPT_PRESETS[group] || OPT_PRESETS['root-finding'];
    sel.textContent = '';
    const valid = list.some((p) => p.id === preferredPresetId);
    list.forEach((p, idx) => {
      const opt = document.createElement('option');
      opt.value = p.id;
      opt.textContent = ptext(p.label);
      if ((valid && p.id === preferredPresetId) || (!valid && idx === 0)) {
        opt.selected = true;
      }
      sel.appendChild(opt);
    });
  }

  function applyOptimizerPreset(group, presetId, updateParamInputs) {
    const list = OPT_PRESETS[group] || OPT_PRESETS['root-finding'];
    const preset = list.find((p) => p.id === presetId) || list[0];
    if (!preset) return;
    id$('o-expr').value = preset.expr;
    id$('o-dexpr').value = preset.dexpr || '';
    id$('o-d2expr').value = preset.d2expr || '';

    if (updateParamInputs && preset.params) {
      const algoId = val('o-algo');
      const overrides = { ...preset.params };
      if ((algoId === 'newton' || algoId === 'halley') && overrides.xStart === 0 && overrides.xEnd !== undefined) {
        overrides.xStart = (overrides.xStart + overrides.xEnd) / 2;
      }
      for (const [k, v] of Object.entries(overrides)) {
        const inp = id$(fieldId('op', k));
        if (inp) {
          inp.value = String(v);
          inp.dispatchEvent(new Event('input', { bubbles: true }));
        }
      }
    }
  }

  function updateOptimizerMeta() {
    const algoId = val('o-algo');
    const pl = registry.get(algoId);
    if (pl) id$('o-algo-desc').textContent = ptext(pl.meta.description);

    const group = activeOptimizerGroup(algoId);
    const exprLabel = id$('o-expr-label');
    const exprDesc = id$('o-expr-desc');
    if (group === 'ode') {
      if (exprLabel) exprLabel.textContent = 'dy/dx = f(x, y)';
      if (exprDesc) exprDesc.textContent = t('opt.expr.odeDesc');
    } else {
      if (exprLabel) exprLabel.textContent = t('opt.expr');
      if (exprDesc) exprDesc.textContent = t('opt.expr.desc');
    }
    const probParams = defsOf(algoId, 'problem').map((d) => d.name);
    id$('o-dexpr-wrap').hidden = !probParams.includes('derivativeFunc');
    id$('o-d2expr-wrap').hidden = !probParams.includes('secondDerivativeFunc');
  }

  function buildOptimizer(snap) {
    const algoId = (snap && snap.algo) || 'brent';
    populateGroupedSelect(id$('o-algo'), OPT_LIST, OPT_GROUPS, classifyOptimizer, algoId);
    const chosenAlgo = val('o-algo');
    const group = activeOptimizerGroup(chosenAlgo);
    const algoSaved = snap && snap.algoParams ? snap.algoParams[chosenAlgo] : (state.settings.optimizer && state.settings.optimizer.algoParams && state.settings.optimizer.algoParams[chosenAlgo]);
    renderAlgoParams('o-algo-params', 'op', chosenAlgo, algoSaved);
    populateOptimizerPresets(group, snap && snap.preset);
    if (snap && snap.expr && snap.group === group) {
      id$('o-expr').value = snap.expr;
      if (snap.dexpr !== undefined) id$('o-dexpr').value = snap.dexpr;
      if (snap.d2expr !== undefined) id$('o-d2expr').value = snap.d2expr;
    } else {
      applyOptimizerPreset(group, val('o-preset'), !algoSaved || Object.keys(algoSaved).length === 0);
    }
    updateOptimizerMeta();
    renderReferences('optimizer');
  }

  function renderOptimizerResult(payload) {
    oLastRenderPayload = payload;
    const { algoId, group, result, exact, residual, elapsedMs, plot } = payload;
    const pl = registry.get(algoId);

    const stats = [
      [t('result.algorithm'), pl ? pl.meta.shortName : algoId],
      [t('result.result'), Number.isFinite(result) ? result.toPrecision(10) : String(result)]
    ];
    if (Number.isFinite(residual)) {
      stats.push([t('result.residual'), residual < 1e-3 ? residual.toExponential(2) : residual.toFixed(6)]);
    }
    if (Number.isFinite(exact)) {
      stats.push([t('result.exact'), exact.toPrecision(10)]);
      const err = Math.abs(result - exact);
      stats.push([t('result.error'), err < 1e-3 ? err.toExponential(2) : err.toFixed(6)]);
    }
    stats.push([t('result.elapsed'), `${elapsedMs.toFixed(2)} ms`]);
    renderStatStrip('o-stats', stats);

    id$('o-empty').hidden = true;
    id$('o-chart-area').hidden = false;
    if (oChart) oChart.destroy();
    const ctx = id$('o-chart').getContext('2d');
    const accent = cssVar('--primary') || '#2563eb';
    const success = cssVar('--success') || '#047857';
    const danger = cssVar('--danger') || '#dc2626';

    if (group === 'root-finding') {
      oChart = new Chart(ctx, {
        type: 'scatter',
        data: {
          datasets: [
            {
              label: 'f(x)',
              data: plot.curve,
              borderColor: accent,
              borderWidth: 2,
              pointRadius: 0,
              showLine: true,
              fill: false
            },
            {
              label: 'y = 0',
              data: [{ x: plot.xMin, y: 0 }, { x: plot.xMax, y: 0 }],
              borderColor: cssVar('--border') || '#94a3b8',
              borderWidth: 1,
              borderDash: [5, 5],
              pointRadius: 0,
              showLine: true
            },
            {
              label: t('opt.computedRoot'),
              data: [{ x: result, y: plot.fAtRoot }],
              backgroundColor: danger,
              borderColor: danger,
              pointRadius: 7,
              pointStyle: 'crossRot',
              borderWidth: 2.5
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: false,
          scales: {
            x: { type: 'linear', title: { display: true, text: 'x' } },
            y: { title: { display: true, text: 'f(x)' } }
          },
          plugins: {
            title: { display: true, text: t('opt.rootPlot', { algo: pl ? pl.meta.shortName : algoId }), font: { size: 14 } },
            legend: { position: 'bottom' }
          }
        }
      });
    } else if (group === 'ode') {
      const datasets = [
        {
          label: t('opt.numericSol'),
          data: plot.numeric,
          borderColor: accent,
          backgroundColor: accent,
          borderWidth: 2.2,
          pointRadius: 2.5,
          showLine: true,
          fill: false
        }
      ];
      if (plot.exact && plot.exact.length) {
        datasets.push({
          label: t('opt.exactSol'),
          data: plot.exact,
          borderColor: success,
          borderWidth: 2,
          borderDash: [6, 4],
          pointRadius: 0,
          showLine: true,
          fill: false
        });
      }
      oChart = new Chart(ctx, {
        type: 'scatter',
        data: { datasets },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: false,
          scales: {
            x: { type: 'linear', title: { display: true, text: 'x' } },
            y: { title: { display: true, text: 'y(x)' } }
          },
          plugins: {
            title: { display: true, text: t('opt.odePlot', { algo: pl ? pl.meta.shortName : algoId }), font: { size: 14 } },
            legend: { position: 'bottom' }
          }
        }
      });
    } else {
      oChart = new Chart(ctx, {
        type: 'scatter',
        data: {
          datasets: [
            {
              label: t('opt.shadedArea'),
              data: plot.curve,
              borderColor: accent,
              backgroundColor: 'rgba(37, 99, 235, 0.22)',
              borderWidth: 2,
              pointRadius: 0,
              showLine: true,
              fill: 'origin'
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: false,
          scales: {
            x: { type: 'linear', min: plot.xMin, max: plot.xMax, title: { display: true, text: 'x' } },
            y: { title: { display: true, text: 'f(x)' } }
          },
          plugins: {
            title: { display: true, text: t('opt.quadPlot', { algo: pl ? pl.meta.shortName : algoId }), font: { size: 14 } },
            legend: { position: 'bottom' }
          }
        }
      });
    }
  }

  function runOptimizer() {
    const algoId = val('o-algo');
    const group = activeOptimizerGroup(algoId);
    const algoParams = collectParams(algoId, 'algorithm', 'op');
    if (algoParams === null) return;

    try {
      const optPlugin = registry.getOptimizer(algoId);
      const exprStr = id$('o-expr').value;
      const presetId = val('o-preset');
      const preset = (OPT_PRESETS[group] || []).find((p) => p.id === presetId && p.expr === exprStr.trim());
      const runParams = { ...algoParams };

      let fn = null;
      if (group === 'ode') {
        fn = compileExpr(exprStr, ['x', 'y']);
        runParams.dyTimesDxFunc = fn;
      } else {
        fn = compileExpr(exprStr, ['x']);
        runParams.func = fn;
        if (!id$('o-dexpr-wrap').hidden) {
          runParams.derivativeFunc = compileExpr(id$('o-dexpr').value, ['x']);
        }
        if (!id$('o-d2expr-wrap').hidden) {
          runParams.secondDerivativeFunc = compileExpr(id$('o-d2expr').value, ['x']);
        }
      }

      const t0 = performance.now();
      const result = optPlugin.run(runParams);
      const elapsedMs = performance.now() - t0;

      if (!Number.isFinite(result)) {
        throw new Error('Non-finite result (NaN/Infinity). Check initial values or bracket.');
      }

      let exact = NaN;
      let residual = NaN;
      let plot = {};

      if (group === 'root-finding') {
        residual = Math.abs(fn(result));
        if (preset && Number.isFinite(preset.exact)) exact = preset.exact;
        let xMin = Number.isFinite(algoParams.xStart) ? algoParams.xStart : (Number.isFinite(algoParams.x0) ? algoParams.x0 : result - 2);
        let xMax = Number.isFinite(algoParams.xEnd) ? algoParams.xEnd : (Number.isFinite(algoParams.x1) ? algoParams.x1 : result + 2);
        if (xMin > xMax) [xMin, xMax] = [xMax, xMin];
        if (Math.abs(xMax - xMin) < 1e-6) {
          xMin = result - 2;
          xMax = result + 2;
        }
        const pad = (xMax - xMin) * 0.25;
        xMin = Math.min(xMin, result) - pad;
        xMax = Math.max(xMax, result) + pad;
        const curve = [];
        const samples = 160;
        for (let i = 0; i <= samples; i++) {
          const x = xMin + (i / samples) * (xMax - xMin);
          const y = fn(x);
          if (Number.isFinite(y)) curve.push({ x, y });
        }
        plot = { xMin, xMax, curve, fAtRoot: fn(result) };
      } else if (group === 'ode') {
        const xStart = Number(algoParams.xStart ?? 0);
        const xEnd = Number(algoParams.xEnd ?? 1);
        const y0 = Number(algoParams.y0 ?? 1);
        const pts = 50;
        const numeric = [{ x: xStart, y: y0 }];
        const exactCurve = [];
        for (let i = 1; i <= pts; i++) {
          const xi = xStart + (i / pts) * (xEnd - xStart);
          const subSteps = Math.max(1, Math.round((algoParams.nSteps || 50) * (i / pts)));
          const yi = optPlugin.run({ ...runParams, xEnd: xi, nSteps: subSteps });
          if (Number.isFinite(yi)) numeric.push({ x: xi, y: yi });
        }
        if (preset && typeof preset.exactFn === 'function') {
          exact = preset.exactFn(xEnd);
          for (let i = 0; i <= pts; i++) {
            const xi = xStart + (i / pts) * (xEnd - xStart);
            const ye = preset.exactFn(xi);
            if (Number.isFinite(ye)) exactCurve.push({ x: xi, y: ye });
          }
        }
        plot = { numeric, exact: exactCurve };
      } else {
        const xStart = Number(algoParams.xStart ?? 0);
        const xEnd = Number(algoParams.xEnd ?? 1);
        const xMin = Math.min(xStart, xEnd);
        const xMax = Math.max(xStart, xEnd);
        if (preset && Number.isFinite(preset.exact)) exact = preset.exact;
        const curve = [];
        const samples = 160;
        for (let i = 0; i <= samples; i++) {
          const x = xMin + (i / samples) * (xMax - xMin);
          const y = fn(x);
          if (Number.isFinite(y)) curve.push({ x, y });
        }
        plot = { xMin, xMax, curve };
      }

      renderOptimizerResult({ algoId, group, result, exact, residual, elapsedMs, plot });
    } catch (e) {
      toast(t('msg.error', { msg: e.message }), 'error');
      console.error(e);
    }
  }

  // =========================================================================
  // 15. Shared Export Utilities
  // =========================================================================
  function getSupportedMimeType(preferMp4) {
    const mp4Types = ['video/mp4;codecs=avc1.42E01E', 'video/mp4;codecs=avc1', 'video/mp4'];
    if (preferMp4) {
      for (const mt of mp4Types) {
        if (MediaRecorder.isTypeSupported(mt)) return mt;
      }
    }
    if (MediaRecorder.isTypeSupported('video/webm;codecs=vp9')) return 'video/webm;codecs=vp9';
    if (MediaRecorder.isTypeSupported('video/webm;codecs=vp8')) return 'video/webm;codecs=vp8';
    return 'video/webm';
  }

  function recordVideo(frames, fps, mimeType) {
    return new Promise((resolve, reject) => {
      const canvas = document.createElement('canvas');
      const ctx = canvas.getContext('2d');
      const img = new Image();
      img.onload = () => {
        canvas.width = img.width;
        canvas.height = img.height;
        const recorder = new MediaRecorder(canvas.captureStream(fps), { mimeType, videoBitsPerSecond: 5000000 });
        const chunks = [];
        recorder.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
        recorder.onstop = () => resolve(new Blob(chunks, { type: mimeType.split(';')[0] }));
        recorder.onerror = () => reject(new Error('MediaRecorder error'));
        recorder.start();
        let fi = 0;
        const iv = setInterval(() => {
          if (fi >= frames.length) {
            clearInterval(iv);
            recorder.stop();
            return;
          }
          const frameImg = new Image();
          frameImg.onload = () => {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(frameImg, 0, 0);
          };
          frameImg.src = frames[fi++];
        }, 1000 / fps);
      };
      img.src = frames[0];
    });
  }

  function recordVideoAsWebM(frames, fps) {
    return recordVideo(frames, fps, getSupportedMimeType(false));
  }

  async function recordVideoAsMp4(frames, fps) {
    const mimeType = getSupportedMimeType(true);
    return { blob: await recordVideo(frames, fps, mimeType), isMp4: mimeType.startsWith('video/mp4') };
  }

  function wireExportButtons() {
    const bindExport = (btnId, busyKey, idleKey, taskFn) => {
      const btn = id$(btnId);
      if (!btn) return;
      btn.addEventListener('click', async () => {
        btn.blur();
        setBusy(btn, true, busyKey, idleKey);
        try {
          await taskFn();
        } catch (e) {
          toast(t('msg.error', { msg: e.message }), 'error');
          console.error(e);
        }
        setBusy(btn, false, busyKey, idleKey);
      });
    };

    bindExport('g-dl-zip', 'export.zip.busy', 'export.zip', async () => {
      const frames = await gCaptureAllFrames();
      const zip = new JSZip();
      frames.forEach((f, i) => zip.file(`mhgraph_${String(i).padStart(4, '0')}.png`, f.split(',')[1], { base64: true }));
      saveAs(await zip.generateAsync({ type: 'blob' }), `${val('g-algo')}_${val('g-problem')}_plots.zip`);
    });

    bindExport('g-dl-webm', 'export.webm.busy', 'export.webm', async () => {
      const blob = await recordVideoAsWebM(await gCaptureAllFrames(), readRunInt('g-fps', 10));
      saveAs(blob, `${val('g-algo')}_${val('g-problem')}_animation.webm`);
    });

    bindExport('g-dl-mp4', 'export.mp4.busy', 'export.mp4', async () => {
      const { blob, isMp4 } = await recordVideoAsMp4(await gCaptureAllFrames(), readRunInt('g-fps', 10));
      if (!isMp4) toast(t('msg.mp4Unsupported'), 'warning');
      saveAs(blob, `${val('g-algo')}_${val('g-problem')}_animation.${isMp4 ? 'mp4' : 'webm'}`);
    });

    bindExport('t-dl-zip', 'export.zip.busy', 'export.zip', async () => {
      const frames = await tCaptureAllFrames();
      const zip = new JSZip();
      frames.forEach((f, i) => zip.file(`trajectory_${String(i).padStart(4, '0')}.png`, f.split(',')[1], { base64: true }));
      saveAs(await zip.generateAsync({ type: 'blob' }), 'trajectory_plots.zip');
    });

    bindExport('t-dl-webm', 'export.webm.busy', 'export.webm', async () => {
      const blob = await recordVideoAsWebM(await tCaptureAllFrames(), readRunInt('t-fps', 10));
      saveAs(blob, 'trajectory_animation.webm');
    });

    bindExport('t-dl-mp4', 'export.mp4.busy', 'export.mp4', async () => {
      const { blob, isMp4 } = await recordVideoAsMp4(await tCaptureAllFrames(), readRunInt('t-fps', 10));
      if (!isMp4) toast(t('msg.mp4Unsupported'), 'warning');
      saveAs(blob, `trajectory_animation.${isMp4 ? 'mp4' : 'webm'}`);
    });

    bindExport('c-dl-zip', 'export.zip.busy', 'export.zip', async () => {
      const frames = await cCaptureAllFrames();
      const zip = new JSZip();
      frames.forEach((f, i) => zip.file(`gen_cat_${String(i).padStart(4, '0')}.png`, f.split(',')[1], { base64: true }));
      saveAs(await zip.generateAsync({ type: 'blob' }), `${val('c-algo')}_${val('c-problem')}_plots.zip`);
    });

    bindExport('c-dl-webm', 'export.webm.busy', 'export.webm', async () => {
      const blob = await recordVideoAsWebM(await cCaptureAllFrames(), readRunInt('c-fps', 5));
      saveAs(blob, `${val('c-algo')}_${val('c-problem')}_animation.webm`);
    });

    bindExport('c-dl-mp4', 'export.mp4.busy', 'export.mp4', async () => {
      const { blob, isMp4 } = await recordVideoAsMp4(await cCaptureAllFrames(), readRunInt('c-fps', 5));
      if (!isMp4) toast(t('msg.mp4Unsupported'), 'warning');
      saveAs(blob, `${val('c-algo')}_${val('c-problem')}_animation.${isMp4 ? 'mp4' : 'webm'}`);
    });
  }

  // =========================================================================
  // 16. Persistence (snapshot, apply, save, restore, reset)
  // =========================================================================
  function readDomParamRawValues(pluginId, group, prefix, skipNames) {
    const out = {};
    for (const def of defsOf(pluginId, group)) {
      if (skipNames && skipNames.has(def.name)) continue;
      if (def.type === 'function') continue;
      const el = id$(fieldId(prefix, def.name));
      if (!el) continue;
      if (def.type === 'boolean') {
        out[def.name] = Boolean(el.checked);
      } else if (def.type === 'array' || def.type === 'matrix') {
        const res = def.type === 'matrix' ? parseMatrixInput(el.value) : parseArrayInput(el.value);
        if (res.ok && !res.omit) out[def.name] = el.value;
      } else if (def.type === 'string' || def.type === 'select') {
        out[def.name] = el.value;
      } else {
        const raw = el.value.trim();
        if (raw === '' && def.nullable) {
          out[def.name] = null;
        } else {
          const parsed = def.type === 'integer' ? parseInt(raw, 10) : parseFloat(raw);
          if (Number.isFinite(parsed)) out[def.name] = clamp(parsed, def.min, def.max);
        }
      }
    }
    return out;
  }

  function snapshotTab(tabKey) {
    if (tabKey === 'graph') {
      const algo = val('g-algo');
      const problem = val('g-problem');
      const prevAlgoMap = (state.settings.graph && state.settings.graph.algoParams) ? { ...state.settings.graph.algoParams } : {};
      if (algo) prevAlgoMap[algo] = readDomParamRawValues(algo, 'algorithm', 'gp');

      const shared = sharedCommonParamNames(algo);
      const curProbParams = problem ? readDomParamRawValues(problem, 'problem', 'gpp', shared) : {};
      const prevProbById = (state.settings.graph && state.settings.graph.problemParamsById) ? { ...state.settings.graph.problemParamsById } : {};
      if (problem) prevProbById[problem] = curProbParams;

      return {
        algo,
        problem,
        algoParams: prevAlgoMap,
        problemParams: curProbParams,
        problemParamsById: prevProbById,
        run: {
          seed: readRunInt('g-seed', 0),
          iterations: readRunInt('g-iters', 50),
          population: readRunInt('g-pop', 30),
          fps: readRunInt('g-fps', 10),
          maxEvaluations: readRunInt('g-maxevals', 0)
        },
        viz: {
          plottype: val('g-plottype'),
          traces: val('g-traces'),
          heatmap: {
            enabled: id$('g-heatmap-toggle').checked,
            brush: Number.isFinite(parseFloat(id$('g-heatmap-brush').value)) ? parseFloat(id$('g-heatmap-brush').value) : 0.5,
            cstart: id$('g-heatmap-cstart').value,
            cend: id$('g-heatmap-cend').value,
            opacity: Number.isFinite(parseFloat(id$('g-heatmap-opacity').value)) ? parseFloat(id$('g-heatmap-opacity').value) : 0.4,
            slope: Number.isFinite(parseFloat(id$('g-heatmap-slope').value)) ? parseFloat(id$('g-heatmap-slope').value) : 0.5
          }
        }
      };
    }

    if (tabKey === 'trajectory') {
      const algos = getCheckedTrajectoryAlgos();
      const problem = val('t-problem');
      const algoParams = (state.settings.trajectory && state.settings.trajectory.algoParams) ? { ...state.settings.trajectory.algoParams } : {};
      REAL_ALGOS.forEach((pl) => {
        algoParams[pl.meta.id] = readDomParamRawValues(pl.meta.id, 'algorithm', `tp-${pl.meta.id}`);
      });

      const shared = sharedCommonParamNames(algos);
      const curProbParams = problem ? readDomParamRawValues(problem, 'problem', 'tpp', shared) : {};
      const prevProbById = (state.settings.trajectory && state.settings.trajectory.problemParamsById) ? { ...state.settings.trajectory.problemParamsById } : {};
      if (problem) prevProbById[problem] = curProbParams;

      return {
        algos,
        algoParams,
        problem,
        problemParams: curProbParams,
        problemParamsById: prevProbById,
        run: {
          seed: readRunInt('t-seed', 115),
          iterations: readRunInt('t-iters', 50),
          population: readRunInt('t-pop', 20),
          fps: readRunInt('t-fps', 10),
          maxEvaluations: readRunInt('t-maxevals', 0)
        }
      };
    }

    if (tabKey === 'optimizer') {
      const algo = val('o-algo');
      const group = activeOptimizerGroup(algo);
      const prevAlgoMap = (state.settings.optimizer && state.settings.optimizer.algoParams) ? { ...state.settings.optimizer.algoParams } : {};
      if (algo) prevAlgoMap[algo] = readDomParamRawValues(algo, 'algorithm', 'op');
      return {
        algo,
        group,
        preset: val('o-preset'),
        expr: id$('o-expr') ? id$('o-expr').value : '',
        dexpr: id$('o-dexpr') ? id$('o-dexpr').value : '',
        d2expr: id$('o-d2expr') ? id$('o-d2expr').value : '',
        algoParams: prevAlgoMap
      };
    }

    // categorical
    const algo = val('c-algo');
    const problem = val('c-problem');
    const prevAlgoMap = (state.settings.categorical && state.settings.categorical.algoParams) ? { ...state.settings.categorical.algoParams } : {};
    if (algo) prevAlgoMap[algo] = readDomParamRawValues(algo, 'algorithm', 'cp');

    const shared = sharedCommonParamNames(algo);
    const curProbParams = problem ? readDomParamRawValues(problem, 'problem', 'cpp', shared) : {};
    const prevProbById = (state.settings.categorical && state.settings.categorical.problemParamsById) ? { ...state.settings.categorical.problemParamsById } : {};
    if (problem) prevProbById[problem] = curProbParams;

    return {
      algo,
      problem,
      algoParams: prevAlgoMap,
      problemParams: curProbParams,
      problemParamsById: prevProbById,
      run: {
        seed: readRunInt('c-seed', 0),
        iterations: readRunInt('c-iters', 50),
        population: readRunInt('c-pop', 20),
        fps: readRunInt('c-fps', 5),
        maxEvaluations: readRunInt('c-maxevals', 0)
      },
      viz: {
        cattype: val('c-cattype')
      }
    };
  }

  function applySettings(tabKey, data) {
    if (!data || typeof data !== 'object') return;
    if (tabKey === 'graph') {
      if (data.run) {
        if (Number.isFinite(data.run.seed)) id$('g-seed').value = String(data.run.seed);
        if (Number.isFinite(data.run.iterations)) id$('g-iters').value = String(clamp(data.run.iterations, 1, Infinity));
        if (Number.isFinite(data.run.population)) id$('g-pop').value = String(clamp(data.run.population, 0, Infinity));
        if (Number.isFinite(data.run.fps)) id$('g-fps').value = String(clamp(data.run.fps, 1, 60));
        if (Number.isFinite(data.run.maxEvaluations)) id$('g-maxevals').value = String(clamp(data.run.maxEvaluations, 0, Infinity));
      }
      if (data.viz) {
        if (data.viz.plottype === '2d' || data.viz.plottype === '3d') id$('g-plottype').value = data.viz.plottype;
        if (['none', 'all', 'smooth'].includes(data.viz.traces)) id$('g-traces').value = data.viz.traces;
        if (data.viz.heatmap) {
          const hm = data.viz.heatmap;
          id$('g-heatmap-toggle').checked = Boolean(hm.enabled);
          id$('g-heatmap-opts').hidden = !hm.enabled;
          if (Number.isFinite(hm.brush)) id$('g-heatmap-brush').value = String(clamp(hm.brush, 0.01, Infinity));
          if (typeof hm.cstart === 'string') id$('g-heatmap-cstart').value = hm.cstart;
          if (typeof hm.cend === 'string') id$('g-heatmap-cend').value = hm.cend;
          if (Number.isFinite(hm.opacity)) id$('g-heatmap-opacity').value = String(clamp(hm.opacity, 0.05, 1));
          if (Number.isFinite(hm.slope)) {
            const sl = clamp(hm.slope, 0.05, 0.95);
            id$('g-heatmap-slope').value = String(sl);
            id$('g-heatmap-slope-val').textContent = sl.toFixed(2);
          }
        }
      }
      return;
    }

    if (tabKey === 'trajectory') {
      if (data.run) {
        if (Number.isFinite(data.run.seed)) id$('t-seed').value = String(data.run.seed);
        if (Number.isFinite(data.run.iterations)) id$('t-iters').value = String(clamp(data.run.iterations, 1, Infinity));
        if (Number.isFinite(data.run.population)) id$('t-pop').value = String(clamp(data.run.population, 0, Infinity));
        if (Number.isFinite(data.run.fps)) id$('t-fps').value = String(clamp(data.run.fps, 1, 60));
        if (Number.isFinite(data.run.maxEvaluations)) id$('t-maxevals').value = String(clamp(data.run.maxEvaluations, 0, Infinity));
      }
      return;
    }

    if (tabKey === 'optimizer') {
      return;
    }

    if (tabKey === 'categorical') {
      if (data.run) {
        if (Number.isFinite(data.run.seed)) id$('c-seed').value = String(data.run.seed);
        if (Number.isFinite(data.run.iterations)) id$('c-iters').value = String(clamp(data.run.iterations, 1, Infinity));
        if (Number.isFinite(data.run.population)) id$('c-pop').value = String(clamp(data.run.population, 1, Infinity));
        if (Number.isFinite(data.run.fps)) id$('c-fps').value = String(clamp(data.run.fps, 1, 60));
        if (Number.isFinite(data.run.maxEvaluations)) id$('c-maxevals').value = String(clamp(data.run.maxEvaluations, 0, Infinity));
      }
      if (data.viz && ['problem', 'character', 'color', 'number', 'value', 'colorvalue'].includes(data.viz.cattype)) {
        id$('c-cattype').value = data.viz.cattype;
      }
    }
  }

  function defaultTabSettings(tabKey) {
    if (tabKey === 'graph') {
      return {
        algo: 'de',
        problem: 'goldsteinprice',
        algoParams: {},
        problemParams: {},
        problemParamsById: {},
        run: { seed: 0, iterations: 50, population: 30, fps: 10, maxEvaluations: 0 },
        viz: {
          plottype: '2d',
          traces: 'none',
          heatmap: { enabled: false, brush: 0.5, cstart: '#0000ff', cend: '#ff0000', opacity: 0.4, slope: 0.5 }
        }
      };
    }
    if (tabKey === 'trajectory') {
      return {
        algos: [...DEFAULT_TRAJ_ALGOS],
        algoParams: {},
        problem: 'ackley',
        problemParams: {},
        problemParamsById: { 'partition-real': { numDims: 500 }, 'subset-real': { numDims: 500 } },
        run: { seed: 115, iterations: 60, population: 25, fps: 10, maxEvaluations: 0 }
      };
    }
    if (tabKey === 'optimizer') {
      return {
        algo: 'brent',
        group: 'root-finding',
        preset: 'sqrt2',
        algoParams: {}
      };
    }
    return {
      algo: 'ga-permutation',
      problem: 'tsp',
      algoParams: {},
      problemParams: {},
      problemParamsById: { 'knapsack-categorical': { knapsackCapacity: 100, totalPossibleElements: 20, maxCost: 20, maxValue: 20 } },
      run: { seed: 0, iterations: 50, population: 25, fps: 5, maxEvaluations: 0 },
      viz: { cattype: 'problem' }
    };
  }

  function saveSettingsNow() {
    state.settings = {
      graph: snapshotTab('graph'),
      trajectory: snapshotTab('trajectory'),
      categorical: snapshotTab('categorical'),
      optimizer: snapshotTab('optimizer')
    };
    store.setJSON('settings', state.settings);
  }

  const saveSettings = debounce(saveSettingsNow, 300);

  function sanitizeSavedTab(tabKey, raw) {
    const def = defaultTabSettings(tabKey);
    if (!raw || typeof raw !== 'object') return def;

    const validIds = (list) => new Set(list.map((p) => p.meta.id));
    if (tabKey === 'graph') {
      const aSet = validIds(REAL_ALGOS);
      const pSet = validIds(PROB_2D_LIST);
      return {
        algo: aSet.has(raw.algo) ? raw.algo : def.algo,
        problem: pSet.has(raw.problem) ? raw.problem : def.problem,
        algoParams: raw.algoParams && typeof raw.algoParams === 'object' ? raw.algoParams : {},
        problemParams: raw.problemParams && typeof raw.problemParams === 'object' ? raw.problemParams : {},
        problemParamsById: raw.problemParamsById && typeof raw.problemParamsById === 'object' ? raw.problemParamsById : {},
        run: { ...def.run, ...(raw.run || {}) },
        viz: {
          ...def.viz,
          ...(raw.viz || {}),
          heatmap: { ...def.viz.heatmap, ...((raw.viz && raw.viz.heatmap) || {}) }
        }
      };
    }

    if (tabKey === 'trajectory') {
      const aSet = validIds(REAL_ALGOS);
      const pSet = validIds(PROB_TRAJ_LIST);
      const validAlgos = Array.isArray(raw.algos) ? raw.algos.filter((id) => aSet.has(id)) : def.algos;
      return {
        algos: validAlgos.length > 0 ? validAlgos : def.algos,
        algoParams: raw.algoParams && typeof raw.algoParams === 'object' ? raw.algoParams : {},
        problem: pSet.has(raw.problem) ? raw.problem : def.problem,
        problemParams: raw.problemParams && typeof raw.problemParams === 'object' ? raw.problemParams : def.problemParams,
        problemParamsById: raw.problemParamsById && typeof raw.problemParamsById === 'object' ? raw.problemParamsById : def.problemParamsById,
        run: { ...def.run, ...(raw.run || {}) }
      };
    }

    if (tabKey === 'optimizer') {
      const aSet = validIds(OPT_LIST);
      return {
        algo: aSet.has(raw.algo) ? raw.algo : def.algo,
        group: typeof raw.group === 'string' ? raw.group : def.group,
        preset: typeof raw.preset === 'string' ? raw.preset : def.preset,
        expr: typeof raw.expr === 'string' ? raw.expr : undefined,
        dexpr: typeof raw.dexpr === 'string' ? raw.dexpr : undefined,
        d2expr: typeof raw.d2expr === 'string' ? raw.d2expr : undefined,
        algoParams: raw.algoParams && typeof raw.algoParams === 'object' ? raw.algoParams : {}
      };
    }

    const aSet = validIds(CAT_ALGOS);
    const pSet = validIds(PROB_CAT_LIST);
    return {
      algo: aSet.has(raw.algo) ? raw.algo : def.algo,
      problem: pSet.has(raw.problem) ? raw.problem : def.problem,
      algoParams: raw.algoParams && typeof raw.algoParams === 'object' ? raw.algoParams : {},
      problemParams: raw.problemParams && typeof raw.problemParams === 'object' ? raw.problemParams : def.problemParams,
      problemParamsById: raw.problemParamsById && typeof raw.problemParamsById === 'object' ? raw.problemParamsById : def.problemParamsById,
      run: { ...def.run, ...(raw.run || {}) },
      viz: { ...def.viz, ...(raw.viz || {}) }
    };
  }

  function restoreAll() {
    const saved = store.getJSON('settings', null);
    const gSnap = sanitizeSavedTab('graph', saved && saved.graph);
    const tSnap = sanitizeSavedTab('trajectory', saved && saved.trajectory);
    const cSnap = sanitizeSavedTab('categorical', saved && saved.categorical);
    const oSnap = sanitizeSavedTab('optimizer', saved && saved.optimizer);

    state.settings = { graph: gSnap, trajectory: tSnap, categorical: cSnap, optimizer: oSnap };

    buildGraph(gSnap);
    applySettings('graph', gSnap);

    buildTrajectory(tSnap);
    applySettings('trajectory', tSnap);

    buildCategorical(cSnap);
    applySettings('categorical', cSnap);

    buildOptimizer(oSnap);
    applySettings('optimizer', oSnap);

    const savedTab = store.get('tab', 'graph');
    if (['graph', 'trajectory', 'categorical', 'optimizer'].includes(savedTab)) {
      activateTab(savedTab, false);
    } else {
      activateTab('graph', false);
    }
  }

  function resetTab(tabKey) {
    const def = defaultTabSettings(tabKey);
    state.settings[tabKey] = def;
    if (tabKey === 'graph') {
      buildGraph(def);
      applySettings('graph', def);
    } else if (tabKey === 'trajectory') {
      buildTrajectory(def);
      applySettings('trajectory', def);
    } else if (tabKey === 'optimizer') {
      buildOptimizer(def);
      applySettings('optimizer', def);
    } else {
      buildCategorical(def);
      applySettings('categorical', def);
    }
    saveSettingsNow();
    toast(t('msg.settingsReset'), 'info');
  }

  // =========================================================================
  // 17. Help Dialog
  // =========================================================================
  function renderHelpBody() {
    const body = id$('help-body');
    if (!body) return;
    body.textContent = '';

    const addP = (text) => {
      const p = document.createElement('p');
      p.textContent = text;
      body.appendChild(p);
    };
    const addH3 = (text) => {
      const h = document.createElement('h3');
      h.textContent = text;
      body.appendChild(h);
    };

    addP(t('help.intro'));

    addH3(t('tab.graph'));
    addP(t('help.tab.graph'));

    addH3(t('tab.trajectory'));
    addP(t('help.tab.trajectory'));

    addH3(t('tab.categorical'));
    addP(t('help.tab.categorical'));

    addH3(t('tab.optimizer'));
    addP(t('help.tab.optimizer'));

    addH3(t('section.algoParams'));
    addP(t('help.params'));

    addH3(t('section.run'));
    addP(t('help.run'));

    addH3(t('section.export'));
    addP(t('help.export'));

    addH3(t('section.references'));
    addP(t('help.references'));

    addH3(t('help.shortcuts'));
    addP(t('help.shortcuts.intro'));

    const table = document.createElement('table');
    table.className = 'shortcuts-table';
    const tbody = document.createElement('tbody');
    [
      ['help.key.space', 'help.key.space.action'],
      ['help.key.left', 'help.key.left.action'],
      ['help.key.right', 'help.key.right.action'],
      ['help.key.home', 'help.key.home.action'],
      ['help.key.r', 'help.key.r.action'],
      ['help.key.help', 'help.key.help.action']
    ].forEach(([keyKey, actionKey]) => {
      const tr = document.createElement('tr');
      const td1 = document.createElement('td');
      const kbd = document.createElement('kbd');
      kbd.textContent = t(keyKey);
      td1.appendChild(kbd);
      const td2 = document.createElement('td');
      td2.textContent = t(actionKey);
      tr.appendChild(td1);
      tr.appendChild(td2);
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    body.appendChild(table);

    addH3(t('help.about'));
    const aboutP = document.createElement('p');
    aboutP.appendChild(document.createTextNode(t('help.about.text') + ' '));
    const repoLink = document.createElement('a');
    repoLink.href = 'https://github.com/erickfmm/ANMetaL';
    repoLink.target = '_blank';
    repoLink.rel = 'noopener noreferrer';
    repoLink.textContent = 'https://github.com/erickfmm/ANMetaL';
    aboutP.appendChild(repoLink);
    body.appendChild(aboutP);
  }

  function openHelpDialog() {
    const dlg = id$('help-dialog');
    if (!dlg) return;
    if (dlg.open) return;
    if (typeof dlg.showModal === 'function') {
      dlg.showModal();
    } else {
      dlg.setAttribute('open', '');
    }
  }

  function closeDialog(dlg) {
    if (!dlg) return;
    if (typeof dlg.close === 'function' && dlg.open) {
      dlg.close();
    } else {
      dlg.removeAttribute('open');
    }
  }

  function initHelpDialog() {
    renderHelpBody();
    const dlg = id$('help-dialog');
    const openBtn = id$('help-open');
    const closeBtn = id$('help-close');

    if (openBtn) {
      openBtn.addEventListener('click', () => {
        openHelpDialog();
        openBtn.blur();
      });
    }
    if (closeBtn) {
      closeBtn.addEventListener('click', () => closeDialog(dlg));
    }
    if (dlg) {
      dlg.addEventListener('click', (e) => {
        if (e.target === dlg) closeDialog(dlg);
      });
    }

    const copyDlg = id$('copy-dialog');
    const copyClose = id$('copy-close');
    if (copyClose) copyClose.addEventListener('click', () => closeDialog(copyDlg));
    if (copyDlg) {
      copyDlg.addEventListener('click', (e) => {
        if (e.target === copyDlg) closeDialog(copyDlg);
      });
    }
  }

  // =========================================================================
  // 18. Keyboard Shortcuts
  // =========================================================================
  function runActiveTab() {
    if (state.tab === 'graph') runGraph();
    else if (state.tab === 'trajectory') runTrajectory();
    else if (state.tab === 'optimizer') runOptimizer();
    else runCategorical();
  }

  function initShortcuts() {
    document.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.altKey || e.metaKey) return;
      if (document.querySelector('dialog[open]')) return;
      const target = e.target;
      if (target) {
        const tag = target.tagName;
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || tag === 'BUTTON' || tag === 'A') return;
        if (target.isContentEditable) return;
      }

      const tr = transports[state.tab];
      if (e.key === ' ' || e.code === 'Space') {
        e.preventDefault();
        if (tr) tr.toggle();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        if (tr) tr.step(-1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        if (tr) tr.step(1);
      } else if (e.key === 'Home') {
        e.preventDefault();
        if (tr) tr.goTo(0);
      } else if (e.key === 'End') {
        e.preventDefault();
        if (tr) tr.goTo(Number.MAX_SAFE_INTEGER);
      } else if (e.key === 'r' || e.key === 'R') {
        runActiveTab();
      } else if (e.key === '?') {
        e.preventDefault();
        openHelpDialog();
      }
    });
  }

  // =========================================================================
  // 19. Mobile Bar & Tab Switching
  // =========================================================================
  function activePrefix() {
    return state.tab === 'graph' ? 'g' : state.tab === 'trajectory' ? 't' : state.tab === 'optimizer' ? 'o' : 'c';
  }

  function syncMobileBar() {
    const p = activePrefix();
    const mbRun = id$('mb-run');
    const mbPlay = id$('mb-play');
    const mbStop = id$('mb-stop');
    const mbSlider = id$('mb-slider');
    const mbLabel = id$('mb-label');
    if (!mbSlider) return;

    if (p === 'o') {
      mbRun.disabled = false;
      mbPlay.disabled = true;
      mbStop.disabled = true;
      mbSlider.disabled = true;
      mbSlider.min = '0';
      mbSlider.max = '0';
      mbSlider.value = '0';
      mbLabel.textContent = '—';
      return;
    }

    const srcSlider = id$(`${p}-slider`);
    const srcLabel = id$(`${p}-slider-label`);
    const srcPlay = id$(`${p}-play`);
    const srcStop = id$(`${p}-stop`);
    const srcRun = id$(`${p}-run`);
    if (!srcSlider) return;

    mbRun.disabled = srcRun.disabled;
    mbPlay.disabled = srcPlay.disabled;
    mbStop.disabled = srcStop.disabled;
    mbSlider.disabled = srcSlider.disabled;
    mbSlider.min = srcSlider.min;
    mbSlider.max = srcSlider.max;
    mbSlider.value = srcSlider.value;

    const total = parseInt(srcSlider.max, 10) + (srcSlider.disabled ? 0 : 1);
    const cur = srcSlider.disabled ? 0 : (parseInt(srcSlider.value, 10) || 0) + 1;
    mbLabel.textContent = `${cur} / ${total}`;
    if (srcLabel) mbLabel.title = srcLabel.textContent;
  }

  function initMobileBar() {
    const mbRun = id$('mb-run');
    const mbPlay = id$('mb-play');
    const mbStop = id$('mb-stop');
    const mbSlider = id$('mb-slider');

    if (mbRun) {
      mbRun.addEventListener('click', () => {
        runActiveTab();
        mbRun.blur();
      });
    }
    if (mbPlay) {
      mbPlay.addEventListener('click', () => {
        if (transports[state.tab]) transports[state.tab].play();
        mbPlay.blur();
      });
    }
    if (mbStop) {
      mbStop.addEventListener('click', () => {
        if (transports[state.tab]) transports[state.tab].stop();
        mbStop.blur();
      });
    }
    if (mbSlider) {
      mbSlider.addEventListener('input', () => {
        const p = activePrefix();
        const srcSlider = id$(`${p}-slider`);
        if (!srcSlider || srcSlider.disabled) return;
        srcSlider.value = mbSlider.value;
        srcSlider.dispatchEvent(new Event('input', { bubbles: true }));
      });
    }
  }

  function activateTab(tabKey, persist) {
    state.tab = tabKey;
    document.querySelectorAll('.tab-btn').forEach((btn) => {
      const active = btn.dataset.tabkey === tabKey;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    document.querySelectorAll('.tab-panel').forEach((panel) => {
      const active = panel.dataset.tabkey === tabKey;
      panel.classList.toggle('active', active);
    });
    updateTabDesc();
    syncMobileBar();
    if (persist) store.set('tab', tabKey);
  }

  // =========================================================================
  // 20. Resilient Boot & Initialization
  // =========================================================================
  function loadScript(src) {
    return new Promise((resolve) => {
      const s = document.createElement('script');
      s.src = src;
      s.onload = () => resolve(true);
      s.onerror = () => resolve(false);
      document.head.appendChild(s);
    });
  }

  function showFatalBanner(titleText, bodyText) {
    const banner = id$('fatal-banner');
    if (!banner) return;
    banner.textContent = '';
    const h = document.createElement('p');
    h.className = 'banner-title';
    h.textContent = titleText;
    const p = document.createElement('p');
    p.className = 'banner-text';
    p.textContent = bodyText;
    banner.appendChild(h);
    banner.appendChild(p);
    banner.hidden = false;
  }

  function wireControls() {
    // Tabs
    document.querySelectorAll('.tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        activateTab(btn.dataset.tabkey, true);
      });
    });

    // Language & Theme
    id$('lang-select').addEventListener('change', () => {
      setLang(id$('lang-select').value);
    });
    id$('theme-toggle').addEventListener('click', () => {
      toggleTheme();
      id$('theme-toggle').blur();
    });

    // Tab 1 changes
    id$('g-algo').addEventListener('change', () => {
      const algoId = val('g-algo');
      const saved = state.settings.graph.algoParams && state.settings.graph.algoParams[algoId];
      updateGraphDescriptions();
      renderAlgoParams('g-algo-params', 'gp', algoId, saved);
      renderReferences('graph');
      saveSettings();
    });
    id$('g-problem').addEventListener('change', () => {
      const probId = val('g-problem');
      const saved = state.settings.graph.problemParamsById && state.settings.graph.problemParamsById[probId];
      updateGraphDescriptions();
      renderProblemParams('graph', 'gpp', 'g-sec-problemParams', 'g-problem-params', probId, val('g-algo'), saved);
      renderReferences('graph');
      saveSettings();
    });
    id$('g-plottype').addEventListener('change', () => {
      if (gHistory.length > 0) gRenderFrame(parseInt(id$('g-slider').value, 10) || 0);
    });
    id$('g-traces').addEventListener('change', () => {
      if (gHistory.length > 0) gRenderFrame(parseInt(id$('g-slider').value, 10) || 0);
    });
    id$('g-heatmap-toggle').addEventListener('change', () => {
      id$('g-heatmap-opts').hidden = !id$('g-heatmap-toggle').checked;
      if (gHistory.length > 0) gRenderFrame(parseInt(id$('g-slider').value, 10) || 0);
    });
    id$('g-heatmap-slope').addEventListener('input', () => {
      id$('g-heatmap-slope-val').textContent = parseFloat(id$('g-heatmap-slope').value).toFixed(2);
      if (gHistory.length > 0 && id$('g-heatmap-toggle').checked) {
        gRenderFrame(parseInt(id$('g-slider').value, 10) || 0);
      }
    });
    ['g-heatmap-brush', 'g-heatmap-cstart', 'g-heatmap-cend', 'g-heatmap-opacity'].forEach((hid) => {
      id$(hid).addEventListener('change', () => {
        if (gHistory.length > 0 && id$('g-heatmap-toggle').checked) {
          gRenderFrame(parseInt(id$('g-slider').value, 10) || 0);
        }
      });
    });

    // Tab 2 changes
    id$('t-problem').addEventListener('change', () => {
      const probId = val('t-problem');
      const saved = state.settings.trajectory.problemParamsById && state.settings.trajectory.problemParamsById[probId];
      renderProblemParams('trajectory', 'tpp', 't-sec-problemParams', 't-problem-params', probId, getCheckedTrajectoryAlgos(), saved);
      updateTrajectoryMeta();
      renderReferences('trajectory');
      saveSettings();
    });
    id$('t-algos').addEventListener('change', (e) => {
      if (e.target.classList.contains('t-algo-cb')) {
        const w = id$(`t-acc-wrap-${e.target.value}`);
        if (w) w.hidden = !e.target.checked;
        updateTrajectoryMeta();
        renderReferences('trajectory');
        saveSettings();
      }
    });
    const tFilter = id$('t-algo-filter');
    if (tFilter) tFilter.addEventListener('input', filterTrajectoryAlgoCheckboxes);
    const tPresetBtn = id$('t-algo-preset');
    if (tPresetBtn) {
      tPresetBtn.addEventListener('click', () => {
        const set = new Set(DEFAULT_TRAJ_ALGOS);
        document.querySelectorAll('.t-algo-cb').forEach((cb) => {
          cb.checked = set.has(cb.value);
          const w = id$(`t-acc-wrap-${cb.value}`);
          if (w) w.hidden = !cb.checked;
        });
        updateTrajectoryMeta();
        renderReferences('trajectory');
        saveSettings();
        tPresetBtn.blur();
      });
    }
    const tClearBtn = id$('t-algo-clear');
    if (tClearBtn) {
      tClearBtn.addEventListener('click', () => {
        document.querySelectorAll('.t-algo-cb').forEach((cb) => {
          cb.checked = false;
          const w = id$(`t-acc-wrap-${cb.value}`);
          if (w) w.hidden = true;
        });
        updateTrajectoryMeta();
        renderReferences('trajectory');
        saveSettings();
        tClearBtn.blur();
      });
    }

    // Tab 4 changes (Numeric Optimizers)
    id$('o-algo').addEventListener('change', () => {
      const algoId = val('o-algo');
      const group = activeOptimizerGroup(algoId);
      const saved = state.settings.optimizer && state.settings.optimizer.algoParams && state.settings.optimizer.algoParams[algoId];
      renderAlgoParams('o-algo-params', 'op', algoId, saved);
      populateOptimizerPresets(group);
      applyOptimizerPreset(group, val('o-preset'), true);
      updateOptimizerMeta();
      renderReferences('optimizer');
      saveSettings();
    });
    id$('o-preset').addEventListener('change', () => {
      const group = activeOptimizerGroup(val('o-algo'));
      applyOptimizerPreset(group, val('o-preset'), true);
      saveSettings();
    });

    // Tab 3 changes
    id$('c-algo').addEventListener('change', () => {
      const algoId = val('c-algo');
      const saved = state.settings.categorical.algoParams && state.settings.categorical.algoParams[algoId];
      updateCategoricalDescriptions();
      renderAlgoParams('c-algo-params', 'cp', algoId, saved);
      renderReferences('categorical');
      saveSettings();
    });
    id$('c-problem').addEventListener('change', () => {
      const probId = val('c-problem');
      const saved = state.settings.categorical.problemParamsById && state.settings.categorical.problemParamsById[probId];
      updateCategoricalDescriptions();
      renderProblemParams('categorical', 'cpp', 'c-sec-problemParams', 'c-problem-params', probId, val('c-algo'), saved);
      renderReferences('categorical');
      saveSettings();
    });
    id$('c-cattype').addEventListener('change', () => {
      if (cHistory.length > 0) cRenderFrame(parseInt(id$('c-slider').value, 10) || 0);
    });

    // Run buttons (sidebar + empty state)
    const wireRun = (btnId, fn) => {
      const btn = id$(btnId);
      if (!btn) return;
      btn.addEventListener('click', () => {
        btn.blur();
        fn();
      });
    };
    wireRun('g-run', runGraph);
    wireRun('g-empty-run', runGraph);
    wireRun('t-run', runTrajectory);
    wireRun('t-empty-run', runTrajectory);
    wireRun('c-run', runCategorical);
    wireRun('c-empty-run', runCategorical);
    wireRun('o-run', runOptimizer);
    wireRun('o-empty-run', runOptimizer);

    // Reset buttons
    id$('g-reset').addEventListener('click', () => { resetTab('graph'); id$('g-reset').blur(); });
    id$('t-reset').addEventListener('click', () => { resetTab('trajectory'); id$('t-reset').blur(); });
    id$('c-reset').addEventListener('click', () => { resetTab('categorical'); id$('c-reset').blur(); });
    id$('o-reset').addEventListener('click', () => { resetTab('optimizer'); id$('o-reset').blur(); });

    // Delegated auto-save on sidebars
    document.querySelectorAll('.sidebar').forEach((aside) => {
      aside.addEventListener('input', saveSettings);
      aside.addEventListener('change', saveSettings);
    });
  }

  async function init() {
    validateI18nKeys();

    // Restore saved language and theme early so even fatal banners are localized & styled
    const savedLang = store.get('lang', 'en');
    currentLang = savedLang === 'es' ? 'es' : 'en';
    state.lang = currentLang;
    document.documentElement.setAttribute('lang', currentLang);
    const langSel = id$('lang-select');
    if (langSel) langSel.value = currentLang;

    const savedTheme = store.get('theme', 'light');
    state.theme = savedTheme === 'dark' ? 'dark' : 'light';
    document.documentElement.classList.toggle('dark', state.theme === 'dark');

    applyI18n();
    updateThemeButton();
    populateTranslatableSelects();

    // 1. Resilient ANMetaL bundle loading
    if (!window.ANMetaL) {
      await loadScript('dist/anmetal.min.js');
    }
    if (!window.ANMetaL) {
      showFatalBanner(t('msg.libMissing.title'), t('msg.libMissing.text'));
      return;
    }

    // 2. Verify required CDN globals
    const missingCdns = [];
    if (!window.Chart) missingCdns.push('Chart.js');
    if (!window.JSZip) missingCdns.push('JSZip');
    if (!window.saveAs) missingCdns.push('FileSaver');
    if (!window.THREE) missingCdns.push('Three.js');
    if (missingCdns.length > 0) {
      showFatalBanner(
        t('msg.cdnMissing.title'),
        t('msg.cdnMissing.text', { list: missingCdns.join(', ') })
      );
      return;
    }

    // 3. Initialize library registry & Chart.js plugins
    A = window.ANMetaL;
    registry = A.plugins;
    REAL_ALGOS = registry.listMetaheuristics({ domain: 'real' });
    CAT_ALGOS = registry.listMetaheuristics({ domain: 'categorical' });
    OPT_LIST = registry.listOptimizers();
    PROB_2D_LIST = registry.listGoldStandards({ domain: 'real', dimensions: 2 });
    PROB_NPHARD_REAL = registry.listGoldStandards({ subcategory: 'nphard-real' });
    PROB_TRAJ_LIST = registry.listGoldStandards({ domain: 'real' });
    PROB_CAT_LIST = registry.listGoldStandards({ domain: 'categorical' });
    updateHeaderSubtitle();

    Chart.register(canvasBgPlugin);
    Chart.register(heatmapPlugin);
    applyChartTheme();

    // 4. Transports
    transports.graph = createTransport({
      prefix: 'g',
      fpsInput: 'g-fps',
      frameCount: () => gHistory.length,
      renderFrame: gRenderFrame,
      labelFor: (idx, total) => t('result.frame', { i: gHistory[idx].iteration, n: idx + 1, total })
    });
    transports.trajectory = createTransport({
      prefix: 't',
      fpsInput: 't-fps',
      frameCount: () => tHistoryMaxIter,
      renderFrame: tRenderCharts,
      labelFor: (idx, total) => t('result.frameTrajectory', { n: idx + 1, total })
    });
    transports.categorical = createTransport({
      prefix: 'c',
      fpsInput: 'c-fps',
      frameCount: () => cHistory.length,
      renderFrame: cRenderFrame,
      labelFor: (idx, total) => t('result.frame', { i: cHistory[idx].iteration, n: idx + 1, total })
    });

    // 5. Wire UI, collapsibles, help, shortcuts, mobile bar, exports, and restore saved settings
    initCollapsibles();
    initRunInfoButtons();
    wireControls();
    wireExportButtons();
    initHelpDialog();
    initShortcuts();
    initMobileBar();
    restoreAll();

    // Expose pure helpers for console verification (§15 Phase 5)
    window.__anmetalViz = {
      buildRefItem,
      formatApaCitation,
      formatBibTeX,
      I18N
    };
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
