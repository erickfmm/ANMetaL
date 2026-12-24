# Plan de implementación: mejora del visualizador de ANMetaL (`index.html`)

- **Repositorio:** `/home/erickfmm/programas/ANMetaL`
- **Commit de partida:** `9ea2ff2` (rama `master`)
- **Fecha del plan:** 2026-12-24
- **Destinatario:** agente implementador, sin conocimiento previo del proyecto
- **Idioma:** el plan está en español. Los identificadores, las claves y los nombres de archivo van en inglés.

## 0. Qué hay que hacer

El visualizador es una página única, `index.html`, que ejecuta algoritmos de la librería ANMetaL y dibuja la evolución de la optimización. Hoy funciona, pero solo usa una parte de los metadatos de la librería, tiene la mitad de la interfaz sin traducir y no tiene tema.

Hay que convertirlo en tres archivos (`index.html`, `styles.css`, `app.js`) y añadir:

1. **Descripciones de parámetros** para todos los campos, incluidos los parámetros de problema, que hoy van ocultos en el código.
2. **Referencias bibliográficas** de cada algoritmo y problema, con aviso de fuentes retractadas, copia de citas y exportación BibTeX.
3. **Idioma EN/ES** para toda la interfaz.
4. **Tema claro/oscuro**, claro por defecto.
5. **Interfaz mejorada** y **responsive**.
6. **Extras:** recordar ajustes, manual de ayuda y atajos de teclado. (Copiar citas y BibTeX va con las referencias.)

**Reglas de oro**

- Solo se crean o modifican `index.html`, `styles.css` y `app.js`, los tres en la raíz del repositorio.
- No se toca `src/`, `dist/`, `tests/`, `package.json`, `rollup.config.mjs` ni `README.md`.
- No se añaden dependencias npm ni se vendorizan librerías. Los CDN actuales se mantienen.
- Los resultados numéricos de las ejecuciones deben ser idénticos a los de hoy con los mismos valores (ver §17.3).
- Si algo de este plan contradice lo que encuentres en el código, el código manda. Anótalo en el informe final.

---

## 1. Contexto

### 1.1 Qué es ANMetaL

ANMetaL («Another Numeric optimization and Metaheuristics Library») es una librería TypeScript sin dependencias, basada en plugins. Cada algoritmo, cada problema de referencia y cada optimizador es un plugin que declara sus metadatos en dos archivos JSON:

- `src/plugins/<categoría>/<id>/meta.json`: nombre y descripción en varios idiomas, etiquetas y referencias.
- `src/plugins/<id>/parameters.json`: esquema de parámetros con etiqueta y descripción en varios idiomas.

El build produce `dist/anmetal.min.js` (UMD, variable global `ANMetaL`) con los 42 plugins empaquetados.

### 1.2 Mapa del repositorio

```text
index.html                 ← visualizador a mejorar (1386 líneas: CSS, HTML y JS embebidos)
styles.css                 ← NO existe; hay que crearlo
app.js                     ← NO existe; hay que crearlo
dist/anmetal.min.js        ← bundle UMD de la librería (ignorado por git; ya está compilado)
src/                       ← código fuente de la librería (no tocar)
tests/                     ← vitest de la librería (no tocar)
package.json               ← scripts: build, test
.opencode/plan/            ← este plan (carpeta ignorada por git)
```

`tsconfig.json` solo incluye `src/**/*.ts`, así que `app.js` en la raíz no afecta al build.

### 1.3 Cómo se abre el visualizador

`index.html` carga `<script src="anmetal.min.js">` con ruta relativa a la raíz, pero el bundle está en `dist/`. Abierta desde la raíz del repositorio, la librería no carga y la página queda en blanco. Por eso el plan incluye una carga con respaldo (§6).

Para servir la página desde la raíz del repositorio:

```bash
python3 -m http.server 8000     # o: npx serve .
# abrir http://localhost:8000/index.html
```

También funciona abriendo `index.html` con `file://`, porque todo son `<script>` y `<link>` sin `fetch()`.

### 1.4 Entorno

- Node `v25.9.0`.
- `npm run build` recompila `dist/`. No hace falta ejecutarlo si `dist/anmetal.min.js` existe.
- `npm test` ejecuta build + vitest. Se usa solo al final para confirmar que nada se rompió.

---

## 2. Alcance

### 2.1 Archivos

| Archivo | Acción | Contenido final |
|---|---|---|
| `index.html` | Reescribir | Solo marcado: cabecera, pestañas, tres paneles, barra móvil, diálogo de ayuda, toasts. Lleva dos scripts inline: el arranque de tema/idioma y la configuración de Tailwind. |
| `styles.css` | Crear | Tokens de tema, componentes y responsive. Sustituye al `<style>` actual. |
| `app.js` | Crear | Toda la lógica. Parte del script inline actual y lo amplía. |

### 2.2 CDN que se mantienen, sin cambios de versión

| Librería | URL | Global |
|---|---|---|
| Tailwind Play CDN | `https://cdn.tailwindcss.com` | `tailwind` |
| Chart.js 4 | `https://cdn.jsdelivr.net/npm/chart.js@4` | `Chart` |
| JSZip 3 | `https://cdn.jsdelivr.net/npm/jszip@3/dist/jszip.min.js` | `JSZip` |
| FileSaver 2 | `https://cdn.jsdelivr.net/npm/file-saver@2/dist/FileSaver.min.js` | `saveAs` |
| Three.js r128 | `https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js` | `THREE` |

### 2.3 Decisiones ya tomadas con el usuario

No volver a preguntar por ellas:

- CSS y JS en archivos propios, en la misma carpeta que `index.html`.
- Tema claro por defecto. No se sigue la preferencia del sistema operativo.
- Idioma por defecto: inglés, como ahora. No se detecta el idioma del navegador.
- La interfaz ofrece exactamente dos idiomas: `en` y `es`.
- Las exportaciones usan el tema activo.
- La semilla de la instancia del problema sigue siendo la misma que la del algoritmo, como hoy.
- No se añaden problemas nuevos a ninguna pestaña.
- Los nombres de los archivos exportados no se traducen.
- Las referencias se muestran en una sección plegable al final del panel lateral de cada pestaña.
- Se incluyen los cuatro extras: copiar citas y BibTeX, recordar ajustes, manual de ayuda y atajos de teclado.

---

## 3. Hechos verificados: API de la librería

Todo lo de esta sección se comprobó ejecutando `dist/anmetal.min.js` con Node.

### 3.1 Registro de plugins

```js
const A = window.ANMetaL;
const registry = A.plugins;
```

Métodos que usa el visualizador:

| Método | Devuelve |
|---|---|
| `registry.listMetaheuristics({ domain: 'real' })` | 12 algoritmos de dominio real |
| `registry.listMetaheuristics({ domain: 'categorical' })` | 2 algoritmos categóricos |
| `registry.listGoldStandards({ domain: 'real', dimensions: 2 })` | 6 problemas 2D |
| `registry.listGoldStandards({ subcategory: 'nphard-real' })` | 2 problemas NP-duro reales |
| `registry.listGoldStandards({ domain: 'categorical' })` | 3 problemas categóricos |
| `registry.get(id)` | el plugin |
| `registry.getMetaheuristic(id)` | el plugin, validando la categoría |
| `registry.getGoldStandard(id)` | ídem |
| `registry.describe(id, lang)` | metadatos ya traducidos a `lang` |
| `A.getLocalizedText(texto, lang)` | `texto[lang]`, o `texto.en` si no existe |

Las listas devuelven objetos plugin con `.meta` y `.parameters`. **Nunca hardcodees la lista de algoritmos o de problemas**: se descubren del registro, como hace ya el código actual.

Contenido actual de cada lista, solo como referencia para probar:

- Dominio real: `abc`, `aco`, `afsa`, `bat`, `blackhole`, `cuckoo`, `firefly`, `greedy`, `greedy-with-leap`, `harmony`, `pso`, `pso-with-leap`.
- Categóricos: `genetic`, `genetic-with-leap`.
- 2D: `camelback`, `goldsteinprice`, `pshubert1`, `pshubert2`, `quartic-2d`, `shubert`.
- NP-duro reales: `partition-real`, `subset-real`.
- Categóricos: `knapsack-categorical`, `sudoku`, `sudoku-optimized`.

### 3.2 Forma de `plugin.meta`

```js
{
  id: "pso",
  version: "2.0.0",
  category: "metaheuristic",        // "metaheuristic" | "optimizer" | "gold_standard"
  subcategory: "swarm-intelligence",
  domain: "real",                   // "real" | "categorical" | "scalar"
  shortName: "PSO",                 // no se traduce
  name: { en: "Particle Swarm Optimization (PSO)", es: "Optimización por Enjambre de Partículas (PSO)" },
  description: { en: "…", es: "…" },
  tags: ["population", "real", "swarm", "continuous"],
  author: "Erick Merino",
  references: [ /* ver §10.1 */ ],
  supportsYielded: true,
  hasLeap: false,
  // Solo en problemas:
  dimensions: 2,                    // número o "n"
  optimizationType: "min",          // "min" | "max"
  theoreticalOptimum: 3,            // número, null (desconocido) o ausente
  defaultLimits: { min: [-2, -2], max: [2, 2] }
}
```

`name`, `description`, `label` y `description` de parámetros son objetos de idiomas (`{ en, es }`).

### 3.3 Forma de `plugin.parameters`

```js
plugin.parameters.parameters = [
  {
    name: "omega",
    type: "float",                  // integer | float | boolean | string | array | function | matrix
    default: 0.5,                   // puede faltar
    min: 0, max: 2, step: 0.01,     // opcionales, independientes entre sí
    nullable: false,                // true => admite null
    required: false,
    group: "algorithm",             // "common" | "algorithm" | "problem"
    label: { en: "Inertia Weight (Omega)", es: "Peso de Inercia (Omega)" },
    description: { en: "…", es: "…" }
  }
];
```

Grupos:

- `common`: `iterations`, `population`, `seed` y, en muchos algoritmos, `verbose`.
- `algorithm`: parámetros propios del algoritmo.
- `problem`: parámetros de creación de la instancia del problema.

**Resolución de valores:** la librería rellena el `default` de cada parámetro que reciba como `undefined`. Para desactivar los saltos de `pso-with-leap` hay que pasar `itsStagnation: null` explícitamente; si se omite la clave, se aplica el valor por defecto `5`.

### 3.4 Parámetros reales que maneja la interfaz

Formato: `nombre:tipo[min,max] step =default`.

**Algoritmos, grupo `common`**

| Algoritmo | iterations | population | seed | verbose |
|---|---|---|---|---|
| `abc` | int[1,] =100 | int[4,] =50 | int =0 | bool =false |
| `aco`, `bat`, `blackhole`, `cuckoo`, `firefly`, `harmony` | int[1,] =100 | int[2,] =50 o 30 | int =0 | bool =false |
| `afsa` | int[1,] =100 | int[2,] =30 | int nullable =0 | bool =false |
| `greedy`, `pso`, `pso-with-leap` | int[1,] =100 | int[2,] =30 | int =42 | no declara |
| `genetic`, `genetic-with-leap` | int[1,] =100 | int[4,] =30 | int =42 | bool =false |

**Algoritmos, grupo `algorithm`**

| Algoritmo | Parámetros |
|---|---|
| `abc` | `limit`:int[1,] =20 |
| `aco` | `evaporationRate`:float[0,1] s.01 =0.1; `alpha`:float[0,5] s.05 =1; `beta`:float[0,5] s.05 =2 |
| `afsa` | `visualDistancePercentage`:float[0.01,1] =0.1; `velocityPercentage`:float[0.01,2] =0.3; `nPointsToChoose`:int[1,] =1; `crowdedPercentage`:float[0,1] =0.9; `stagnationVariation`:float[0,1] =0.2; `itsStagnation`:int[1,] =5; `leapPercentage`:float[0,1] =0.5 |
| `bat` | `fmin`:float[0,] s.05 =0; `fmax`:float[0.01,] s.05 =2; `A`:float[0,2] s.05 =0.5; `r0`:float[0,1] s.05 =0.5 |
| `blackhole` | ninguno |
| `cuckoo` | `pa`:float[0,1] =0.25 |
| `firefly` | `alpha`:float[0,2] s.05 =0.5; `beta0`:float[0,5] s.05 =1; `gamma`:float[0,10] s.05 =1 |
| `greedy` | ninguno |
| `greedy-with-leap` | `stagnationVariation`:float[0,1] =0.2; `itsStagnation`:int[1,] =5; `leapPercentage`:float[0,1] =0.5 |
| `harmony` | `hmcr`:float[0,1] =0.9; `par`:float[0,1] =0.3; `bw`:float[0,5] =0.2 |
| `pso` | `omega`:float[0,2] =0.5; `phiP`:float[0,4] =1; `phiG`:float[0,4] =1 |
| `pso-with-leap` | los de `pso` y `stagnationVariation`:float[0,1] =0.2; `itsStagnation`:int[1,] **nullable** =5; `leapPercentage`:float[0,1] =0.5 |
| `genetic` | `elitistPercentage`:float[0.05,1] s.05 =0.3; `mutability`:float[0,1] =0.1; `fidelity`:bool =true; `mutationInParents`:bool =true |
| `genetic-with-leap` | los de `genetic` y los tres de salto de `pso-with-leap` (sin nullable) |

**Problemas, grupo `problem`**

| Problema | Parámetros |
|---|---|
| Los seis problemas 2D | ninguno |
| `partition-real`, `subset-real` | `seed`:int =0; `numDims`:int[2,] =10; `data`:array nullable |
| `knapsack-categorical` | `knapsackCapacity`:float[1,] =50; `totalPossibleElements`:int[2,] =20; `seed`:int =0; `maxCost`:float[0.1,] =20; `maxValue`:float[0.1,] =20; `elements`:array nullable |
| `sudoku` | `initialState`:matrix nullable; `categories`:array =[1..9] |
| `sudoku-optimized` | `initialState`:matrix nullable |

Los parámetros `float` sin `step` explícito usan paso 0.01. Observa que `bat.fmin` tiene `min` pero no `max`: no lleva slider.

### 3.5 Ejecución de un algoritmo

```js
const problem = registry.getGoldStandard("goldsteinprice").create(paramsDelProblema);
const algo = registry.getMetaheuristic("pso");

for (const frame of algo.runYielded(problem, { iterations: 50, population: 30, seed: 0, ...paramsDelAlgoritmo })) {
  // frame = { iteration, bestFitness, bestBinPoint, points: any[][], fitnesses: number[] }
}
```

- **El número de fotogramas varía según el algoritmo.** Con 50 iteraciones, `abc`, `aco` y `bat` producen 50 fotogramas; `firefly` y `harmony`, 51; `pso` y `genetic`, 52. Usa siempre `history.length`; nunca calcules el total a partir de `iterations`.
- Los problemas de minimización buscan el valor más bajo; `knapsack-categorical` es de maximización (`toMax: true`).

### 3.6 Instancias de problema

| Problema | `limits` | `ndims` | `theoreticalOptimum` | `categorics` |
|---|---|---|---|---|
| `goldsteinprice` | `{ min: [-2,-2], max: [2,2] }` | 2 | 3 | no |
| `partition-real` | `{ min: 0, max: 10 }` | `numDims + 2` | 0 | no |
| `knapsack-categorical` | no | `totalPossibleElements` | `null` | `[["is","not"], …]` |
| `sudoku` | no | 81 | 0 | `[[1…9] × 81]` |

Óptimos de los problemas 2D: `camelback` −1.03163, `goldsteinprice` 3, `pshubert1`/`pshubert2`/`shubert` −186.73091, `quartic-2d` −0.35239.

### 3.7 Otras utilidades

- `A.SeededRandom(seed)` con `next()`, `nextInt()`, `nextFloat(a, b)`, `shuffle()`, etc.
- `A.getLocalizedText(texto, lang)`.

---

## 4. Estado actual de `index.html`

### 4.1 Mapa del archivo

| Líneas | Contenido |
|---|---|
| 1–11 | `<head>`: metadatos y los seis `<script>` |
| 13–69 | `<style>`: clases de componentes y una media query para ≤768px |
| 71–88 | `<body>`, cabecera con `#header-subtitle` y `#lang-select` |
| 90–94 | Navegación de pestañas (`.tab-btn[data-tab]`) |
| 97–190 | Pestaña 1, `#tab-graph` |
| 193–245 | Pestaña 2, `#tab-trajectory` |
| 248–305 | Pestaña 3, `#tab-genetic` |
| 309–1384 | `<script>` con toda la lógica, dentro de una IIFE |

Funciones principales del script actual:

| Línea | Función | Qué hace |
|---|---|---|
| 324 | `tText` | traduce un objeto de idiomas |
| 328 | `algoParamsFor` | parámetros del grupo `algorithm` |
| 333 | `renderParamInput` | pinta un parámetro (solo número o select True/False) |
| 357 | `readParamsFromPrefix` | lee los parámetros del DOM |
| 375 | `populateSelect` | rellena un `<select>` con plugins |
| 387 | `seededColors` | colores de partículas a partir de la semilla |
| 400 | listener de pestañas | cambia de pestaña |
| 410–527 | `buildGraphSelectors`, `buildTrajectoryUI`, `buildCategoricalUI`, … | construyen los controles |
| 534 | listener de `#lang-select` | cambia de idioma reconstruyendo todo |
| 589–617 | `heatmapPlugin` | plugin de Chart.js que dibuja el mapa de calor |
| 619 | `gRenderFrame` | dibuja el fotograma `idx` de la pestaña 1 |
| 642 | `render2D` | gráfico de dispersión 2D |
| 720, 758 | `init3D`, `render3D` | escena Three.js |
| 899 | `captureAllFrames` | captura todos los fotogramas de la pestaña 1 |
| 924–963 | `getSupportedMimeType`, `recordVideo`, … | grabación de vídeo |
| 987 | `tRunOne` | ejecuta un algoritmo de la pestaña 2 |
| 1047 | `tRenderCharts` | los cuatro gráficos de la pestaña 2 |
| 1149 | `tCaptureAllFrames` | captura de la pestaña 2 |
| 1197 | `cCreateProblem` | crea el problema de la pestaña 3 |
| 1262 | `cRenderFrame` | cuadrícula de población y barras de fitness |
| 1338 | `cCaptureAllFrames` | captura de la pestaña 3 |

### 4.2 Inventario de IDs

Se conservan todos, salvo los marcados.

**Comunes:** `lang-select`, `header-subtitle`, `chart3d-container`.

**Pestaña 1, prefijo `g-`:**

| Grupo | IDs |
|---|---|
| Selector | `tab-graph` |
| Algoritmo | `g-algo`, `g-algo-desc`, `g-algo-params` |
| Problema | `g-problem`, `g-problem-desc` |
| Visualización | `g-plottype` (2d/3d), `g-traces` (none/all/smooth), `g-format` **(quitar, §14)**, `g-heatmap-toggle`, `g-heatmap-opts`, `g-heatmap-brush`, `g-heatmap-cstart`, `g-heatmap-cend`, `g-heatmap-opacity`, `g-heatmap-slope`, `g-heatmap-slope-val` |
| Ejecución | `g-seed`, `g-iters`, `g-pop`, `g-fps` |
| Reproducción | `g-run`, `g-play`, `g-stop`, `g-slider`, `g-slider-label`, `g-progress` |
| Exportar | `g-dl-zip`, `g-dl-webm`, `g-dl-mp4` |
| Gráfico | `g-chart2d`, `g-info` **(sustituir por `g-stats`)** |

Los campos de parámetros de algoritmo usan el id `gp-<nombre>`.

**Pestaña 2, prefijo `t-`:**

| Grupo | IDs |
|---|---|
| Selector | `tab-trajectory` |
| Algoritmos | `t-algos` (casillas con clase `t-algo-cb`), `t-algo-accordions` |
| Problema | `t-problem`, `t-problem-desc` |
| Ejecución | `t-seed`, `t-ndims` **(sustituir por el campo `numDims` del problema)**, `t-iters`, `t-pop`, `t-fps` |
| Otros | `t-format` **(quitar)** |
| Reproducción | `t-run`, `t-play`, `t-stop`, `t-slider`, `t-slider-label`, `t-progress` |
| Exportar | `t-dl-zip`, `t-dl-webm`, `t-dl-mp4` |
| Gráficos | `t-chart1` … `t-chart4`, `t-info` **(sustituir por `t-stats`)** |

Los acordeones por algoritmo usan `t-acc-wrap-<algoId>` y los campos `tp-<algoId>-<nombre>`.

**Pestaña 3, prefijo `c-`:**

| Grupo | IDs |
|---|---|
| Selector | `tab-genetic` |
| Algoritmo | `c-algo`, `c-algo-desc`, `c-algo-params` (campos `cp-<nombre>`) |
| Problema | `c-problem`, `c-problem-desc` |
| Visualización | `c-cattype` (character/color/number/value/colorvalue), `c-format` **(quitar)** |
| Ejecución | `c-seed`, `c-iters`, `c-pop`, `c-dims` **(sustituir por los parámetros del problema)**, `c-fps` |
| Reproducción | `c-run`, `c-play`, `c-stop`, `c-slider`, `c-slider-label` |
| Exportar | `c-dl-zip`, `c-dl-webm`, `c-dl-mp4` |
| Gráfico | `c-pop-grid-wrap`, `c-canvas`, `c-chart`, `c-info` **(sustituir por `c-stats`)** |

### 4.3 Valores iniciales actuales

Deben seguir siendo los valores por defecto de la interfaz. **No uses los `default` del esquema para los ajustes de ejecución**: en la librería son 100 iteraciones y semilla 0 o 42, y cambiarlos alteraría el comportamiento.

| Ajuste | Pestaña 1 | Pestaña 2 | Pestaña 3 |
|---|---|---|---|
| Algoritmo | `abc` | `pso`, `abc`, `aco`, `bat`, `firefly`, `harmony` marcados | `genetic` |
| Problema | `goldsteinprice` | `partition-real` | `knapsack-categorical` |
| Semilla | 0 | 115 | 0 |
| Iteraciones | 50 | 50 | 50 |
| Población | 30 | 20 | 20 |
| FPS | 10 | 10 | 5 |
| Visualización | 2D, trazas `none`, mapa de calor apagado (pincel 0.5, `#0000ff` → `#ff0000`, opacidad 0.4, pendiente 0.5) | — | `character` |
| Parámetros del problema | — | `numDims: 500` | `knapsackCapacity: 100`, `totalPossibleElements: 20`, `maxCost: 20`, `maxValue: 20` |

Los parámetros de algoritmo empiezan con su `default` del esquema.

### 4.4 Lógica que hay que conservar

Porta estas funciones a `app.js` con el mismo comportamiento. Solo cambian los puntos indicados en el plan.

**Pestaña 1 (graph)**

1. Al pulsar `g-run`: detiene la reproducción; lee algoritmo, problema, semilla, iteraciones, población y parámetros `gp-*`; crea el problema con `create()`; recorre `runYielded(problem, { iterations, population, seed, ...algoParams })` y guarda cada fotograma en `gHistory`.
2. `gColors = seededColors(seed, pop)`. El slider va de 0 a `gHistory.length - 1`. Se habilitan reproducción y exportación. Se dibuja el fotograma 0.
3. `gRenderFrame(idx)` elige 2D o 3D según `g-plottype` y actualiza la etiqueta `Iteration <iteration> (<idx+1> / <total>)`.
4. `render2D`: dispersión con una estrella por solución, trazas según `g-traces`, mapa de calor si está activado.
5. `render3D`: esferas, líneas de traza, `AxesHelper`, plano de calor opcional. La cámara se controla con arrastre y rueda.
6. Reproducción: `setInterval` a `1000 / fps`, `idx = (idx + 1) % total`, en bucle. Stop limpia el intervalo y conserva el fotograma actual.
7. Exportación: `captureAllFrames()` renderiza cada fotograma y lo convierte a PNG (2D con `gChart.toBase64Image()`, 3D con `threeRenderer.domElement.toDataURL()`). ZIP con nombres `mhgraph_0000.png`. Vídeo con `recordVideo` a 5 Mbps.

**Pestaña 2 (trajectory)**

1. Lee las casillas `.t-algo-cb:checked`. Si no hay ninguna, avisa (hoy con `alert()`; pasa a toast).
2. Para cada algoritmo, `tRunOne`: crea el problema con `{ seed, numDims }`, recorre `runYielded` y guarda `iterations[]` y `fitnesses[]` en `tData[shortName]`.
3. `tHistoryMaxIter` es el máximo de las longitudes. El slider empieza en el último fotograma.
4. `tRenderCharts(upToIter)` destruye y recrea cuatro gráficos: trayectorias, semilog (`log10(|fitness|)`), comparación y barras del valor final.
5. Reproducción: `idx = (idx + 1) % tHistoryMaxIter` desde 0, en bucle.
6. Exportación: compone los cuatro lienzos en un canvas de 1200×800; nombres `trajectory_0000.png`.

**Pestaña 3 (categorical)**

1. `cCreateProblem`: hoy pasa a `create()` un objeto fijo para la mochila y `{}` para los demás. A partir de ahora pasa los parámetros leídos del panel (§9.7).
2. Calcula `cCatColors` con las categorías ordenadas de `instance.categorics` y una paleta fija de 10 colores.
3. Recorre `runYielded(problem, { iterations, population, seed, verbose: false, ...algoParams })`.
4. `cRenderFrame`: cuadrícula de población en `c-canvas` (celdas de 16–30 px de ancho y 14–24 px de alto) y barras de fitness en `c-chart`.
5. Reproducción a `c-fps`, en bucle.
6. Exportación: compone población y barras; nombres `gen_cat_0000.png`.

**Común**

- `getSupportedMimeType`, `recordVideo`, `recordVideoAsWebM`, `recordVideoAsMp4` no cambian.
- Si el navegador no graba MP4, se descarga WebM y se avisa con un toast.
- Nombres de archivo: `<algo>_<problema>_plots.zip`, `<algo>_<problema>_animation.webm|mp4`, `trajectory_plots.zip`, `trajectory_animation.webm|mp4`.

### 4.5 Defectos conocidos del archivo actual

| # | Defecto | Dónde se resuelve |
|---|---|---|
| 1 | Los títulos de Chart.js están en `options.title`, sintaxis de la versión 2. Con Chart.js 4 van en `options.plugins.title`, así que hoy no se ven. | §11.8 |
| 2 | El selector «Image Format» (`g-format`, `t-format`, `c-format`) no lo lee ningún código: la exportación siempre genera PNG. | §14 |
| 3 | Cambiar de idioma reconstruye los controles y borra los valores introducidos. | §8.5 |
| 4 | Los campos numéricos no aplican `min` ni `max`. Un campo vacío envía `NaN`. Los `nullable` no se pueden expresar. | §9 |
| 5 | `anmetal.min.js` no está en la raíz y la página falla en blanco. | §6 |
| 6 | El visor 3D no se redimensiona al cambiar el tamaño de la ventana. | §11.8 |
| 7 | Cuatro llamadas a `alert()`. | §11.6 |
| 8 | Los textos se insertan con `innerHTML` sin escapar. | §9.2 |
| 9 | Colores fijos en CSS, Tailwind, Three.js y canvas. | §7 |
| 10 | La fuente `Inter` se declara pero no se carga. | §7.2 |
| 11 | Las clases `.cat-grid` y `.cat-cell` no se usan. | §7.2 |
| 12 | Antes de la primera ejecución el área del gráfico está vacía, sin ninguna indicación. | §11.4 |

---

## 5. Arquitectura objetivo

### 5.1 `index.html`: orden de carga

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ANMetaL Visualizer</title>

  <!-- 1. Arranque: aplica tema e idioma guardados ANTES de pintar (§7.4). Inline. -->
  <script>…</script>

  <!-- 2. Tailwind y su configuración. La configuración va SIEMPRE después del CDN. -->
  <script src="https://cdn.tailwindcss.com"></script>
  <script>…</script>

  <!-- 3. Estilos propios. -->
  <link rel="stylesheet" href="styles.css">

  <!-- 4. Resto de CDN, en este orden. -->
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
  <script src="https://cdn.jsdelivr.net/npm/jszip@3/dist/jszip.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/file-saver@2/dist/FileSaver.min.js"></script>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>

  <!-- 5. Librería ANMetaL con detección de fallo, y la aplicación. -->
  <script src="anmetal.min.js" onerror="window.__anmetalFailed = true"></script>
  <script src="app.js" defer></script>
</head>
```

`app.js` no es módulo: debe poder abrirse con `file://`. Todo va dentro de una IIFE con `"use strict"`, como ahora.

### 5.2 Esqueleto del cuerpo

```html
<body>
  <div class="page">

    <div id="fatal-banner" class="banner banner--error" role="alert" hidden></div>

    <header class="app-header">
      <div class="app-heading">
        <h1 data-i18n="app.title">ANMetaL Visualizer</h1>
        <p class="app-subtitle" data-i18n="app.subtitle"></p>
      </div>
      <div class="app-controls">
        <label class="lang-select" for="lang-select">
          <span data-i18n="lang.label"></span>
          <select id="lang-select">
            <option value="en" selected>English (EN)</option>
            <option value="es">Español (ES)</option>
          </select>
        </label>
        <button type="button" id="theme-toggle" class="icon-btn"></button>
        <button type="button" id="help-open" class="icon-btn" data-i18n-title="help.open"
                data-i18n-aria="help.open" aria-haspopup="dialog">?</button>
      </div>
    </header>

    <nav class="tabs" role="tablist">
      <button type="button" class="tab-btn active" role="tab" aria-selected="true"
              id="tabbtn-graph" aria-controls="tab-graph" data-tab="tab-graph" data-tabkey="graph">
        <span class="tab-icon" aria-hidden="true"></span><span data-i18n="tab.graph"></span>
      </button>
      <!-- ídem: tabbtn-trajectory → tab-trajectory (trajectory), tabbtn-genetic → tab-genetic (categorical) -->
    </nav>
    <p class="tab-desc" id="tab-desc"></p>

    <div id="tab-graph" class="tab-panel active" role="tabpanel" aria-labelledby="tabbtn-graph" data-tabkey="graph">
      <aside class="sidebar">
        <!-- secciones, ver §11.2 -->
      </aside>
      <main class="chart-panel">
        <div class="empty-state" id="g-empty">
          <p class="empty-title" data-i18n="empty.graph.title"></p>
          <p class="empty-text" data-i18n="empty.graph.text"></p>
          <button type="button" class="btn btn-primary" id="g-empty-run" data-i18n="empty.action"></button>
        </div>
        <div class="chart-area" id="g-chart-area" hidden>
          <canvas id="g-chart2d"></canvas>
          <div id="chart3d-container" style="display:none"></div>
        </div>
        <div class="stat-strip" id="g-stats"></div>
      </main>
    </div>

    <!-- ídem: #tab-trajectory y #tab-genetic -->

    <div class="mobile-bar" id="mobile-bar">
      <button type="button" class="btn btn-primary" id="mb-run" data-i18n-title="run" data-i18n-aria="run"></button>
      <button type="button" class="btn btn-success" id="mb-play" data-i18n-title="play" data-i18n-aria="play"></button>
      <button type="button" class="btn btn-danger"  id="mb-stop" data-i18n-title="stop" data-i18n-aria="stop"></button>
      <input type="range" id="mb-slider" min="0" max="0" value="0" disabled data-i18n-aria="result.iteration">
      <span class="mobile-label" id="mb-label">0 / 0</span>
    </div>
  </div>

  <dialog class="dialog" id="help-dialog" aria-labelledby="help-title">
    <div class="dialog-head">
      <h2 id="help-title" data-i18n="help.title"></h2>
      <button type="button" class="icon-btn" id="help-close" data-i18n-title="help.close"
              data-i18n-aria="help.close">×</button>
    </div>
    <div class="dialog-body" id="help-body"></div>
  </dialog>

  <div class="toasts" id="toasts" role="status" aria-live="polite"></div>
</body>
```

Regla de uso de Tailwind: **solo utilidades de maquetación** (`flex`, `grid`, `gap-2`, `items-center`, `w-full`, `flex-1`, `mb-1`). Ningún color mediante Tailwind (`bg-*`, `text-gray-*`). Los colores van todos en `styles.css` con tokens.

### 5.3 Secciones del panel lateral

Cada pestaña tiene su `<aside class="sidebar">` con estas secciones, en este orden:

| # | Sección | Clave i18n | Pestaña 1 | Pestaña 2 | Pestaña 3 | Abierta por defecto |
|---|---|---|---|---|---|---|
| 1 | Algoritmo | `section.algorithm` | ✔ | | ✔ | sí |
| 1b | Algoritmos (casillas) | `section.algorithms` | | ✔ | | sí |
| 2 | Problema | `section.problem` | ✔ | ✔ | ✔ | sí |
| 3 | Parámetros del algoritmo | `section.algoParams` | ✔ | dentro de cada acordeón de algoritmo | ✔ | sí |
| 4 | Parámetros del problema | `section.problemParams` | oculta (los 2D no tienen) | ✔ | ✔ | sí |
| 5 | Visualización | `section.viz` | ✔ | | ✔ | sí |
| 6 | Ajustes de ejecución | `section.run` | ✔ | ✔ | ✔ | sí |
| 7 | Reproducción | `section.playback` | ✔ | ✔ | ✔ | sí |
| 8 | Exportar | `section.export` | ✔ | ✔ | ✔ | sí |
| 9 | Referencias | `section.references` | ✔ | ✔ | ✔ | **no** |

IDs de las secciones: `<prefijo>-sec-<nombre>` (por ejemplo `g-sec-algorithm`). IDs del contenido: los de §4.2 más:

- `g-problem-chips`, `t-problem-chips`, `c-problem-chips`: chips de metadatos del problema.
- `g-problem-params`, `t-problem-params`, `c-problem-params`: campos de parámetros del problema, con prefijo `gpp-`, `tpp-`, `cpp-`.
- `g-references`, `t-references`, `c-references` y `g-ref-count`, `t-ref-count`, `c-ref-count`.
- `g-reset`, `t-reset`, `c-reset`: botón de restablecer, en un pie de panel (`.sidebar-footer`).
- `g-empty`, `t-empty`, `c-empty`, `g-chart-area`, `t-chart-area`, `c-chart-area`, `g-stats`, `t-stats`, `c-stats`.

### 5.4 Mapa de `app.js`

Organiza el archivo en bloques numerados con comentarios separadores, en este orden:

```text
 1. Utilidades            id$, esc, clamp, debounce, formatNumber, luminance
 2. Almacenamiento        store.get / store.set / store.remove (con try/catch)
 3. I18N                  I18N, currentLang, t(), ptext(), applyI18n(), setLang()
 4. Tema                  state.theme, applyTheme(), toggleTheme(), cssVar(), applyChartTheme()
 5. Toasts                toast(msg, type, timeoutMs)
 6. Registro              A, registry y las cinco listas descubiertas
 7. Parámetros            defsOf(), fieldId(), renderParamField(), readParamField(), collectParams()
 8. Secciones plegables   initCollapsibles(), setSectionOpen()
 9. Construcción por pestaña   buildGraph(), buildTrajectory(), buildCategorical() y sus updates
10. Referencias           pluginsForReferences(), renderReferences(), copyCitations(), downloadBib()
11. Transporte            createTransport()  (slider, play, stop, etiqueta, barra móvil)
12. Pestaña 1             lógica actual portada
13. Pestaña 2             ídem
14. Pestaña 3             ídem
15. Exportación           funciones actuales, compartidas
16. Persistencia          snapshotTab(), applySettings(), saveSettings(), restoreAll(), resetTab()
17. Ayuda                 initHelpDialog()
18. Atajos                initShortcuts()
19. Barra móvil           syncMobileBar()
20. Arranque             init()
```

### 5.5 Estado y almacenamiento

```js
const state = {
  lang: 'en',
  theme: 'light',
  tab: 'graph',                 // 'graph' | 'trajectory' | 'categorical'
  settings: { graph: {}, trajectory: {}, categorical: {} }   // valores de los controles
};
```

Claves de `localStorage`, todas con el prefijo `anmetal-viz.v1.`:

| Clave | Contenido |
|---|---|
| `anmetal-viz.v1.theme` | `"light"` o `"dark"` |
| `anmetal-viz.v1.lang` | `"en"` o `"es"` |
| `anmetal-viz.v1.tab` | clave de la pestaña activa |
| `anmetal-viz.v1.settings` | objeto `{ graph, trajectory, categorical }` (forma en §12.1) |
| `anmetal-viz.v1.sections` | `{ "<id-de-sección>": false }`, solo las secciones plegadas por el usuario |

Si el JSON guardado es inválido o falta un plugin, se ignoran los datos guardados y se aplican los valores por defecto.

---

## 6. Carga resiliente

1. `init()` comprueba si existe `window.ANMetaL`. Si no, carga `dist/anmetal.min.js` creando un `<script>` y espera a que termine.
2. Si sigue sin existir, rellena `#fatal-banner` con `msg.libMissing.title` y `msg.libMissing.text`, lo muestra y corta el arranque.
3. Comprueba las variables `Chart`, `JSZip`, `saveAs` y `THREE`. Si falta alguna, muestra en el banner `msg.cdnMissing.title` y `msg.cdnMissing.text`, con la lista de las que faltan, y corta el arranque.
4. Cualquier excepción dentro de un listener de «Ejecutar» se muestra como toast de error y se registra en la consola, como hace hoy `g-info`.

---

## 7. Tema claro/oscuro

### 7.1 Tokens

Todos los colores de la interfaz se definen como variables CSS en `styles.css`. Ningún otro punto del CSS lleva un color literal.

```css
:root {
  color-scheme: light;
  --bg: #f8fafc;  --surface: #ffffff;  --surface-2: #f1f5f9;  --surface-3: #e2e8f0;
  --border: #cbd5e1;  --border-soft: #e2e8f0;
  --text: #0f172a;  --text-muted: #475569;  --text-faint: #64748b;
  --accent: #1d4ed8;  --on-accent: #ffffff;
  --primary: #2563eb;  --primary-hover: #1d4ed8;  --on-primary: #ffffff;
  --success: #047857;  --success-hover: #065f46;
  --warning: #b45309;  --warning-hover: #92400e;
  --danger: #dc2626;   --danger-hover: #b91c1c;
  --neutral: #4b5563;  --neutral-hover: #374151;
  --track: #e2e8f0;  --focus: #1d4ed8;
  --chart-text: #334155;  --chart-grid: rgba(51, 65, 85, 0.15);  --chart-title: #0f172a;
  --canvas-bg: #ffffff;  --canvas-line: #cbd5e1;  --canvas-text: #000000;
  --scene-bg: #f1f5f9;  --particle-lightness: 42%;
  --shadow: 0 1px 3px rgba(15, 23, 42, 0.10), 0 1px 2px rgba(15, 23, 42, 0.06);
  --success-bg: #d1fae5;  --success-text: #064e3b;
  --warning-bg: #fef3c7;  --warning-text: #78350f;
  --error-bg: #fee2e2;    --error-text: #7f1d1d;
}

html.dark {
  color-scheme: dark;
  --bg: #0f172a;  --surface: #1e293b;  --surface-2: #273449;  --surface-3: #334155;
  --border: #475569;  --border-soft: #334155;
  --text: #f1f5f9;  --text-muted: #cbd5e1;  --text-faint: #94a3b8;
  --accent: #93c5fd;  --on-accent: #0f172a;
  --primary: #2563eb;  --primary-hover: #3b82f6;  --on-primary: #ffffff;
  --track: #334155;  --focus: #93c5fd;
  --chart-text: #cbd5e1;  --chart-grid: rgba(203, 213, 225, 0.15);  --chart-title: #f8fafc;
  --canvas-bg: #1e293b;  --canvas-line: #475569;  --canvas-text: #f8fafc;
  --scene-bg: #0f172a;  --particle-lightness: 68%;
  --shadow: 0 1px 3px rgba(0, 0, 0, 0.5);
  --success-bg: #022c22;  --success-text: #d1fae5;
  --warning-bg: #422006;  --warning-text: #fef3c7;
  --error-bg: #450a0a;    --error-text: #fee2e2;
}
```

Estos valores son una recomendación; puedes ajustarlos si mantienes esta regla: **todo texto debe tener un contraste de al menos 4.5:1 sobre su fondo** (WCAG AA). Los botones actuales (`#3b82f6`, `#10b981`, `#f59e0b` con texto blanco) no la cumplen; los tokens propuestos sí.

Los tokens que lee Three.js (`--scene-bg`) deben ser hex de 6 dígitos, porque `THREE.Color` de r128 no acepta `rgba()`.

### 7.2 Trabajo en CSS

- Mueve el `<style>` actual a `styles.css` y sustituye cada color literal por su token:
  - `#e5e7eb` → `var(--border-soft)` o `var(--track)`; `#d1d5db` → `var(--border)`; `#f3f4f6` → `var(--surface-2)`; `#e5e7eb` en hover → `var(--surface-3)`.
  - `#6b7280` → `var(--text-muted)`; `#9ca3af` → `var(--text-faint)`; `#374151` → `var(--text)`.
  - `white` en fondos de entrada → `var(--surface)`; `#ccc` del interruptor → `var(--track)`.
- En el HTML, elimina las clases de color de Tailwind (`bg-gray-50`, `bg-white`, `text-gray-800`, `text-gray-500`, `border-gray-200`) y sustitúyelas por clases de componente: `.page` en el contenedor, `.sidebar` y `.chart-panel` con `background: var(--surface)`, etc.
- Fuente: pila del sistema, sin descargar ninguna. `font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;`.
- Elimina `.cat-grid` y `.cat-cell`.
- Añade `:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }`.
- Añade `[hidden] { display: none !important; }`. Sin esta regla, el atributo `hidden` no oculta un elemento cuyo CSS fija `display` (por ejemplo `.tab-panel.active` o `.field-error`).
- Añade `@media (prefers-reduced-motion: reduce) { *, *::before, *::after { transition: none !important; } }`.

### 7.3 Aplicar el tema a los gráficos

```js
function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function applyChartTheme() {
  Chart.defaults.color = cssVar('--chart-text');
  Chart.defaults.borderColor = cssVar('--chart-grid');
  Chart.defaults.plugins.title.color = cssVar('--chart-title');
  Chart.defaults.plugins.legend.labels.color = cssVar('--chart-text');
}
```

- Los lienzos de la pestaña 3 y los canvas compuestos de exportación leen `--canvas-bg`, `--canvas-line` y `--canvas-text`.
- La escena 3D usa `--scene-bg` como fondo.
- **Texto sobre celdas coloreadas de la pestaña 3:** hoy siempre es negro. Calcula la luminancia relativa del color de relleno y usa negro si es mayor que 0.5 y blanco si no. En celdas sin relleno usa `--canvas-text`.
- **Colores de partículas:** hoy `seededColors` genera canales entre 99 y 254, y los colores claros son invisibles sobre fondo blanco. Genéralos en HSL: tono y saturación a partir de `SeededRandom`, y luminosidad `--particle-lightness` del tema. Así el mismo tono se conserva al cambiar de tema. El código de Three.js debe dejar de hacer `color.match(/\d+/g)` y usar `new THREE.Color(color)`, que acepta cadenas `hsl()`.

### 7.4 Arranque sin parpadeo

Script inline, el primero del `<head>`, antes de cualquier hoja de estilos:

```html
<script>
  (function () {
    try {
      if (localStorage.getItem('anmetal-viz.v1.theme') === 'dark') {
        document.documentElement.classList.add('dark');
      }
      var lang = localStorage.getItem('anmetal-viz.v1.lang');
      if (lang === 'en' || lang === 'es') document.documentElement.setAttribute('lang', lang);
    } catch (e) { /* almacenamiento no disponible */ }
  })();
</script>
```

### 7.5 Botón de tema

- `#theme-toggle`, con un SVG de sol o de luna según el tema activo y `aria-pressed`.
- `title` y `aria-label`: `theme.toDark` o `theme.toLight`.
- Al pulsar: alterna la clase `dark` en `<html>`, guarda la preferencia, llama a `applyI18n()` (para el rótulo), `applyChartTheme()` y vuelve a dibujar lo que haya en pantalla: el fotograma actual de las pestañas 1 y 3 y los gráficos de la 2.

### 7.6 Configuración de Tailwind

```html
<script>
  tailwind.config = { darkMode: 'class' };
</script>
```

El Play CDN inyecta sus estilos después de `styles.css`, así que a igualdad de especificidad gana Tailwind. Por eso los colores no van en Tailwind.

---

## 8. Idioma EN/ES

### 8.1 Reglas

- Todo texto visible pasa por `t(clave, variables)` o por `ptext(objetoDeIdiomas)`.
- Prohibido dejar cadenas literales en el HTML o en el JS, salvo: nombres propios (`ANMetaL Visualizer`), `shortName` de los plugins, nombres de archivo, el eje `log10(|fitness|)` y los endónimos del selector de idioma. Lo demás, incluidos `x`, `y`, `FPS` y `DOI`, pasa por el diccionario para tener una sola fuente.
- Los `<option>` con texto traducible se rellenan desde JS (por ejemplo `2D`, `3D` no; `None`, `All iterations` sí).
- El texto de un idioma ausente cae al inglés, igual que `getLocalizedText`.

### 8.2 Funciones

```js
let currentLang = 'en';

function t(key, vars) {
  const table = I18N[currentLang] || I18N.en;
  let text = table[key] ?? I18N.en[key];
  if (text === undefined) { console.error('[i18n] falta la clave', key); return key; }
  if (vars) for (const [k, v] of Object.entries(vars)) text = text.split('{' + k + '}').join(String(v));
  return text;
}

function ptext(localized) { return A.getLocalizedText(localized, currentLang); }
```

`applyI18n()` recorre el DOM:

| Atributo | Efecto |
|---|---|
| `data-i18n` | `textContent` |
| `data-i18n-title` | `title` |
| `data-i18n-aria` | `aria-label` |
| `data-i18n-placeholder` | `placeholder` |

Salta los elementos que estén dentro de un contenedor con `aria-busy="true"`, para no pisar los rótulos de «Ejecutando…» o «Grabando…».

En el arranque, compara `Object.keys(I18N.en)` con `Object.keys(I18N.es)` y registra en consola las claves que falten en alguno de los dos.

### 8.3 Cambio de idioma

`setLang(lang)`:

1. Guarda una instantánea de los tres paneles con `snapshotTab()` (§12.1).
2. Asigna `currentLang`, `<html lang>`, `document.title` y guarda la preferencia.
3. Llama a `applyI18n()`.
4. Reconstruye los controles dinámicos de las tres pestañas: opciones de los `<select>`, descripciones, chips, campos de parámetros, referencias y el cuerpo de la ayuda.
5. Vuelve a aplicar las instantáneas con `applySettings()`.
6. Actualiza `#tab-desc`, las barras de resultados, las etiquetas de los deslizadores y los rótulos del botón de tema.
7. Vuelve a dibujar los gráficos si hay una ejecución en curso.

### 8.4 Diccionario

Claves y textos. Puedes mejorar las redacciones, pero **no cambies las claves** y **los dos idiomas deben tener exactamente las mismas**.

```js
const I18N = {
  en: {
    'app.title': 'ANMetaL Visualizer',
    'app.subtitle': 'Plugin-driven metaheuristic optimization visualization',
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
    'tab.categorical.desc': 'Category assigned to each dimension of every individual in the population, together with its fitness.',

    'section.algorithm': 'Algorithm',
    'section.algorithms': 'Algorithms',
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
    'field.seed.desc': 'Pseudo-random seed for reproducible runs.',
    'field.seed.descProblem': 'Pseudo-random seed for reproducible runs. It also fixes the problem instance, because this problem generates its data from a seed.',
    'field.iterations.desc': 'Maximum number of iterations to execute.',
    'field.population.desc': 'Number of candidate solutions in the population.',
    'field.fps.desc': 'Frames per second used by Play and by the exported videos.',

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
    'field.cattype.desc': 'How each category is drawn in the population grid.',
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
    'result.bestFitness': 'Best fitness',
    'result.optimum': 'Theoretical optimum',
    'result.gap': 'Gap',
    'result.algorithm': 'Algorithm',
    'result.algorithms': 'Algorithms',
    'result.problem': 'Problem',
    'result.dimensions': 'Search dimensions',
    'result.frame': 'Iteration {i} · frame {n} of {total}',
    'result.frameTrajectory': 'Iteration {n} of {total}',

    'empty.graph.title': 'Nothing to draw yet',
    'empty.graph.text': 'Run the optimization to draw the population on the landscape.',
    'empty.trajectory.title': 'Nothing to compare yet',
    'empty.trajectory.text': 'Pick at least one algorithm and run to compare its convergence curves.',
    'empty.categorical.title': 'Nothing to show yet',
    'empty.categorical.text': 'Run the optimization to display the categories of the population.',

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
    'help.tab.categorical': 'Categorical. Shows the category of every dimension of every individual in the population as a grid, next to a bar chart with the fitness of each individual.',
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
    'help.about.text': 'ANMetaL (Another Numeric optimization and Metaheuristics Library) is a zero-dependency, plugin-driven TypeScript library. Source code and documentation:',
  },

  es: {
    'app.title': 'ANMetaL Visualizer',
    'app.subtitle': 'Visualización de optimización metaheurística basada en plugins',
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
    'tab.categorical.desc': 'Categoría asignada a cada dimensión de cada individuo de la población, junto con su fitness.',

    'section.algorithm': 'Algoritmo',
    'section.algorithms': 'Algoritmos',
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
    'field.seed.desc': 'Semilla pseudoaleatoria para ejecuciones reproducibles.',
    'field.seed.descProblem': 'Semilla pseudoaleatoria para ejecuciones reproducibles. También fija la instancia del problema, porque este problema genera sus datos a partir de una semilla.',
    'field.iterations.desc': 'Número máximo de iteraciones que se ejecutan.',
    'field.population.desc': 'Número de soluciones candidatas de la población.',
    'field.fps.desc': 'Fotogramas por segundo que usan Play y los vídeos exportados.',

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
    'field.cattype.desc': 'Cómo se dibuja cada categoría en la cuadrícula de la población.',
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
    'result.bestFitness': 'Mejor fitness',
    'result.optimum': 'Óptimo teórico',
    'result.gap': 'Diferencia',
    'result.algorithm': 'Algoritmo',
    'result.algorithms': 'Algoritmos',
    'result.problem': 'Problema',
    'result.dimensions': 'Dimensiones de búsqueda',
    'result.frame': 'Iteración {i} · fotograma {n} de {total}',
    'result.frameTrajectory': 'Iteración {n} de {total}',

    'empty.graph.title': 'Todavía no hay nada que dibujar',
    'empty.graph.text': 'Ejecuta la optimización para dibujar la población sobre el paisaje.',
    'empty.trajectory.title': 'Todavía no hay nada que comparar',
    'empty.trajectory.text': 'Elige al menos un algoritmo y ejecuta para comparar sus curvas de convergencia.',
    'empty.categorical.title': 'Todavía no hay nada que mostrar',
    'empty.categorical.text': 'Ejecuta la optimización para mostrar las categorías de la población.',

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
    'help.tab.categorical': 'Categórico. Muestra, como una cuadrícula, la categoría de cada dimensión de cada individuo de la población, junto a un gráfico de barras con el fitness de cada individuo.',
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
    'help.about.text': 'ANMetaL (Another Numeric optimization and Metaheuristics Library) es una librería de TypeScript sin dependencias y basada en plugins. Código fuente y documentación:',
  }
};
```

---

## 9. Parámetros y sus descripciones

### 9.1 Fuentes

- Grupo `algorithm`: `registry.get(algoId).parameters.parameters.filter(p => p.group === 'algorithm')`.
- Grupo `problem`: ídem con el plugin del problema y `group === 'problem'`.
- Grupo `common`: ídem con el algoritmo; solo se usa para rotular los ajustes de ejecución.

### 9.2 Renderizador único de campos

Una sola función crea todos los campos de las tres pestañas. Construye el DOM con `document.createElement` y `textContent`, sin `innerHTML` con textos de plugins.

```js
renderParamField({
  container,     // elemento padre
  def,           // ParameterDefinition
  fieldId,       // id del control: `${prefix}-${def.name}`
  value            // valor inicial; si falta, def.default
})
```

Estructura generada:

```html
<div class="field" data-param="omega" data-type="float">
  <div class="field-head">
    <label class="field-label" for="gp-omega">Inertia Weight (Omega)</label>
    <span class="field-meta">default 0.5 · range 0 – 2</span>
    <button type="button" class="field-reset" title="Reset to default" aria-label="Reset to default" hidden>↺</button>
  </div>
  <div class="field-control">
    <input type="range" …>            <!-- solo si tiene min y max finitos -->
    <input type="number" id="gp-omega" …>
  </div>
  <p class="field-desc">Controls how much of each particle's previous velocity is preserved.</p>
  <p class="field-error" hidden></p>
</div>
```

Comportamiento por tipo:

| Tipo | Control | Valor leído | Campo vacío |
|---|---|---|---|
| `integer` | `<input type="number">` con `min`, `max` y `step` (paso 1 si no se define) | `parseInt` | `null` si `nullable`; si no, `default` |
| `float` | número con `min`, `max` y `step` (paso 0.01 si no se define); más un `<input type="range">` sincronizado **solo si tiene `min` y `max`** | `parseFloat` | igual que `integer` |
| `boolean` | interruptor (`.toggle-switch`, ya existe) con el estado escrito al lado (`param.on` / `param.off`) | `checked` | no aplica |
| `string` | `<input type="text">` | cadena | `default` |
| `array` | `<textarea rows="2">` con JSON | matriz tras `JSON.parse` | no se envía; la librería aplica su `default` |
| `matrix` | `<textarea rows="9">`; acepta JSON (matriz) o una fila por línea con valores separados por espacios o comas | matriz de matrices | igual que `array` |
| `function` | no se puede editar: se muestra `param.function` | `default` | no aplica |

Reglas comunes:

- **Límites.** Al evento `change`, si el valor queda fuera de `[min, max]` se recorta, se muestra `param.clamped` como toast y se actualiza el campo. No recortes en cada pulsación de tecla.
- **Restablecer.** El botón ↺ aparece cuando el valor difiere de `default`. Al pulsarlo, aplica el `default` y dispara `change`.
- **Metadatos.** `field-meta` muestra `param.default` y, según lo que defina el esquema, `param.range`, `param.min` o `param.max`. Para booleanos muestra `param.on`/`param.off` del valor por defecto.
- **Anulable.** Si `nullable`, `field-desc` añade `param.nullable`.
- **JSON.** Si el contenido no es válido, se muestra `param.jsonInvalid` en `field-error`, el campo queda marcado con `aria-invalid="true"` y la ejecución se bloquea con el toast `param.fixErrors`.
- **Descripción.** Siempre visible bajo el control y también como `title` del campo, en las tres pestañas. Hoy los acordeones de la pestaña 2 son dos columnas sin descripción; pasan a una columna.
- **Idioma.** Etiqueta y descripción salen de `ptext(def.label)` y `ptext(def.description)`.

IDs de los campos:

| Pestaña | Algoritmo | Problema |
|---|---|---|
| 1 | `gp-<nombre>` | `gpp-<nombre>` |
| 2 | `tp-<algoId>-<nombre>` | `tpp-<nombre>` |
| 3 | `cp-<nombre>` | `cpp-<nombre>` |

### 9.3 Lectura

`readParamField(def, fieldId)` devuelve `{ ok: true, value }` o `{ ok: false }`. `collectParams(pluginId, group, prefix)` recorre las definiciones del grupo y devuelve `null` si algún campo tiene error.

Nunca pases `NaN`. Comprueba `Number.isFinite` tras cada conversión.

### 9.4 Ajustes de ejecución (Semilla, Iteraciones, Población, FPS)

- Son los cuatro `<input>` estáticos de cada pestaña, en una rejilla de dos columnas.
- Al cambiar el algoritmo, actualiza para cada uno:
  - la etiqueta con `ptext(def.label)`;
  - `min`, `max` y `step`;
  - la descripción, que se muestra como `title` y además al pulsar un botón ⓘ junto a la etiqueta, que despliega una línea con el texto. Así es accesible en táctil y con teclado.
- Si el algoritmo no declara el parámetro, usa `field.seed`, `field.iterations` y `field.population` del diccionario, con sus `.desc`.
- **Semilla del problema:** si el problema seleccionado declara un parámetro `seed`, la descripción de la semilla usa `field.seed.descProblem`.
- **Pestaña 2** (varios algoritmos): usa la descripción del primer algoritmo marcado que declare el parámetro y, para `min`, el mayor de los mínimos.
- FPS usa `field.fps` y `field.fps.desc`, con `min="1"` y `max="60"`.

### 9.5 Sección de parámetros del algoritmo

- Pestañas 1 y 3: se reconstruye al cambiar el algoritmo. Si no hay parámetros, muestra `algo.noParams`.
- Pestaña 2: una casilla por algoritmo (como ahora) y, debajo, un acordeón por algoritmo con sus campos. El acordeón se deshabilita (`.accordion-disabled`) cuando la casilla está desmarcada.

### 9.6 Chips del problema

Bajo el selector de problema, una fila de chips (`.chip`):

- `chip.min` o `chip.max`, según `meta.optimizationType`.
- `chip.dims` si `dimensions` es un número; `chip.dimsN` si es `"n"`.
- `chip.optimum` si `theoreticalOptimum` es un número; `chip.optimumUnknown` si es `null`; nada si no está definido.
- `chip.limits` con `defaultLimits`, en el formato `min: a, max: b` si `min` y `max` son números, o `min: [a, b], max: [c, d]` si son matrices. Si el problema no define límites, no se muestra.

Ejemplo para `goldsteinprice`: `minimize` · `2D` · `optimum 3` · `limits min: [-2, -2], max: [2, 2]`.

### 9.7 Parámetros del problema

Sustituyen los mapeos fijos del código actual.

- La sección se oculta si el problema no tiene parámetros (los seis problemas 2D).
- **Valores iniciales:** `default` del esquema, salvo esta tabla, que conserva el comportamiento actual:

| Pestaña | Problema | Parámetro | Valor inicial |
|---|---|---|---|
| 2 | `partition-real`, `subset-real` | `numDims` | 500 |
| 3 | `knapsack-categorical` | `knapsackCapacity` | 100 |
| 3 | `knapsack-categorical` | `totalPossibleElements` | 20 |
| 3 | `knapsack-categorical` | `maxCost` | 20 |
| 3 | `knapsack-categorical` | `maxValue` | 20 |

- **Semilla compartida:** si un parámetro del problema tiene el mismo nombre que un parámetro del grupo `common` del algoritmo (hoy, `seed`), no se pinta como campo. Al crear la instancia se le pasa el valor de Semilla de los ajustes de ejecución. Es una regla genérica del esquema, no un caso especial escrito a mano.
- Al ejecutar: `const params = collectParams(problemId, 'problem', prefix)` y, si hay nombre compartido, `params.seed = valorDeLaSemilla`. Luego `registry.getGoldStandard(problemId).create(params)`.
- Para la pestaña 2, el objeto `params` se crea una vez y se pasa a todos los algoritmos.
- Al cambiar de problema, se reconstruyen los campos y se aplica el ajuste guardado de ese problema si existe.

---

## 10. Referencias, citas y BibTeX

### 10.1 Datos

`plugin.meta.references` es un array que puede faltar:

```js
{
  doi: "10.1109/ICNN.1995.488968",
  role: "original",                 // "original" | "source" | "alternative" | "related"
  title: "Particle swarm optimization",
  authors: ["J. Kennedy", "R. Eberhart"],
  year: 1995,
  venue: "Proceedings of ICNN'95 - International Conference on Neural Networks, vol. 4, pp. 1942-1948",
  retracted: false,                 // opcional
  retractionDoi: "…"                // presente si retracted es true
}
```

Hechos a tener en cuenta:

- `greedy`, `greedy-with-leap` y `sudoku-optimized` no tienen referencias.
- Nueve problemas N-D marcan una fuente como retractada (Ma et al., 2019). Hoy ninguna pestaña los ofrece, pero el aviso debe funcionar.
- La misma referencia puede aparecer en varios plugins: PSO y PSO-Leap citan el mismo DOI; Partition y Subset también.

### 10.2 Qué plugins se muestran

| Pestaña | Plugins |
|---|---|
| 1 | algoritmo seleccionado + problema seleccionado |
| 2 | todos los algoritmos marcados + problema seleccionado |
| 3 | algoritmo seleccionado + problema seleccionado |

Se recalcula al cambiar cualquier selección o el idioma.

### 10.3 Renderizado

Dentro de `<prefijo>-references`, un bloque por plugin:

```html
<div class="ref-group">
  <h4 class="ref-group-title">PSO <span>Particle Swarm Optimization (PSO)</span></h4>
  <ol class="ref-list">
    <li class="ref-item" data-role="original">
      <span class="ref-role ref-role--original">Original</span>
      <span class="ref-text">J. Kennedy &amp; R. Eberhart (1995).
        <a class="ref-link" href="https://doi.org/10.1109/ICNN.1995.488968" target="_blank" rel="noopener noreferrer">Particle swarm optimization</a>.
        <em>Proceedings of ICNN'95 - …</em>
      </span>
    </li>
  </ol>
</div>
```

- El título de la sección lleva el número de referencias en una insignia (`<prefijo>-ref-count`).
- Cada entrada: etiqueta de rol (`ref.original`, `ref.source`, `ref.alternative`, `ref.related`), autores, año, título como enlace a `https://doi.org/<doi>`, venue en cursiva.
- **Retractada:** la entrada lleva la clase `ref-item--retracted` (borde de aviso y texto atenuado), la etiqueta `ref.retracted` y un segundo enlace `ref.retractionNotice` hacia `https://doi.org/<retractionDoi>`.
- **Sin referencias:** un párrafo `ref.none` bajo el nombre del plugin.
- Al pie, dos botones: `ref.copy` y `ref.bib`. Se deshabilitan si no hay ninguna referencia citable. El botón `.bib` lleva `ref.bibNote` como `title`.
- Autores en pantalla, tal como están guardados en el plugin: uno, `A`; dos, `A & B`; tres o más, `A, B & C`.

### 10.4 Copiar citas

- Una cita por línea, en formato APA simplificado: `Apellido, Nombres (Año). Título. Venue. https://doi.org/DOI`.
- **Autores en formato APA:** el apellido es la última palabra separada por espacios y el resto es el nombre; se escribe `Apellido, Nombres`. Se unen así: uno, `Apellido, N.`; dos, `Apellido, N., & Apellido, N.`; tres o más, con coma antes de `&`. Los nombres se conservan tal como están guardados, sin convertirlos a iniciales. Los 53 autores de la librería actual tienen un apellido de una sola palabra, así que la regla vale para todos.
- Ejemplo con tres autores: `Dorigo, M., Maniezzo, V., & Colorni, A. (1996). Ant system: …`
- Se omiten las retractadas y se deduplican por DOI (sin distinguir mayúsculas).
- Toast: `msg.copied`, o `msg.copiedSkipped` si se omitió alguna. Si no queda ninguna: `msg.nothingToCopy`.
- Portapapeles: `navigator.clipboard.writeText`. Si no existe o falla, un `<textarea>` temporal con `document.execCommand('copy')`. Si también falla, abre un pequeño diálogo con las citas en un `<textarea>` para copiarlas a mano.

Ejemplo:

```text
Kennedy, J., & Eberhart, R. (1995). Particle swarm optimization. Proceedings of ICNN'95 - International Conference on Neural Networks, vol. 4, pp. 1942-1948. https://doi.org/10.1109/ICNN.1995.488968
```

### 10.5 Descargar BibTeX

- Mismas reglas: sin retractadas y sin duplicados.
- Archivo `anmetal_references_<pestaña>.bib`, con `pestaña` ∈ `graph`, `trajectory`, `categorical`. Se guarda con `saveAs`.
- Toast `msg.bibSaved`.
- Cabecera de comentario: `% Generated by ANMetaL Visualizer on <fecha ISO>. Entry types are inferred from the venue; review before use.`

**Clave de la entrada:** apellido del primer autor en minúsculas sin signos, seguido del año. El apellido es la última palabra de la cadena de autor (`J. Kennedy` → `kennedy`, `Xin-She Yang` → `yang`). Si se repite, añade `a`, `b`, …

**Tipo de entrada**, evaluando `venue` en este orden y parando en la primera coincidencia:

| Orden | Condición (sin distinguir mayúsculas) | Tipo | Campo para el venue |
|---|---|---|---|
| 1 | Contiene «proceedings», «conference», «congress», «workshop» o «symposium» | `@inproceedings` | `booktitle` |
| 2 | Contiene «pp.» | `@incollection` | `booktitle` |
| 3 | Contiene «press», «publisher», «springer», «elsevier», «wiley» o «heidelberg» | `@book` | `publisher` |
| 4 | ninguna | `@article` | `journal` |

Formato de cada entrada:

```text
@<tipo>{<clave>,
  <campo> = {<valor>},
  …
}
```

- Campos en este orden: `author` (autores unidos por ` and `), `title` entre dobles llaves `{{…}}`, el campo del venue, `year` y `doi`.
- Sangría de dos espacios. Cada nombre de campo se rellena con espacios hasta la longitud del campo más largo de la entrada, más uno, seguido de ` = {valor}`.
- Una línea en blanco entre entradas.

Escapes: `\` → `\textbackslash{}`, `&` → `\&`, `%` → `\%`, `$` → `\$`, `#` → `\#`, `_` → `\_`. Los demás caracteres no ASCII se conservan en UTF-8.

Casos de prueba que deben salir exactamente así:

```bibtex
@inproceedings{kennedy1995,
  author    = {J. Kennedy and R. Eberhart},
  title     = {{Particle swarm optimization}},
  booktitle = {Proceedings of ICNN'95 - International Conference on Neural Networks, vol. 4, pp. 1942-1948},
  year      = {1995},
  doi       = {10.1109/ICNN.1995.488968}
}

@incollection{karp1972,
  author    = {Richard M. Karp},
  title     = {{Reducibility among Combinatorial Problems}},
  booktitle = {Complexity of Computer Computations (Springer), pp. 85-103},
  year      = {1972},
  doi       = {10.1007/978-1-4684-2001-2_9}
}

@book{kellerer2004,
  author    = {Hans Kellerer and Ulrich Pferschy and David Pisinger},
  title     = {{Knapsack Problems}},
  publisher = {Springer Berlin Heidelberg},
  year      = {2004},
  doi       = {10.1007/978-3-540-24777-7}
}

@article{dantzig1957,
  author  = {George B. Dantzig},
  title   = {{Discrete-Variable Extremum Problems}},
  journal = {Operations Research 5(2), 266-288},
  year    = {1957},
  doi     = {10.1287/opre.5.2.266}
}

@inproceedings{yang2009,
  author    = {Xin-She Yang and Suash Deb},
  title     = {{Cuckoo Search via Lévy flights}},
  booktitle = {2009 World Congress on Nature \& Biologically Inspired Computing (NaBIC), pp. 210-214},
  year      = {2009},
  doi       = {10.1109/NABIC.2009.5393690}
}
```

---

## 11. Interfaz

### 11.1 Cabecera y pestañas

- Cabecera: título y subtítulo a la izquierda; a la derecha, idioma, tema y ayuda. Se pliega en dos líneas en pantallas estrechas.
- Pestañas: icono + etiqueta corta. Atributos `role="tablist"`, `role="tab"`, `aria-selected` y `aria-controls`. La pestaña activa se marca como ahora (borde inferior y color de acento).
- Bajo las pestañas, `#tab-desc` muestra la descripción de la pestaña activa (`tab.<clave>.desc`).
- Iconos: SVG inline propios, trazados con `currentColor`. No se carga ninguna librería de iconos. Sugerencia: puntos dispersos (pestaña 1), línea con ejes (pestaña 2), cuadrícula (pestaña 3).

### 11.2 Secciones plegables

```html
<section class="side-section" id="g-sec-algorithm" data-section="g:algorithm">
  <button type="button" class="side-section-head" aria-expanded="true" aria-controls="g-body-algorithm">
    <span class="side-section-title" data-i18n="section.algorithm"></span>
    <span class="chevron" aria-hidden="true"></span>
  </button>
  <div class="side-section-body" id="g-body-algorithm"> … </div>
</section>
```

- Al pulsar el encabezado se alterna `aria-expanded` y la clase `.open` en la sección.
- El estado se guarda en `anmetal-viz.v1.sections` y se restaura al cargar.
- `title` del encabezado: `section.collapse` o `section.expand`.

### 11.3 Descripciones bajo los selectores

Se mantienen `g-algo-desc`, `g-problem-desc`, `t-problem-desc`, `c-algo-desc`, `c-problem-desc`, con el texto traducido. El óptimo teórico ya no se concatena a la descripción: va en un chip.

### 11.4 Estado vacío

- Antes de la primera ejecución de cada pestaña se muestra `#<p>-empty` (título, texto y botón que ejecuta) y `#<p>-chart-area` está oculto.
- Tras una ejecución correcta, se oculta el estado vacío y se muestra el área del gráfico. Cada pestaña recuerda su propio estado.
- El estado vacío ocupa como mínimo el alto del área del gráfico (500 px en escritorio) y centra el contenido.

### 11.5 Barra de resultados

Sustituye a `g-info`, `t-info` y `c-info`. Es una fila de parejas etiqueta–valor (`.stat`) que se pliega (`flex-wrap`).

| Pestaña | Elementos |
|---|---|
| 1 | Iteración, Mejor fitness, Óptimo teórico, Diferencia, Algoritmo (`shortName`), Problema (`shortName`) |
| 2 | Iteración `n` de `total`, Problema, Dimensiones de búsqueda (`instance.ndims`), Algoritmos (número) y una leyenda: un punto con el color del algoritmo, su `shortName` y su mejor fitness en la iteración actual |
| 3 | Iteración, Mejor fitness, Óptimo teórico, Diferencia, Problema, Dimensiones de búsqueda |

- Diferencia = `|mejorFitness − óptimo|`. Se muestra `—` si el óptimo es `null` o no está definido.
- Formato: fitness con `toFixed(6)`; diferencia en notación exponencial con 2 decimales si es menor que 0.001, si no `toFixed(6)`.
- Se actualiza en cada fotograma.

### 11.6 Toasts

- `toast(mensaje, tipo, duración)` con `tipo` ∈ `info`, `success`, `warning`, `error` y duración por defecto de 4 s.
- Máximo cuatro en pantalla; se cierran al pulsarlas.
- Sustituyen a los cuatro `alert()` y al texto de error de `g-info` y `c-info`.

### 11.7 Botones

- Estados de ocupado como ahora: texto cambiado, `disabled` y `aria-busy="true"` en el botón.
- Los tres botones de exportación llevan `export.note` como `title`.
- Tras pulsar un botón de acción (ejecutar, reproducir, detener, exportación), llama a `btn.blur()`. Así Espacio no lo vuelve a activar (§12.3).

### 11.8 Correcciones

1. **Títulos de Chart.js.** Mueve cada `title: { display, text, font }` de `options` a `options.plugins.title`. Traduce los títulos y los ejes con las claves `chart.*`. Los títulos nuevos son: `chart.trajectory`, `chart.semilog`, `chart.comparison`, `chart.final` para la pestaña 2; `chart.fitnessIter` para la 3; `chart.graphTitle` para la 1. Ejes: `chart.axis.x`, `chart.axis.y`, `chart.axis.iteration`, `chart.axis.best`.
2. **Redimensionado 3D.** Un `ResizeObserver` sobre `#chart3d-container` actualiza `renderer.setSize` y `camera.aspect` y vuelve a renderizar. Solo cuando el renderizador existe.
3. **Progreso de la pestaña 1.** La barra usa hoy `iterations + 2` como total. Usa la misma estimación, pero fuerza el 100 % al terminar, como ya hace.

---

## 12. Extras

### 12.1 Recordar ajustes

**Instantánea de una pestaña** (`snapshotTab(tab)`), leída del DOM:

```js
graph: {
  algo: 'abc',
  problem: 'goldsteinprice',
  algoParams: { abc: { limit: 20 } },        // un objeto por algoritmo, solo valores
  problemParams: {},
  run: { seed: 0, iterations: 50, population: 30, fps: 10 },
  viz: {
    plottype: '2d', traces: 'none',
    heatmap: { enabled: false, brush: 0.5, cstart: '#0000ff', cend: '#ff0000', opacity: 0.4, slope: 0.5 }
  }
}

trajectory: {
  algos: ['pso', 'abc', …],
  algoParams: { pso: { omega: 0.5, … }, … },   // un objeto por algoritmo
  problem: 'partition-real',
  problemParams: { numDims: 500 },
  run: { seed: 115, iterations: 50, population: 20, fps: 10 }
}

categorical: {
  algo: 'genetic',
  problem: 'knapsack-categorical',
  algoParams: { genetic: { elitistPercentage: 0.3, … } },
  problemParams: { knapsackCapacity: 100, … },
  run: { seed: 0, iterations: 50, population: 20, fps: 5 },
  viz: { cattype: 'character' }
}
```

- **Guardar:** un listener delegado de `input` y `change` en cada `<aside>` toma una instantánea con un rebote de 300 ms y la escribe en `anmetal-viz.v1.settings`.
- **Restaurar al cargar:** `restoreAll()` después de construir los controles.
- **Restaurar tras reconstruir:** `applySettings(tab, datos)` se usa también al cambiar de idioma.
- **Validación al restaurar:** si un id de plugin no existe, se usa el valor por defecto; los números deben ser finitos y se recortan al rango; los campos con error se dejan vacíos.
- **Memoria por algoritmo:** en las tres pestañas, `algoParams` guarda un objeto por algoritmo, de modo que cambiar de algoritmo y volver recupera lo tecleado.
- **Botón Restablecer** (`<prefijo>-reset`): borra los ajustes de esa pestaña, reconstruye sus controles con los valores por defecto y muestra `msg.settingsReset`. No toca la ejecución que haya en pantalla.
- **Pestaña activa:** se guarda en `anmetal-viz.v1.tab` y se restaura al cargar.

### 12.2 Manual de ayuda

- `<dialog id="help-dialog">`. Se abre con `showModal()` desde `#help-open` o con `?`. Se cierra con el botón, con Escape o al pulsar fuera del contenido.
- Si el navegador no tiene `showModal`, usa el atributo `open`.
- Contenido, generado desde el diccionario y reconstruido al cambiar de idioma:
  1. `help.intro`.
  2. Tres apartados, uno por pestaña: título de la pestaña + `help.tab.<clave>`.
  3. `help.params`, `help.run`, `help.export`, `help.references`.
  4. `help.shortcuts`: tabla con `help.key.*` y `help.key.*.action`, precedida de `help.shortcuts.intro`.
  5. `help.about` + `help.about.text` + enlace a `https://github.com/erickfmm/ANMetaL`.

### 12.3 Atajos de teclado

Un único listener de `keydown` en `document`, sobre la pestaña activa:

| Tecla | Acción |
|---|---|
| Espacio | reproducir si está detenida; detener si está reproduciendo |
| ← / → | iteración anterior / siguiente |
| Inicio / Fin | primera / última iteración |
| R | ejecutar la optimización |
| ? | abrir la ayuda |

Ignora el evento si se cumple alguna de estas condiciones:

- el objetivo es un `input`, `textarea`, `select`, un elemento editable, un botón o un enlace;
- hay un `<dialog open>`;
- están pulsadas las teclas Ctrl, Alt o Meta.

Llama a `preventDefault()` para Espacio y para las flechas. Los atajos de reproducción no hacen nada si no hay una ejecución.

---

## 13. Responsive

Objetivo: la página se usa bien de 360 px de ancho en adelante, sin desbordamiento horizontal.

### 13.1 Puntos de ruptura

| Intervalo | Nombre | Comportamiento |
|---|---|---|
| ≤ 767 px | móvil | una columna; barra de reproducción fija abajo |
| 768–1279 px | tablet y portátil pequeño | panel lateral de 18 rem |
| ≥ 1280 px | escritorio | panel lateral de 20 rem |
| ≥ 1536 px | pantalla ancha | contenido centrado con ancho máximo de 96 rem |

### 13.2 Distribución

```css
.page { margin: 0 auto; padding: 1rem; }
@media (min-width: 1536px) { .page { max-width: 96rem; } }

.tab-panel.active { display: flex; gap: 1rem; align-items: flex-start; }
.sidebar {
  width: 18rem; flex: 0 0 auto;
  position: sticky; top: 1rem;
  max-height: calc(100vh - 2rem); overflow-y: auto;
}
@media (min-width: 1280px) { .sidebar { width: 20rem; } }
.chart-panel { flex: 1 1 0; min-width: 0; }   /* min-width: 0 permite que los canvas se encojan */
```

### 13.3 Reglas por anchura

**Móvil (≤ 767 px)**

- `.tab-panel.active { flex-direction: column; }` y `.sidebar { position: static; width: 100%; max-height: none; }`.
- `body { padding-bottom: 4.5rem; }` para que la barra fija no tape contenido.
- `.mobile-bar` visible: `position: fixed; bottom: 0; left: 0; right: 0; z-index: 40; display: flex; gap: .5rem; align-items: center; padding: .5rem .75rem; padding-bottom: calc(.5rem + env(safe-area-inset-bottom));`. Botones de al menos 44 px de alto. En el resto de anchos, `display: none`.
- Los toasts se colocan por encima de la barra: `bottom: 5.25rem`.
- Título `1.25rem`; subtítulo `0.8rem`.
- Pestañas 2 y 3: los cuatro gráficos y el diseño de la pestaña 3 pasan a una columna.
- El visor 3D mide `height: clamp(280px, 60vw, 500px)`.

**Tablet (768–1023 px)**

- Dos columnas: panel lateral y gráfico.
- Pestaña 2: cuadrícula de 2 × 2, cada celda de 300 px de alto.
- Pestaña 3: apilada en una columna. La población arriba y las barras de fitness abajo, con `height: 300px`.

**Portátil pequeño (1024–1279 px)**

- Pestaña 3 pasa a dos columnas: `grid-template-columns: minmax(0, 1fr) 250px;`. La celda de población lleva `overflow: auto` y `min-width: 0`, para que un sudoku de 81 columnas haga scroll dentro del panel y no desborde la página.

**Escritorio (≥ 1280 px)**

- Panel lateral de 20 rem. El resto no cambia.

**Pantalla ancha (≥ 1536 px)**

- Contenido centrado, con un ancho máximo de 96 rem, para que los gráficos no se estiren en exceso.

### 13.4 Componentes

| Componente | Regla |
|---|---|
| Cabecera | `flex-wrap: wrap`, con `gap`. Los controles forman un grupo que también se pliega. |
| Pestañas | `overflow-x: auto` con `white-space: nowrap` en los botones; nunca en dos líneas. |
| Descripción de pestaña | texto que se pliega normalmente. |
| Secciones del panel | a todo el ancho del panel. |
| Ajustes de ejecución | dos columnas desde 360 px; cada una mide al menos 150 px. |
| Campo con deslizador | `grid-template-columns: 1fr 5.5rem` (deslizador + número). En móvil, `1fr 6.5rem`. |
| Barra de resultados | `flex-wrap: wrap`, con `gap: .5rem 1.25rem`. |
| Referencias | enlaces con `overflow-wrap: anywhere`. |
| Diálogo de ayuda | `width: min(44rem, calc(100vw - 2rem)); max-height: 85vh;` con el cuerpo en scroll. |
| Toasts | `width: min(28rem, calc(100vw - 2rem));` centrados. |
| Cuadrícula de población | su contenedor hace scroll horizontal; nunca ensancha la página. |

### 13.5 Barra móvil

- Un solo elemento para toda la aplicación, fuera de los paneles.
- Delega en la pestaña activa: `#mb-run`, `#mb-play` y `#mb-stop` llaman a las mismas funciones que los botones del panel. `#mb-slider` escribe en el deslizador de la pestaña activa y dispara el mismo renderizado.
- `syncMobileBar()` se llama cada vez que cambia el estado de reproducción de la pestaña activa: copia `disabled`, el máximo, el valor y la etiqueta.
- Los tres botones solo llevan icono, con `aria-label`.

### 13.6 Transporte compartido

Para que la barra móvil y los atajos no dupliquen lógica, encapsula la reproducción de cada pestaña:

```js
createTransport({
  prefix,              // 'g' | 't' | 'c'
  fpsInput,            // id del campo FPS
  frameCount,          // () => número de fotogramas
  renderFrame,         // (idx) => void
  labelFor             // (idx, total) => texto de la etiqueta
})
// devuelve: { setFrames(n, startIdx), step(delta), play(), stop(), toggle(), sync(), isPlaying() }
```

- `setFrames` habilita o deshabilita reproducción y exportación según `n > 0`.
- Reproducción con `setInterval(1000 / fps)` y bucle, igual que ahora. Detener limpia el intervalo y conserva el fotograma, igual que ahora.

### 13.7 Táctil

- Objetivos táctiles de al menos 44 × 44 px en la barra móvil.
- Los botones de icono miden al menos 36 px.
- Las descripciones de los ajustes de ejecución se despliegan con el botón ⓘ, porque `title` no aparece en táctil.

---

## 14. Cambios de comportamiento intencionados

Ninguno altera los resultados numéricos de las ejecuciones. El usuario revisará esta lista; si rechaza alguno, se revierte solo ese punto.

| # | Qué | Antes | Ahora | Por qué |
|---|---|---|---|---|
| 1 | Selector «Image Format» | Aparecía en las tres pestañas, pero ningún código lo leía: la exportación siempre genera PNG | Se elimina | Un control sin efecto engaña. Exportar SVG exigiría una librería nueva, fuera del alcance |
| 2 | Títulos de los gráficos | No se veían | Se ven y están traducidos | Corrección de la sintaxis de Chart.js 4 |
| 3 | Límites de parámetros | Se enviaba cualquier valor | Se recorta a `[min, max]` con un aviso | Los límites están declarados en el esquema |
| 4 | Campo anulable vacío | Enviaba `NaN` | Envía `null` | Es lo que describe el propio parámetro: vacío desactiva los saltos |
| 5 | Cambio de idioma | Borra los valores introducidos | Los conserva | Corrección |
| 6 | «Dimensions» de la pestaña 2 | Etiqueta fija que se enviaba como `numDims` | Campo del esquema «Number of Elements (numDims)», con el mismo valor inicial, 500 | La etiqueta era imprecisa: son elementos, y el espacio de búsqueda tiene dos dimensiones más |
| 7 | «Dimensions» de la pestaña 3 | Un solo campo que daba el número de ítems y la capacidad (`dims × 5`) | Los parámetros reales del problema, con los valores iniciales actuales: 20 ítems y capacidad 100 | El código ocultaba cinco parámetros editables |
| 8 | Parámetros de problema | Fijos en el código | Editables, con descripción | Pedido explícito |
| 9 | Acordeones de la pestaña 2 | Dos columnas, etiqueta y tooltip | Una columna, con descripción visible | Pedido explícito |
| 10 | Colores de las partículas | RGB aleatorio con canales de 99 a 254 | HSL con la luminosidad del tema | Los colores claros eran invisibles sobre fondo blanco |
| 11 | Color de los botones | `#3b82f6`, `#10b981`, `#f59e0b` con texto blanco | Tonos algo más oscuros | Contraste mínimo de 4.5:1 |
| 12 | Ancho del contenido | Sin límite | Máximo de 96 rem a partir de 1536 px | Gráficos legibles en pantallas anchas |
| 13 | Avisos | Cuatro `alert()` | Toasts | Pedido implícito de mejor interfaz |

**Se mantiene expresamente**

- Valores iniciales de cada pestaña (§4.3).
- Stop detiene y conserva el fotograma; Play continúa desde el fotograma actual y repite en bucle.
- La misma semilla para el algoritmo y para la instancia del problema.
- Nombres de archivo exportados y formatos (PNG, WebM, MP4 con respaldo a WebM).
- Algoritmos y problemas que ofrece cada pestaña.
- Los CDN y sus versiones.

---

## 15. Orden de implementación

Trabaja por fases. Al final de cada fase la página debe funcionar; no pases a la siguiente con errores en consola.

### Fase 0: separar archivos, sin cambiar nada

1. Crea `styles.css` con el contenido literal del `<style>` actual (líneas 14–68).
2. Crea `app.js` con el contenido literal del `<script>` actual (líneas 310–1383), conservando la IIFE.
3. En `index.html`, sustituye ambos bloques por `<link rel="stylesheet" href="styles.css">` y `<script src="app.js" defer></script>`.
4. Añade los scripts inline de arranque de tema e idioma (§7.4) y la configuración de Tailwind (§7.6). Aún no tienen efecto.

**Punto de control:** las tres pestañas se ejecutan y exportan igual que antes.

### Fase 1: tema

1. Tokens en `styles.css`; sustitución de colores literales y de clases de color de Tailwind.
2. Botón de tema, `applyTheme`, `applyChartTheme`.
3. Colores de partículas en HSL y color del texto en la pestaña 3.
4. Volver a dibujar los gráficos al cambiar de tema. Para ello necesitas poder «redibujar el fotograma actual» en cada pestaña; si te conviene, adelanta el transporte compartido (§13.6) a esta fase.

**Punto de control:** alternar el tema redibuja los gráficos 2D, el 3D, el mapa de calor, los cuatro gráficos de la pestaña 2 y la cuadrícula de la pestaña 3. Al recargar no hay parpadeo.

### Fase 2: idioma

1. Diccionario completo y funciones `t`, `ptext`, `applyI18n`.
2. Atributos `data-i18n*` en todo el HTML estático; opciones de los `<select>` desde JS.
3. Traducción de las cadenas dinámicas: títulos y ejes de gráficos, etiquetas, botones, mensajes y títulos de sección.
4. `setLang` con instantánea y restauración de valores.

**Punto de control:** no queda ninguna cadena de interfaz en el otro idioma; cambiar de idioma conserva los valores.

### Fase 3: parámetros

1. `renderParamField` y `readParamField`.
2. Secciones de parámetros de algoritmo en las tres pestañas, con el renderizador nuevo.
3. Ajustes de ejecución con etiqueta, límites y descripción del esquema.
4. Chips del problema.
5. Parámetros del problema y su uso en `create()`.

**Punto de control:** con los valores por defecto se siguen obteniendo los valores de §17.3.

### Fase 4: interfaz

1. Cabecera; pestañas con icono y descripción.
2. Secciones plegables con estado guardado.
3. Estado vacío y barra de resultados.
4. Toasts; eliminación de `alert()`.
5. Transporte compartido, si no se hizo en la fase 1.
6. Correcciones: títulos de Chart.js 4 y redimensionado del 3D.
7. Carga resiliente (§6).
8. Quitar los selectores de formato.

**Punto de control:** recorrido de prueba de §17.2, pasos 1, 3, 4 y 5.

### Fase 5: referencias

1. `renderReferences` en las tres pestañas.
2. `buildRefItem` como función pura que devuelve un nodo, para poder probarla en consola con una referencia sintética.
3. Copiar citas y descargar BibTeX.

**Punto de control:** los cinco casos de BibTeX de §10.5 salen exactos.

### Fase 6: extras

1. Persistencia de ajustes y botón Restablecer.
2. Diálogo de ayuda.
3. Atajos de teclado.

### Fase 7: responsive

1. Distribución y puntos de ruptura (§13.2–§13.4).
2. Barra móvil y `syncMobileBar`.
3. Prueba en los seis anchos de §17.2, paso 11.

### Fase 8: verificación e informe

§17 y §19.

---

## 16. Criterios de aceptación

Marca cada punto solo si lo has comprobado.

**Archivos**

- [ ] `index.html` no contiene `<style>` ni lógica de aplicación; solo los dos scripts inline de arranque y configuración.
- [ ] `styles.css` no contiene colores literales fuera de los bloques de tokens `:root` y `html.dark`.
- [ ] Ningún elemento usa clases de color de Tailwind.
- [ ] No se ha modificado ningún archivo fuera de los tres.
- [ ] `npm test` termina en verde.

**Carga**

- [ ] La página funciona servida desde la raíz del repositorio, con el bundle cargado desde `dist/`.
- [ ] La página funciona abierta con `file://`.
- [ ] Sin el bundle aparece `#fatal-banner` con las instrucciones y no hay errores sin controlar en consola.
- [ ] Si falta una librería del CDN, el banner la enumera.

**Tema**

- [ ] Primera visita: tema claro.
- [ ] El botón alterna y guarda la preferencia; al recargar se mantiene.
- [ ] Con el tema oscuro guardado, la recarga no muestra un destello claro.
- [ ] Todos los gráficos, el 3D, la cuadrícula de población y los toasts cambian de tema sin recargar.
- [ ] El texto tiene un contraste de 4.5:1 o más en ambos temas.
- [ ] Las partículas se distinguen del fondo en ambos temas.

**Idioma**

- [ ] Primera visita: inglés.
- [ ] Al pasar a español no queda ninguna cadena de interfaz en inglés, salvo las excepciones de §8.1.
- [ ] `<html lang>` y el selector se actualizan y persisten.
- [ ] Cambiar de idioma conserva algoritmo, problema, parámetros y valores numéricos.
- [ ] Cambiar de idioma actualiza los títulos y ejes de los gráficos ya dibujados, la barra de resultados y las referencias.
- [ ] `Object.keys(I18N.en)` y `Object.keys(I18N.es)` son idénticos.

**Parámetros**

- [ ] Todo parámetro de algoritmo y de problema muestra etiqueta y descripción en el idioma activo.
- [ ] Los campos con `min` y `max` llevan deslizador sincronizado y recortan al perder el foco, con aviso.
- [ ] El botón ↺ aparece solo cuando el valor difiere del valor por defecto.
- [ ] `itsStagnation` vacío en `pso-with-leap` ejecuta sin error, porque envía `null`.
- [ ] Los booleanos de `genetic` son interruptores.
- [ ] Un JSON no válido bloquea la ejecución y señala el campo.
- [ ] La pestaña 2 muestra `numDims` con valor inicial 500; la pestaña 3 muestra los cinco parámetros de la mochila y `Custom Elements`.
- [ ] `sudoku` muestra el tablero inicial y los símbolos permitidos, y acepta nueve líneas de nueve números.
- [ ] Los chips del problema muestran tipo, dimensión, óptimo y límites.

**Referencias**

- [ ] Cada pestaña muestra las referencias de su selección, con el conteo en el título de la sección.
- [ ] Cada entrada enlaza a `https://doi.org/<doi>` en una pestaña nueva.
- [ ] `greedy` muestra que no tiene referencias.
- [ ] Una referencia con `retracted: true` se marca y enlaza al aviso de retractación.
- [ ] Copiar citas omite retractadas y duplicados, y lo avisa.
- [ ] El `.bib` descargado contiene los tipos de entrada esperados (§10.5).

**Interfaz**

- [ ] Los títulos de los gráficos son visibles.
- [ ] Cada pestaña muestra un estado vacío antes de la primera ejecución.
- [ ] La barra de resultados muestra iteración, mejor fitness, óptimo y diferencia.
- [ ] No queda ningún `alert()`.
- [ ] El visor 3D se redimensiona al cambiar el tamaño de la ventana.
- [ ] Los selectores «Image Format» ya no existen.
- [ ] Todo botón de icono tiene `aria-label` y el foco se ve.

**Extras**

- [ ] Cambiar ajustes y recargar los restaura.
- [ ] Restablecer devuelve los valores de §4.3.
- [ ] La ayuda se abre con el botón y con `?`, y se cierra con el botón, con Escape y con un clic fuera.
- [ ] Los atajos funcionan y se ignoran al escribir en un campo.
- [ ] Tras pulsar Ejecutar con el ratón, Espacio no vuelve a ejecutar.

**Responsive**

- [ ] Sin desbordamiento horizontal a 360, 768, 1024, 1280, 1536 y 1920 px, en las tres pestañas.
- [ ] La barra móvil solo aparece por debajo de 768 px y controla la pestaña activa.
- [ ] A 360 px: cabecera en dos líneas, pestañas en una línea desplazable, panel a todo el ancho y gráficos de la pestaña 2 en una columna.
- [ ] La ayuda y los toasts caben en 360 px.
- [ ] La cuadrícula del sudoku hace scroll dentro de su panel.

**Sin regresión**

- [ ] Los valores de §17.3 coinciden.

---

## 17. Verificación

### 17.1 Preparación

```bash
cd /home/erickfmm/programas/ANMetaL
python3 -m http.server 8000
```

Abre `http://localhost:8000/index.html`. Si dispones del navegador integrado de OpenCode, úsalo para abrir la página, leer la consola y hacer capturas. Si no, haz las comprobaciones a mano y deja en el informe cuáles no pudiste hacer.

En consola, el aviso de Tailwind sobre entornos de producción es esperado. Cualquier otro mensaje es un fallo.

### 17.2 Recorrido de prueba

1. **Carga.** Consola limpia. Tres pestañas visibles y estado vacío en cada una.
2. **Banner.** Copia los tres archivos a una carpeta temporal dentro de `/tmp/opencode/`, sin el bundle, y ábrela: aparece el banner. No toques `dist/` del repositorio.
3. **Pestaña 1.** Ejecuta con los valores por defecto. Comprueba que el estado vacío desaparece, que los títulos se ven y que la barra de resultados muestra 3.083259 y óptimo 3. Prueba el 3D, las tres opciones de trazas y el mapa de calor con sus cinco controles.
4. **Pestaña 2.** Ejecuta. Comprueba la leyenda con seis algoritmos y los cuatro títulos.
5. **Pestaña 3.** Ejecuta con la mochila. Cambia a `sudoku`, pega un tablero en el campo y ejecuta.
6. **Tema.** Alterna en cada pestaña con los gráficos ya dibujados. Recarga.
7. **Idioma.** Cambia a español con un parámetro modificado. Recorre las tres pestañas y la ayuda. Recarga.
8. **Parámetros.** Mete 5 en `omega` (rango 0–2) y comprueba el recorte. Deja `itsStagnation` vacío. Escribe JSON no válido en `Custom Elements`.
9. **Referencias.** Elige `pso` y después `greedy`. Copia citas y descarga el `.bib`. Revisa el archivo descargado.
10. **Extras.** Cambia algoritmo, parámetros y semilla; recarga. Pulsa Restablecer. Prueba cada atajo, también con el foco dentro de un campo.
11. **Responsive.** Repite los pasos 3 a 5 a 360 y 768 px, y el paso 3 a 1024, 1280, 1536 y 1920 px. En cada anchura ejecuta en consola `document.documentElement.scrollWidth <= window.innerWidth`, que debe devolver `true`.
12. **Exportación.** Descarga un ZIP en cada pestaña y comprueba que contiene un PNG por fotograma.

### 17.3 Regresión numérica

Valores esperados con el bundle compilado el 2026-12-24 a las 10:34 y los valores por defecto de la interfaz. «Mejor» es el `bestFitness` del último fotograma.

| Pestaña | Configuración | Fotogramas | Iteración final | Mejor |
|---|---|---|---|---|
| 1 | `abc` · `goldsteinprice` · semilla 0 · 50 iter. · pob. 30 | 50 | 49 | 3.083259167536196 |
| 1 | `pso` · `goldsteinprice` · resto igual | 52 | 51 | 3.000000000000645 |
| 2 | `pso` · `partition-real` · semilla 115 · 500 elementos · 50 iter. · pob. 20 | 52 | 51 | 12.006090323673561 |
| 2 | `abc` · ídem | 50 | 49 | 7.105081111425534 |
| 2 | `aco` · ídem | 50 | 49 | 6.6541717511136085 |
| 2 | `bat` · ídem | 50 | 49 | 1.7030363001395017 |
| 2 | `firefly` · ídem | 51 | 51 | 2.321970638120547 |
| 2 | `harmony` · ídem | 51 | 51 | 10.90430341125466 |
| 3 | `genetic` · `knapsack-categorical` · semilla 0 · 50 iter. · pob. 20 · cap. 100 · 20 ítems · coste y valor máx. 20 | 52 | 51 | 130.7107463432476 |

En la interfaz verás estos números con seis decimales: 3.083259, 12.006090, 130.710746, etc.

Si el bundle se recompila desde otro commit, los valores pueden cambiar. Lo que debe cumplirse es que **antes y después del cambio de interfaz, con el mismo bundle, los resultados sean iguales**. Para recalcularlos:

```js
// node baselines.cjs   (guárdalo en /tmp/opencode/, fuera del repositorio)
const A = require("/home/erickfmm/programas/ANMetaL/dist/anmetal.min.js");
const reg = A.plugins;
const last = (gen) => { let n = 0, r; for (const x of gen) { n++; r = x; } return `${n} fotogramas, iteración ${r.iteration}, mejor ${r.bestFitness}`; };
const defaults = (id) => Object.fromEntries(
  reg.get(id).parameters.parameters.filter((p) => p.group === "algorithm" && p.default !== undefined).map((p) => [p.name, p.default]));

console.log("1 abc", last(reg.getMetaheuristic("abc").runYielded(
  reg.getGoldStandard("goldsteinprice").create(), { iterations: 50, population: 30, seed: 0, ...defaults("abc") })));
for (const id of ["pso", "abc", "aco", "bat", "firefly", "harmony"]) {
  const prob = reg.getGoldStandard("partition-real").create({ seed: 115, numDims: 500 });
  console.log("2", id, last(reg.getMetaheuristic(id).runYielded(
    prob, { iterations: 50, population: 20, seed: 115, ...defaults(id) })));
}
const knap = reg.getGoldStandard("knapsack-categorical").create({
  knapsackCapacity: 100, totalPossibleElements: 20, seed: 0, maxCost: 20, maxValue: 20 });
console.log("3 genetic", last(reg.getMetaheuristic("genetic").runYielded(
  knap, { iterations: 50, population: 20, seed: 0, verbose: false, ...defaults("genetic") })));
```

### 17.4 Pruebas automáticas

Al terminar, ejecuta `npm test`. Recompila `dist/` y lanza vitest; debe terminar sin fallos. No añadas pruebas nuevas: la suite es de la librería.

### 17.5 Capturas para el informe

Haz capturas, en claro y en oscuro y en inglés y en español, de:

- Pestaña 1 con una ejecución, el mapa de calor y las referencias desplegadas, a 1280 px.
- Pestaña 2 con una ejecución, a 1280 px.
- Pestaña 3 con la mochila y sus parámetros, a 1280 px.
- Las tres pestañas a 360 px, con la barra móvil.
- La ayuda abierta, a 360 px y a 1280 px.

---

## 18. Trampas conocidas

1. **Títulos de Chart.js 4.** Van en `options.plugins.title`. `options.title` se ignora sin lanzar error.
2. **Tailwind.** `tailwind.config` debe ir después del CDN. Sus estilos se inyectan después de `styles.css` y ganan a igualdad de especificidad; por eso los colores no van en Tailwind.
3. **Preflight de Tailwind.** El CDN incluye un reset (márgenes de `h1`, aspecto de los botones). Cuenta con ello al maquetar.
4. **Atributo `hidden`.** No oculta un elemento cuyo CSS fija `display`. Necesitas la regla `[hidden] { display: none !important; }` de §7.2.
5. **Número de fotogramas.** Varía según el algoritmo. Usa `history.length`.
6. **`itsStagnation`.** Para desactivar los saltos hay que pasar `null`; si se omite la clave, la librería aplica `5`.
7. **`NaN`.** `parseInt("")` es `NaN`. Comprueba `Number.isFinite` tras cada conversión.
8. **Idioma y botones ocupados.** `applyI18n` no debe pisar los rótulos «Ejecutando…» ni «Grabando…».
9. **`localStorage`.** Lanza excepciones en algunos contextos. Envuelve todo acceso en `try/catch`.
10. **Portapapeles.** `navigator.clipboard` no existe en contextos no seguros. Usa la cadena de respaldo de §10.4.
11. **Captura 3D.** `WebGLRenderer` necesita `preserveDrawingBuffer: true` para `toDataURL()`. Consérvalo.
12. **Three.js y colores.** Usa tokens hex de 6 dígitos y `new THREE.Color(cadena)`.
13. **Tema y partículas.** Al cambiar de tema, recalcula `seededColors` con la misma semilla para conservar los tonos.
14. **Bloqueo de la interfaz.** Las ejecuciones son síncronas. Conserva el `setTimeout(…, 50)` previo para que el botón muestre «Ejecutando…» antes de congelarse.
15. **`<dialog>`.** Se dibuja en la capa superior: los toasts quedan por detrás mientras está abierto.
16. **Sudoku.** Su cuadrícula mide unos 1300 px de ancho. El contenedor debe hacer scroll, no la página.
17. **Espacio y botones.** Sin el `blur()` de §11.7, Espacio repite el último botón pulsado.
18. **`npm test` recompila `dist/`.** Ejecútalo al final, después de las comparaciones de §17.3.

---

## 19. Informe final

Al terminar, entrega al usuario:

1. **Archivos creados o modificados**, con el número de líneas de cada uno.
2. **Tabla de §14**, marcando los cambios aplicados.
3. **Regresión numérica:** tabla de §17.3 con el valor esperado y el obtenido en la interfaz.
4. **Checklist de §16**, con cada punto marcado o con la razón por la que no se pudo comprobar.
5. **Capturas de §17.5.**
6. **Resultado de `npm test`.**
7. **Limitaciones conocidas**, como mínimo:
   - los tipos de entrada BibTeX son una deducción y pueden requerir corrección manual;
   - las citas simplifican APA: los nombres no se reducen a iniciales, y un apellido compuesto se partiría mal (no hay ninguno en la librería actual);
   - el `venue` se copia entero en el campo correspondiente, incluidos el volumen y las páginas si vienen en la cadena;
   - la página necesita conexión a Internet la primera vez, para los CDN;
   - el aviso de fuentes retractadas no es visible con los problemas que ofrecen hoy las pestañas.
8. **Todo lo que hayas encontrado contradictorio** entre este plan y el código, y cómo lo has resuelto.
