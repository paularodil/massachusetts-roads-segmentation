# Segmentación de carreteras en imágenes aéreas

**Segmentación binaria píxel a píxel con extracción manual de características y aprendizaje automático clásico**

Dada una imagen aérea de alta resolución, el objetivo es obtener una **máscara binaria** que marque los píxeles pertenecientes a carreteras (`1`) y al fondo (`0`).

En lugar de utilizar redes convolucionales de extremo a extremo, este proyecto sigue un enfoque de **visión por computador clásica + aprendizaje automático**:

1. Cada píxel se describe mediante un **vector de características** (color, bordes, textura, curvatura, orientación, contexto multiescala…).
2. Un **clasificador** de scikit-learn decide, píxel a píxel, si es carretera o fondo.
3. Un **postprocesado morfológico** basado en umbrales de histéresis y filtros por componentes conexas refina la segmentación.

El trabajo no se limita a entrenar un modelo: documenta **todo el proceso de decisión** (qué características aportan, qué modelo elegir, si compensa ajustar hiperparámetros, cuánto aporta cada paso del postprocesado) con un protocolo que evita fugas de información entre entrenamiento, validación y test.

> **Proyecto de investigación** · Universidade da Coruña (UDC) · Ejercicio 1: *Segmentación de carreteras en imágenes aéreas de alta resolución*.


## Tabla de contenidos

1. [Resultados principales](#resultados-principales)
2. [Datos](#datos)
3. [Metodología](#metodología)
   - [Pipeline general](#pipeline-general)
   - [Extracción de características](#extracción-de-características)
   - [Análisis de separabilidad](#análisis-de-separabilidad)
   - [Protocolo experimental](#protocolo-experimental)
   - [Experimentos y decisiones](#experimentos-y-decisiones)
   - [Postprocesado](#postprocesado)
4. [Resultados detallados](#resultados-detallados)
5. [Análisis de errores](#análisis-de-errores)
6. [Estructura del repositorio](#estructura-del-repositorio)
7. [Instalación](#instalación)
8. [Uso](#uso)
9. [Reproducibilidad](#reproducibilidad)
10. [Limitaciones y trabajo futuro](#limitaciones-y-trabajo-futuro)
11. [Referencias](#referencias)
12. [Autora](#autora)
13. [Licencia](#licencia)


## Resultados principales

Evaluación final sobre las **3 imágenes de test**, que no se usaron para entrenar ni para tomar ninguna decisión:

| Dice | Jaccard (IoU) | Precisión | Recall | F relajado (ρ = 3 px) |
|:---:|:---:|:---:|:---:|:---:|
| **0,619** | **0,448** | 0,546 | 0,715 | 0,792 |

**Sistema final:** MLP + 61 características (conjunto E12) + postprocesado con histéresis, apertura, cierre y filtros por área y longitud de esqueleto.

El Dice en test (0,619) es coherente con el de validación (0,627) y el de validación cruzada (0,614), lo que indica que el sistema **generaliza** y no está sobreajustado a las imágenes de validación.

### Evolución del Dice en validación con la configuración final

| Etapa | Dice (MLP + E12) |
|---|:---:|
| Umbral común 0,5, sin postprocesado | 0,386 |
| Umbral p-tile (por prevalencia de clase) | 0,603 |
| **Postprocesado completo** | **0,627** |

> El mayor salto no lo da el modelo, sino **cambiar el umbral de decisión**. Con el umbral 0,5 todos los clasificadores sobresegmentan (recall ≈ 0,84, precisión ≈ 0,27) por el fuerte desbalanceo de clases.


## Datos

Se utiliza un subconjunto del **[Massachusetts Roads Dataset](https://www.cs.toronto.edu/~vmnih/data/)** (Mnih, 2013).

| Propiedad | Valor |
|---|---|
| Pares imagen–máscara | 20 |
| Tamaño de cada imagen | 1500 × 1500 px (RGB) |
| Clases | Carretera (1) · Fondo (0) |
| Partición | 70 % train (14) · 15 % validación (3) · 15 % test (3) |
| Semilla | `312` |
| Ancho de carretera (mediana, GT) | 7,2 px |

**Desbalanceo de clases.** La carretera ocupa solo el **3,65 %** de los píxeles de entrenamiento. Por ello:

- El entrenamiento usa muestras **equilibradas** (5.000 píxeles por clase e imagen).
- La evaluación se hace con la **proporción real** de clases.
- Se descarta la *accuracy* (predecir siempre «fondo» daría ≈ 96 %) y se usan Dice, IoU, precisión, recall y AUC-PR.

**Preprocesado:** las imágenes se convierten a `float32` en [0, 1]; las máscaras se binarizan con umbral igual a la mitad de su valor máximo. La partición se hace **por imágenes completas**, nunca por píxeles, para evitar fugas entre conjuntos.

> **Nota:** los datos no se redistribuyen en este repositorio. Consulta la sección [Instalación](#instalación) para ver dónde colocarlos.


## Metodología

### Pipeline general

```text
Imagen aérea (1500×1500 RGB)
            │
            ▼
Extracción de características (61 columnas)
            │
            ▼
Clasificador MLP
            │
            ▼
Mapa de probabilidad
            │
            ▼
Umbral por histéresis
            │
            ▼
Morfología y filtros (apertura · cierre · área · esqueleto)
            │
            ▼
Máscara binaria de carreteras
```

### Extracción de características

Cada píxel se describe con un vector que combina **14 grupos de características (61 columnas)**. Las escalas se eligieron a partir del ancho medido de las carreteras (≈ 7,2 px) y de la respuesta teórica de la LoG, que alcanza su máximo cuando R = σ√2 (σ ≈ 2,5), por lo que se usan σ = 2, 3 y 4.

| Familia | Grupos | Cols. | Qué aporta |
|---|---|:---:|---|
| **Color** | `rgb`, `hsv`, `lab` | 9 | Separa bien las clases; RGB es la línea base |
| **Contexto de color** | `ctx` | 12 | Suaviza S, b y L (σ = 2 a 16) para incorporar el entorno |
| **Suavizado y textura** | `gaussian`, `textura` | 5 | Intensidad media y variación local |
| **Bordes** | `sobel`, `canny` | 4 | Límites de la carretera |
| **Estructuras lineales** | `hess_tensor`, `frangi_n` | 13 | Curvatura (Hessiana) y crestas claras (Frangi) |
| **Orientación** | `tensor_est`, `banco_orient` | 14 | Dirección dominante, coherencia y anisotropía |
| **Escala** | `dog_k` | 3 | Diferencia de gaussianas, aproxima la LoG |
| **Fotometría** | `norm_local` | 1 | Compensa cambios de iluminación |

### Análisis de separabilidad

Se midió el poder discriminante de cada característica individual con el **AUC-ROC** sobre una muestra equilibrada de 10 imágenes de entrenamiento:

- **El color suavizado es lo que mejor separa**: saturación con σ = 2 (AUC = 0,870) y componente *b* de Lab con σ = 2 (AUC = 0,856).
- **Estructuras lineales**: la mejor es la DoG a σ = 4 (AUC = 0,696).
- **Orientación**: la coherencia del tensor de estructura (AUC = 0,666) es la más útil.
- **Sobel y Canny** casi no separan por sí solos (AUC ≈ 0,5), porque el fondo también tiene muchos bordes (edificios, árboles).
- Hay **32 pares de características con |r| > 0,95**, pero no se descartó ninguna solo por correlación: un AUC bajo individual no implica que no ayude combinada con otras.

### Protocolo experimental

| Conjunto | Uso |
|---|---|
| **Train** | Ajustar los modelos |
| **Validación** | Elegir características, modelo, hiperparámetros y postprocesado |
| **Test** | Evaluación final, **una sola vez**, con la configuración cerrada |

- **Métricas:** Dice (criterio principal), Jaccard/IoU, precisión, recall y AUC-PR (independiente del umbral).
- **Criterio de decisión:** se ordena por Dice; una diferencia menor de 0,01 se considera empate y se prefiere la opción más simple y barata.
- **Sin fugas:** el `StandardScaler` vive dentro del `Pipeline` y se ajusta solo con entrenamiento; la validación cruzada es **agrupada por imagen** (`GroupKFold`).
- **Umbral fijo (0,5)** para comparar modelos y características de forma limpia; los umbrales de la segmentación final se eligen después, en el postprocesado.

### Experimentos y decisiones

El notebook sigue una cadena de decisiones, cada una justificada con datos:

| Fase | Pregunta | Conclusión |
|---|---|---|
| **1.4.2** Selección preliminar | ¿Qué familias de modelos funcionan? Se comparan 7 clasificadores con RGB (B0) y con HSV + Lab + contexto (B1) | El color con contexto mejora claramente a RGB. Pasan MLP, Random Forest/Extra Trees y HistGradientBoosting |
| **1.4.3** Experimentos de características | ¿Qué familia aporta más? Se añade una a una a la base (E1–E9) y en combinaciones (E10–E12) | El **tensor de estructura** (E6, 26 columnas) es lo que más aporta; E12 (61 columnas) da el mejor Dice en los modelos de árboles |
| **1.4.4** Reevaluación | ¿Cambia el ranking con E6? | Extra Trees, RF, MLP y HGB forman el grupo de cabeza; los lineales y KNN quedan ≈ 0,07 por debajo |
| **1.4.5** Hiperparámetros | ¿Compensa ajustarlos? (`RandomizedSearchCV` + `GroupKFold`, AUC-PR) | **No**: la mejora cae dentro del ruido y el MLP incluso empeora. Se mantienen los valores por defecto |
| **1.4.6** Validación cruzada por imágenes | ¿Se sostienen las decisiones con 17 imágenes en 5 pliegues? | **MLP + E12** (mejor Dice) y **HGB + E6** (alternativa ligera) pasan al postprocesado |
| **1.4.7** Postprocesado | ¿Cuánto aporta cada operación? | **MLP + E12** gana en validación cruzada (0,614 frente a 0,588) y en validación (0,627 frente a 0,601) |

### Postprocesado

Se aplican, en este orden, para medir la aportación de cada paso:

| Operación | Qué hace |
|---|---|
| **Umbral p-tile** | Fija el umbral a partir de la proporción de carretera observada en entrenamiento, en lugar de usar 0,5 |
| **Histéresis** | Acepta píxeles dudosos solo si están conectados a uno seguro (la idea de Canny aplicada al mapa de probabilidad) |
| **Apertura** (`r_ap`) | Elimina estructuras muy finas |
| **Cierre** (`r_ci`) | Une huecos pequeños |
| **Área mínima** (`min_area`) | Elimina manchas pequeñas |
| **Longitud de esqueleto** (`long_esq`) | Elimina componentes compactas que no son alargadas |

**Configuración final:** histéresis con umbral bajo 0,765 y alto 0,985, apertura de radio 1, cierre de radio 2, área mínima de 150 px y longitud mínima de esqueleto de 50 px. Los umbrales se fijan por prevalencia, **no** maximizando el Dice, y los parámetros morfológicos se eligen con una búsqueda coordenada sobre imágenes de entrenamiento con mapas de probabilidad *fuera de pliegue*.


## Resultados detallados

### Comparación de clasificadores (validación, conjunto E6, umbral 0,5)

| Modelo | Dice | Observaciones |
|---|:---:|---|
| Extra Trees | 0,432 | Mejor Dice, entrena rápido |
| Random Forest | 0,427 | Casi empatado con Extra Trees, más costoso |
| MLP | 0,417 | **Mejor AUC-PR (0,598)** |
| HistGradientBoosting | 0,401 | El más rápido de entrenar |
| SVM lineal | 0,333 | Sobresegmenta |
| Regresión logística | 0,327 | Sobresegmenta |
| KNN | 0,322 | Predicción muy lenta |

### Postprocesado: validación cruzada sobre el conjunto de ajuste

| Candidato | Solo p-tile | Postprocesado completo | Dice en validación |
|---|:---:|:---:|:---:|
| HGB + E6 | 0,568 | 0,588 | 0,601 |
| **MLP + E12** | 0,572 | **0,614** | **0,627** |

### Resultado final en test

| Imagen | Dice |
|---|:---:|
| Test 0 | 0,636 |
| Test 1 | 0,612 |
| Test 2 | 0,590 |
| **Global** | **0,619** |

El recall (0,715) supera a la precisión (0,546): el sistema recupera buena parte de la carretera, pero casi la mitad de lo que marca no figura como carretera en el *ground truth*. La **F relajada** (0,792) es bastante mayor que el Dice, lo que indica que parte del error son **desajustes de pocos píxeles** en los bordes y no fallos de detección.


## Análisis de errores

**Aciertos**
- Autopistas y vías anchas se detectan casi completas.
- Las grandes zonas de bosque quedan prácticamente sin falsos positivos.

**Errores recurrentes (con cualquier modelo y conjunto de características)**
- **Carreteras rurales entre vegetación:** estrechas y de color parecido al entorno. Son el principal fallo del sistema.
- **Ramificaciones ("espinas"):** pequeñas ramas perpendiculares que parecen accesos a viviendas y quedan unidas a la carretera.
- **Superficies parecidas al asfalto:** aparcamientos y zonas de edificios.
- **Anchura:** en la autopista la predicción es algo más ancha que la anotación.
- **Posibles errores de anotación:** algunas calles detectadas como falsos positivos (p. ej. una rotonda en una imagen de validación) parecen reales en la foto pero no figuran en el *ground truth*.

**Causa de fondo:** el clasificador decide píxel a píxel con **contexto solo local**, no ve la forma global de la carretera, y el postprocesado no puede recuperar tramos con probabilidad casi nula.


## Estructura del repositorio

```text
.
├── segmentacion_carreteras.ipynb   # Notebook principal con todo el trabajo
├── DataSet_1/
│   ├── lista_imagenes.txt          # Nombres de las 20 imágenes usadas
│   └── roads/                      # Datos (no incluidos, ver Instalación)
│       ├── sat/                    #   Imágenes aéreas
│       └── gt/                     #   Máscaras de referencia (ground truth)
├── resultados/                     # Tablas de resultados generadas por el notebook
│   └── ajuste_prev_real/           #   Búsqueda de hiperparámetros (CSV y JSON)
├── requirements.txt                # Dependencias
├── .gitignore
├── LICENSE
└── README.md
```


## Instalación

**1. Clona el repositorio**

```bash
git clone https://github.com/paularodil/massachusetts-roads-segmentation.git
cd massachusetts-roads-segmentation
```

**2. Crea un entorno virtual e instala las dependencias**

```bash
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**3. Descarga los datos**

Descarga el [Massachusetts Roads Dataset](https://www.cs.toronto.edu/~vmnih/data/) y copia las 20 imágenes listadas en [`DataSet_1/lista_imagenes.txt`](DataSet_1/lista_imagenes.txt), junto con sus máscaras, con esta estructura:

```text
DataSet_1/roads/sat/   # imágenes aéreas
DataSet_1/roads/gt/    # máscaras (mismo nombre que la imagen; la extensión puede ser distinta)
```

El emparejamiento de imágenes y máscaras se hace por **nombre sin extensión**.

### Dependencias principales

| Librería | Uso |
|---|---|
| `numpy`, `pandas`, `scipy` | Cálculo numérico y tablas de resultados |
| `scikit-image` | Lectura de imágenes, color, filtros, morfología, esqueletos |
| `scikit-learn` | Clasificadores, pipelines, validación cruzada, métricas |
| `matplotlib` | Visualizaciones |
| `joblib` | Persistencia de modelos y resultados |
| `jupyter` | Ejecución del notebook |


## Uso

```bash
jupyter lab segmentacion_carreteras.ipynb
```

Ejecuta las celdas en orden. El notebook está organizado en secciones:

| Sección | Contenido |
|---|---|
| **1.1** | Carga, emparejamiento, partición y preprocesado de los datos |
| **1.2** | Extracción de características (color, bordes, textura, Hessiana, Frangi, tensor de estructura, DoG, filtros orientados, normalización) |
| **1.3** | Muestreo y análisis de separabilidad |
| **1.4** | Protocolo experimental, selección de modelos, experimentos de características, hiperparámetros, validación cruzada y postprocesado |
| **1.5** | Evaluación final en test |

> **Nota:** algunas celdas (entrenamiento del MLP, búsqueda de hiperparámetros, KNN) son costosas. En el notebook se indican los tiempos de entrenamiento y predicción de cada modelo; el MLP es el más lento (≈ 150 s en el conjunto E6).

> **Nota:** las tablas de resultados de cada experimento están en la carpeta [`resultados/`](resultados/). Al ejecutar el notebook se regeneran, junto con los modelos entrenados, que no se incluyen en el repositorio por su tamaño.

## Reproducibilidad

- **Semilla global fija:** `SEMILLA = 312` para la partición, el muestreo de píxeles y los modelos.
- **Muestras reutilizadas:** las muestras de entrenamiento y validación se generan una vez y se reutilizan, de modo que las diferencias entre experimentos se deben al modelo o a las características y no al muestreo.
- **Test intacto:** el conjunto de test solo se utiliza en la sección 1.5, con la configuración ya cerrada y sin reajustes posteriores.
- **Sin fugas de información:** partición por imágenes completas, escalado dentro del `Pipeline` y validación cruzada agrupada por imagen.


## Limitaciones y trabajo futuro

**Limitaciones reconocidas**

- Conjunto de datos **muy pequeño** (20 imágenes con solo 3 de validación y 3 de test), por lo que las diferencias menores de 0,01 de Dice se consideran ruido y no se afirma significación estadística.
- Las escalas y orientaciones de las características se eligen por criterio teórico, sin optimizarlas.
- El color absoluto depende de la iluminación, y no se normaliza por imagen.
- El **factor 2** de la histéresis (umbral alto = 1/2 de la prevalencia, bajo = el doble) se fijó de antemano de forma arbitraria.
- La búsqueda de hiperparámetros probó pocas configuraciones, sobre todo en el MLP.
- Ninguna característica garantiza la **continuidad** de la carretera.

**Líneas de mejora**

- [ ] Características con **mayor contexto espacial** o una **red convolucional** (U-Net y similares).
- [ ] Postprocesado: **podar ramificaciones cortas** y **unir segmentos alineados**.
- [ ] Normalización de color por imagen para reducir la dependencia de la iluminación.
- [ ] Búsqueda de hiperparámetros más amplia y evaluación con más imágenes.


## Referencias

- Mnih, V. (2013). *Machine Learning for Aerial Image Labeling*. Tesis doctoral, University of Toronto.
- Saerens, M., Latinne, P. y Decaestecker, C. (2002). Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure. *Neural Computation*, 14(1), 21-41. [doi:10.1162/089976602753284446](https://doi.org/10.1162/089976602753284446)
- Siblini, W., Fréry, J., He-Guelton, L., Oblé, F. y Wang, Y.-Q. (2020). Master Your Metrics with Calibration. *Advances in Intelligent Data Analysis XVIII*.
- Frangi, A. F., Niessen, W. J., Vincken, K. L. y Viergever, M. A. (1998). Multiscale Vessel Enhancement Filtering. *MICCAI*.
- Canny, J. (1986). A Computational Approach to Edge Detection. *IEEE TPAMI*, 8(6), 679-698.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825-2830.
- van der Walt, S. et al. (2014). scikit-image: image processing in Python. *PeerJ*, 2, e453.


## Autora

**Paula Rodil Lamas** · [@paularodil](https://github.com/paularodil)

Universidade da Coruña (UDC).


## Licencia

Distribuido bajo licencia **MIT**. Consulta el archivo [`LICENSE`](LICENSE) para más información.

Los datos del *Massachusetts Roads Dataset* pertenecen a sus autores y se rigen por sus propios términos de uso.

---

Si este trabajo te ha resultado útil, considera dejar una estrella al repositorio.
