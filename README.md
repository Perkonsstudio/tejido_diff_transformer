# Atención diferencial en diagramas de tejido

Proyecto final de **Aprendizaje profundo** (PCIC, UNAM). Comparo un Transformer normal contra un
**Differential Transformer** (Ye et al., 2024) en una tarea nueva: leer diagramas de tejido punto por punto.

Un diagrama de tejido es una cuadrícula de símbolos (derecho, revés, lazada, disminución, ocho). Leído en el orden
en que se teje (zigzag), se vuelve una secuencia con repeticiones, y para predecir el siguiente punto hay que encontrar
la celda correcta en filas anteriores. Es el tipo de problema donde el artículo dice que la atención diferencial
ayuda: dar más atención a lo relevante y menos al ruido.

## Resultados principales

- **Acierto:** con modelos de ~200 mil parámetros, el Diff Transformer no supera al normal (0.867 contra 0.881
  en 24 patrones reales nunca vistos). En Fair Isle empatan.
- **Atención:** el diferencial sí concentra la atención donde está la respuesta. En patrones de punto, 0.20 contra 0.065
  en la última capa; en Fair Isle, 0.31–0.38 contra 0.015–0.019 en la celda exacta que repite el patrón.
- **Extras:** los dos detectan ~87 % de errores metidos en un diagrama (AUC 0.98) y generan patrones nuevos tejibles.

## Contenido

| Archivo | Qué es |
| --- | --- |
| `tejido_diff.ipynb` | Notebook principal, ya ejecutado |
| `patrones_reales.json` | 80 patrones de *400 Knitting Stitches* convertidos a cuadrícula de símbolos |
| `fairisle_limpios.json` | 148 cenefas Fair Isle / escandinavas de *Colour Knitting*, en blanco y negro |
| `pesos/` | Pesos e historiales de los 8 modelos (Transformer y Diff, 2 semillas; patrones y Fair Isle) |
| `src/datos.py` | Generador sintético, tokenización en zigzag, ruido y distractores |
| `src/modelos.py` | Transformer normal y atención diferencial (λ re-parametrizada, RMSNorm por cabeza) |
| `src/entrenar.py`, `src/evaluar.py` | Entrenamiento y métricas |
| `src/lector.py` | Lector de instrucciones escritas ("1st row: K1, *P1, K7*; repeat from *…") → cuadrícula |
| `src/extras.py` | Detección de errores, búsqueda de parecidos y patrones inventados |
| `src/fairisle/` | Extracción de diagramas desde el PDF (detección de cuadrícula) y filtrado |
| `src/fairisle_experimento.py` | Experimento de Fair Isle (distancia a la respuesta) |

## Cómo correrlo

```bash
pip install -r requirements.txt
jupyter notebook tejido_diff.ipynb
```

Con `ENTRENAR = False` y `ENTRENAR_FI = False` solo carga los pesos de `pesos/`. Para reentrenar en GPU, instala
PyTorch con CUDA (`pip install torch --index-url https://download.pytorch.org/whl/cu128`); en GPU cada modelo tarda
unos 5 minutos, en CPU más de una hora.

## Datos

- **Sintéticos:** 9 familias (jersey, elásticos, musgo, arroz, canasta, diagonal, ochos, calado), generadas al vuelo.
- **Patrones de punto:** 80 patrones de *400 Knitting Stitches: A Complete Dictionary of Essential Stitch Patterns*
  (copia escaneada en Internet Archive), leídos de las instrucciones escritas. 56 de entrenamiento y 24 de prueba.
- **Fair Isle:** 148 diagramas de *Charts for Colour Knitting* extraídos de las páginas escaneadas detectando la
  cuadrícula y leyendo qué celdas tienen punto (`src/fairisle/`). 97 de entrenamiento y 42 de prueba.

Aquí solo se publican las cuadrículas de símbolos con un identificador por patrón; el texto y las imágenes de los
libros no se incluyen.

## Referencia

Ye, T., Dong, L., Xia, Y., Sun, Y., Zhu, Y., Huang, G. y Wei, F. (2024). *Differential Transformer*.
arXiv:2410.05258. ICLR 2025.
