# Decisiones de implementación de la Fase 2

## Estado e interpretación

El informe SOTA está en [phase-2-sota.md](phase-2-sota.md). Es una propuesta de
arquitectura y una síntesis bibliográfica, no una prueba de que los modelos
propuestos se hayan entrenado o validado con datos de campo Freesun/NB.

Las cifras de precisión, los coeficientes específicos de materiales y las
estimaciones de vida útil restante deben considerarse sin verificar hasta
comprobar la fuente, los datos, las condiciones operativas y el método de
evaluación. El simulador puede probar si un método recupera la verdad-terreno
que él mismo generó; no puede demostrar precisión en campo.

## Decisiones para el producto mínimo viable

- **Estimación de temperatura:** generar la temperatura de unión oculta a
  partir de un modelo térmico RC sencillo y documentado. Empezar por este
  baseline físico o ingenuo; compararlo con un LSTM en escenarios reservados
  antes de considerar PINN, atención o arquitecturas convolucionales.
- **Ventanas adaptativas:** seleccionar duraciones acotadas mediante lógica
  determinista de régimen operativo (perfil solar, reposo o transitorio de
  carga NB). Registrar tanto la duración como el número de muestras. No delegar
  el muestreo ni las decisiones de protección a un agente LLM.
- **Degradación del aislamiento:** usar como mecanismo sintético un acumulador
  configurable de exposición a humedad. Una formulación inspirada en Peck es
  una hipótesis, no una ley de vida útil calibrada sin parámetros y evidencia
  específicos del material.
- **Extracción de tendencia:** comparar primero un estimador simple de
  baseline/tendencia; añadir STL solo si resulta útil para la cadencia y
  estacionalidad generadas.
- **Evaluación:** separar ejecuciones o escenarios completos en orden temporal
  para evitar fuga entre ventanas solapadas. Informar el error de temperatura,
  falsas alarmas y omisiones, antelación de detección y coste relativo de
  predicciones tempranas frente a tardías. Informar RUL solo cuando el
  simulador defina un umbral y un instante de fallo verdaderos.
- **Límite de los agentes:** el código convencional gestiona telemetría,
  selección de régimen, predicción y comprobaciones de política. Los agentes
  ADK explican la evidencia de eventos y solicitan acciones simuladas; no
  emiten órdenes a equipos reales.

## Contrato de telemetría y siguiente paso

El contrato v1.0 y sus ejemplos están en
[phase-2-versioned-telemetry-schema.md](phase-2-versioned-telemetry-schema.md).
Separa las muestras observables del archivo de etiquetas, asigna las
particiones por ejecución y especifica señales y valores ausentes. La cadencia
de 1 Hz se plantea como una configuración inicial de la demo, no como estándar
SCADA universal.

## Implementación de la incidencia #3 por fases

La lógica determinista reutilizable está en el paquete
`predictive_maintenance` y sus pruebas se ejecutan con
`python -m unittest discover -s tests -v`. Para generar un ejemplo reproducible
fuera del repositorio:

```powershell
python -m predictive_maintenance.demo --output C:\temp\predictive-maintenance-demo --seed 42
```

El comando escribe `telemetry.jsonl`, `labels.jsonl`, `manifest.json`,
`windows.jsonl` y `evaluation.json`. La cadencia, los umbrales, las duraciones,
el stride y los parámetros RC del demo son explícitos y se guardan en los
artefactos; tienen estatus `synthetic_unvalidated` y no son valores recomendados
para activos reales. Las configuraciones de las primitivas se pueden sustituir
al llamar directamente a las funciones de simulación y ventana.

1. **Regímenes y ventanas:** implementados clasificadores solares con
   histéresis/debounce y NB con detección inmediata de rampas, más una selección
   temporal acotada que marca `insufficient_history` y aplica stride, con opción
   de selección forzada en una transición. El pipeline procesa cada ejecución
   después de asignar sus particiones; el buffer no cruza ejecución, activo,
   perfil, esquema ni partición. Las muestras solo aceptan campos de telemetría
   y características incluidos en la lista permitida.
2. **Particiones:** implementada la asignación cronológica determinista de
   `run_id` completos a `train`, `validation` y `test`, antes de construir
   ventanas. No realiza todavía agrupación de generalización por familia o
   activo.
3. **Evaluación:** implementados MAE/RMSE, puntuación de alarmas por evento con
   cooldown, antelación, omisiones, alarmas tardías y falsas alarmas por hora,
   desglosados por perfil/escenario; la regresión se desglosa además por régimen
   operativo. El MAE de RUL se limita a ejecuciones con fallo observado. Los
   costes asimétricos son opcionales, requieren pesos, unidad, fuente y
   justificación; el demo no agrega costes sin esos datos. El baseline RC usa
   solo señales observables y consulta las etiquetas por separado. Separa la
   regresión de estado actual del pronóstico de persistencia a `t + H`, evaluado
   solo si existe una muestra objetivo con timestamp exacto.
4. **Entorno sintético:** `predictive_maintenance.simulator` genera perfiles
   Freesun/NB con semilla, degradación configurable, paso físico separado de la
   cadencia emitida, etiquetas futuras y un manifiesto de particiones. Admite
   intervalos NB sintéticos distintos durante sesión y reposo; cada muestra
   declara el próximo intervalo esperado y el buffer solo reinicia el historial
   si el hueco excede tanto ese intervalo como el `max_gap_s` configurado. Las
   ventanas usan cobertura UTC y mínimo de observaciones por régimen. Esta
   capacidad no verifica las cadencias candidatas del informe ni acredita una
   configuración de equipo real. La integración física aún mantiene la carga
   observada durante los subpasos entre emisiones; los eventos operativos que
   ocurran dentro de un intervalo largo no se resuelven con fidelidad física.
   Los escenarios etiquetados incluyen deriva térmica gradual, ESR con ley de
   potencia configurable, aislamiento dependiente de humedad acumulada y
   asimetría de fase progresiva. Sus parámetros y severidad normalizada se
   guardan en la verdad-terreno y el manifiesto como supuestos no validados;
   los cambios normales de irradiancia/carga no se etiquetan como degradación.
5. **Hitos sintéticos:** aviso predictivo objetivo, evento de protección
   sintético y fin de vida tienen fracciones configurables y marcas temporales
   separadas, independientes de la marca de fallo. Son fracciones de progreso
   interno no validadas; la fecha objetivo de aviso no representa una predicción
   realizada. No se usan los candidatos de la página 14 como límites reales.
   **Pendiente:** cadencias Freesun/NB verificadas en fuentes primarias,
   cobertura térmica e higrotérmica a escala adecuada, modelo LSTM/PINN, datos
   de campo, calibración física y agrupación de generalización por activo. El
   baseline de persistencia y las etiquetas sintéticas no demuestran precisión
   en equipos reales.

El diseño y sus criterios completos siguen en
[phase-2-windowing-and-evaluation.md](phase-2-windowing-and-evaluation.md).

## Entrenamiento especializado inicial

El módulo `predictive_maintenance.training` construye ventanas causales de
30 segundos y elimina el cruce entre particiones, activos y ejecuciones. El
modelo secuencial disponible es una MLP sobre la secuencia de observables
aplanada y normalizada con parámetros ajustados solo sobre train. Se compara
con una regresión logística sobre las mismas ventanas.

El entrenamiento usa pesos inversamente proporcionales a la frecuencia de clase,
selecciona el umbral con validación y evalúa test una sola vez. El informe incluye
clases positivas/negativas, balanced accuracy, precision/recall, PR-AUC, ROC-AUC,
Brier score, matriz de confusión, curvas de pérdida y accuracy de validación,
resultados por perfil y métricas de eventos.

Ejecutar:

```powershell
python -m predictive_maintenance.training_demo --output artifacts/model-training --seed 42
```

La demo escribe el dataset y `training_report.json`; los artefactos se consideran
sintéticos y no validados. El [notebook de evaluación](../notebooks/model_training_evaluation.ipynb)
reproduce gráficos comparativos y explica los límites del ajuste.

## Interfaz de predicción exportada

`export_prediction_artifact()` crea:

- `prediction_model.joblib`: pipeline versionado con escalado y MLP.
- `prediction_schema.json`: número de muestras, campos permitidos, salida y
  restricciones sintéticas.
- `artifact_sha256`: huella reproducible del archivo empaquetado.

`PredictionService` valida el artefacto al inicializarse y `predict(samples)`
comprueba la ventana temporal, los campos y sus tipos. `null` se procesa
causalmente con el último valor disponible en la ventana (o cero si aún no hay
uno); `quality.missing_fields` conserva la distinción entre una señal ausente y una
que no aplica al perfil en el registro original. No se admite `NaN`, infinitos
ni timestamps no UTC.
La interfaz devuelve un score, clase predicha, umbral usado y versión del
modelo. No ejecuta acciones ni calibra límites de protección.

## Herramientas de consulta y predicción

`predictive_maintenance.tools` expone dos funciones acotadas que pueden
registrarse en una capa de agente:

- `query_telemetry_history(telemetry_path, asset_id, start_utc, end_utc, limit)`
  lee solo `telemetry.jsonl`, incluye los límites temporales, ordena las muestras
  por timestamp y comunica si el máximo de resultados truncó la consulta.
- `predict_asset_risk(telemetry_path, artifact_path, asset_id, as_of_utc)`
  obtiene del historial la ventana exacta requerida por el artefacto y llama a
  `PredictionService`. Rechaza ventanas incompletas, muestras de distintas
  ejecuciones/perfiles y timestamps que no sigan la cadencia fija del modelo.

Las fechas de entrada deben ser ISO 8601 con zona UTC. La consulta devuelve
hasta 100 registros por defecto y permite configurar un máximo de 1000; si
supera el límite, devuelve las muestras más recientes e informa del truncamiento.
Archivos ausentes, JSONL dañado, campos inválidos y entradas fuera de contrato
generan errores explícitos, nunca una respuesta parcial que oculte el problema.
La salida de predicción incluye archivo de origen, ejecución, perfil, intervalo
consultado, versiones del artefacto/modelo y SHA-256 del artefacto. El modelo
actual espera cadencia fija de 1 Hz; la cadencia variable del NB no se admite en
inferencia hasta que exista un preprocesador entrenado y validado para ese
calendario. El entrenamiento también rechaza ejecuciones cuya separación
temporal no coincida con `sampling_period_s`.

Ejemplo de uso local:

```python
from predictive_maintenance.tools import predict_asset_risk, query_telemetry_history

history = query_telemetry_history(
    "artifacts/data/telemetry.jsonl",
    "asset-001",
    "2026-01-01T00:00:00Z",
    "2026-01-01T00:05:00Z",
    limit=100,
)
prediction = predict_asset_risk(
    "artifacts/data/telemetry.jsonl",
    "artifacts/model/prediction_model.joblib",
    "asset-001",
    "2026-01-01T00:05:00Z",
)
```

Los artefactos `joblib` deben proceder de una fuente de confianza. Estas
funciones no modifican el historial ni ejecutan acciones de mantenimiento.
La incidencia
[#3 — Refinar ventanas y evaluación sintética Freesun/NB con supuestos trazables](https://github.com/ivanloki00/predictive-maintenance-agent-simulated-electric-ecosystem/issues/3)
debe permanecer abierta hasta completar los criterios de aceptación restantes
anteriores; la integración básica con el simulador ya está disponible.
