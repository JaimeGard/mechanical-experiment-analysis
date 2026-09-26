# Analisis de experimentos mecanicos

Aplicacion Streamlit y motores en Python para analizar ensayos mecanicos de
microindentacion, compresion, traccion y flexion a 3 puntos.

El objetivo del proyecto es que el flujo sea util en laboratorio y trazable:
subir datos, revisar condiciones, ver la limpieza aplicada, calcular
propiedades, comparar grupos y descargar tablas/graficos sin perder registro de
las decisiones que pueden cambiar los resultados.

## Estado actual

Implementado en la app:

- Microindentacion Mach-1: lectura de curvas, separacion carga/descarga,
  reproduccion del metodo historico con `m = 2.5`, ajuste con `m` libre,
  `E_op_original`, modulo corregido con propiedades del indentador, dureza,
  Hertz y graficos de la region ajustada.
- Compresion: lectura de `.csv/.xlsx/.xls` o `.zip`, calculo stress-strain
  desde columnas instrumentales o carga/posicion, convencion de signos,
  limpieza trazable, modulo de Young, esfuerzo maximo, energia y graficos.
- Traccion: mismo flujo que compresion, con dimensiones reales de probeta para
  area y longitud inicial. Los presets ASTM D638 quedan como referencia
  editable y requieren confirmacion del usuario.
- Flexion a 3 puntos: calculo de esfuerzo y deformacion flexural con
  `stress = 3FL/(2bd^2)` y `strain = 6Dd/L^2`, modulo flexural, resistencia
  flexural maxima, energia y graficos.
- Estadistica: descriptivos, ANOVA/Tukey manual y ruta automatica por supuestos
  con Shapiro, Levene, Welch o Kruskal-Wallis cuando corresponde.
- Descarga de resultados, curvas procesadas, curvas crudas estandarizadas,
  control de calidad, reporte de limpieza y graficos.

En validacion:

- Contraste de cada formula con datos patron, calculos manuales o resultados
  experimentales de referencia.
- Parametros reales de microindentacion: radio efectivo del indentador, limite
  de region esferica, Poisson del material, propiedades del indentador, beta y
  factor de profundidad de contacto.
- Comparacion sistematica de curvas suavizadas vs no suavizadas en
  microindentacion.
- Estadistica Weibull separada para resistencia/falla de materiales cuando sea
  pertinente.

## Flujo de uso

1. Elegir el tipo de ensayo en la barra lateral.
2. Definir dimensiones reales, signos, limpieza y region elastica.
3. Subir archivos sueltos o un `.zip` con carpetas por condicion.
4. Revisar lectura, limpieza y datos crudos/procesados.
5. Corregir nombres de condicion o excluir muestras.
6. Revisar curvas individuales y la recta usada para el modulo.
7. Crear graficos comparativos con condiciones seleccionadas.
8. Ejecutar estadistica y descargar resultados.

## Trazabilidad cientifica

El programa registra en tablas:

- Conversiones de unidades detectadas por nombre de columna, por ejemplo `gf` a
  `N`, `mN` a `N`, `um` a `mm`, `GPa` a `MPa` y `% strain` a `mm/mm`.
- Convencion de signos aplicada, especialmente para compresion negativa.
- Puntos afectados por cada paso de limpieza: offset, negativos, puntos
  repetidos, saltos verticales y ruido inicial.
- Metodo de region elastica, limites usados, `R^2` y numero de puntos del
  ajuste.

## Estructura

```text
.
├── app.py
├── compression_analysis.py
├── tension_analysis.py
├── flexion_analysis.py
├── microindentation_analysis.py
├── microindentation_statistics.py
├── config/
│   └── parameters.yaml
├── data/
│   └── example/
├── docs/
├── legacy/
├── results/
├── src/
│   └── mechanical_analysis/
└── tests/
```

- `app.py`: interfaz Streamlit.
- `compression_analysis.py`, `tension_analysis.py`, `flexion_analysis.py`:
  motores principales de ensayos stress-strain.
- `microindentation_analysis.py`: motor principal de microindentacion.
- `src/mechanical_analysis/`: funciones reutilizables para lectores, unidades,
  flexion, estadistica, graficos e indentacion.
- `config/parameters.yaml`: fuente principal de parametros por defecto.
- `legacy/`: copias historicas de scripts originales para comparacion.
- `tests/`: pruebas automaticas de calculos mecanicos.

## Instalacion

```powershell
python -m pip install -r requirements.txt
```

Si Python tiene problemas de certificado en Windows:

```powershell
python -m pip install --user --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt
```

## Ejecutar la app

```powershell
python -m streamlit run app.py
```

Abrir:

```text
http://localhost:8501
```

## Preparar datos

La forma recomendada es comprimir la carpeta completa de datos y subir el `.zip`
a la app:

```text
datos.zip
├── condicion_1/
│   ├── muestra_1.csv
│   └── muestra_2.csv
└── condicion_2/
    ├── muestra_1.csv
    └── muestra_2.csv
```

La app usa esas carpetas como primera propuesta de condicion. Despues se puede
corregir manualmente en la tabla editable.

## Ejecutar scripts por consola

```powershell
python .\microindentation_analysis.py --input-dir .\data\raw\microindentation
python .\microindentation_statistics.py
```

## Tests

```powershell
$env:PYTHONPATH = "src;."
python -m unittest discover -s tests -p "test_*.py"
```

## Notas para GitHub

- No subir datos crudos reales si son privados o pesados.
- No subir resultados generados, figuras temporales ni CSV de salida.
- Mantener `legacy/` como referencia historica mientras se valida la app.
- No presentar un calculo como validado hasta contrastarlo con datos conocidos,
  calculos manuales o resultados experimentales de referencia.
