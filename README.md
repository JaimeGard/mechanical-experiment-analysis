# Analisis de experimentos mecanicos

Aplicacion y herramientas en Python para analizar ensayos mecanicos. La primera
version usable esta centrada en microindentacion Mach-1; la estructura queda
preparada para agregar tension, compresion y flexion mas adelante.

La idea del proyecto es simple: subir datos, revisar que las muestras y
condiciones esten bien detectadas, calcular resultados, comparar metodos y
descargar tablas o graficos listos para usar.

## Estado actual

El flujo principal funciona para microindentacion:

1. Subir archivos `.txt` de Mach-1 o un `.zip` con carpetas de condiciones.
2. Detectar muestra, replica y condicion desde nombres de archivo/carpeta.
3. Corregir la tabla de condiciones antes de analizar.
4. Calcular con dos estrategias de descarga:
   - `m fijo 2.5`, equivalente al flujo historico.
   - `m ajustado`, para comparar contra un ajuste libre.
5. Comparar dos formas de modulo:
   - `E_op_original`, formula del codigo antiguo.
   - `E_sample_corrected`, formula corregida con propiedades del indentador.
6. Revisar curvas de carga/descarga y la pendiente usada para el ajuste.
7. Crear boxplots, barras o lineas.
8. Descargar tablas, control de calidad y graficos.

Mas detalle del flujo esta en [docs/flujo_microindentacion.md](docs/flujo_microindentacion.md).

## Estructura

```text
.
├── app.py
├── microindentation_analysis.py
├── microindentation_statistics.py
├── Codigo.py
├── anova_hardness_eop.py
├── config/
├── data/
│   └── example/
├── docs/
├── legacy/
├── results/
├── src/
│   └── mechanical_analysis/
└── tests/
```

- `app.py`: interfaz Streamlit para usar el flujo guiado.
- `microindentation_analysis.py`: motor de calculo para curvas Mach-1.
- `microindentation_statistics.py`: analisis estadistico por consola.
- `config/parameters.yaml`: parametros cientificos por defecto.
- `legacy/`: copias historicas de los scripts originales.
- `Codigo.py` y `anova_hardness_eop.py`: compatibilidad con nombres antiguos.
- `data/example/`: archivo pequeno de ejemplo; los datos reales no se suben.
- `results/`: carpeta local para salidas generadas.

## Instalacion

```powershell
python -m pip install -r requirements.txt
```

Si Python tiene problemas de certificado en Windows, usar:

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
datos_microindentacion.zip
├── condicion_1/
│   ├── muestra_1.txt
│   └── muestra_2.txt
└── condicion_2/
    ├── muestra_1.txt
    └── muestra_2.txt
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
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_*.py"
```

## Notas para GitHub

- No subir datos crudos reales si son privados o pesados.
- No subir resultados generados, figuras temporales ni CSV de salida.
- Mantener `legacy/` como referencia historica mientras se valida la app.
- Antes de cambiar formulas, comparar contra `E_op_original` y `m fijo 2.5`.
