# Flujo de microindentacion

Este documento resume el orden pensado para que el analisis sea facil de seguir
en la app y en el codigo.

## 1. Entrada de datos

El usuario sube archivos `.txt` de Mach-1 o un `.zip` con carpetas. El `.zip` es
la forma recomendada porque conserva la organizacion experimental.

Ejemplo:

```text
datos_microindentacion.zip
├── pre_autoclave/
│   ├── Lisa/
│   ├── Topo1/
│   └── Topo2/
└── post_autoclave/
    ├── Lisa/
    ├── Topo1/
    └── Topo2/
```

La app detecta condiciones desde esa estructura, pero nunca las trata como
definitivas sin que el usuario pueda revisarlas.

## 2. Revision de muestras

Despues de leer los archivos, la app muestra una tabla con:

- carpeta detectada;
- nombre de muestra;
- replica;
- archivo fuente;
- condicion editable;
- opcion para incluir o excluir.

Esta etapa sirve para corregir nombres, juntar condiciones o sacar curvas que no
deben entrar al analisis.

## 3. Parametros cientificos

Los parametros visibles son los que normalmente se necesitan revisar:

- `Poisson muestra`: por defecto `0.17`.
- `Radio indentador`: por defecto `0.01184 mm`.

Los parametros menos frecuentes quedan como avanzados:

- `Poisson indentador`: por defecto `0.07`.
- `Modulo indentador`: por defecto `1,141,000 MPa`.
- `Limite region esferica`: usado para Hertz.
- `Suavizado`: por defecto `20`, igual al codigo antiguo.
- `Fraccion minima descarga`: por defecto `0.5`, usa la mitad alta de la
  descarga.

## 4. Calculo mecanico

Cada muestra se procesa en paralelo con dos modos:

- `m fijo 2.5`: reproduce el comportamiento historico.
- `m ajustado`: ajusta el exponente de descarga automaticamente.

Tambien se calculan dos modulos:

- `E_op_original`: formula usada por el codigo antiguo.
- `E_sample_corrected`: formula con correccion por indentador.

La comparacion permite decidir con evidencia si el metodo nuevo cambia mucho o
poco los resultados.

## 5. Control visual

La app muestra la curva de carga/descarga de cada muestra. En la figura:

- la curva de carga aparece separada de la descarga;
- el ajuste de descarga aparece en rojo;
- la pendiente inicial aparece como linea roja punteada.

Esto permite ver si el valor numerico viene de una region razonable de la curva.

## 6. Graficos comparativos

El usuario puede elegir:

- variable a graficar;
- condiciones que quiere mostrar o juntar;
- tipo de grafico: boxplot, barras o lineas;
- titulo;
- eje Y;
- colores.

## 7. Salidas

La app descarga:

- `all_x_y.csv`: curvas procesadas;
- `microindentation_results.csv`: tabla de resultados;
- `fit_mode_differences.csv`: comparacion entre `m fijo` y `m ajustado`;
- `processing_qc.csv`: control de calidad;
- imagen PNG del grafico seleccionado.

## Criterio de desarrollo

El codigo antiguo no se pierde: queda como referencia cientifica. La app debe
poder reproducir ese comportamiento antes de aceptar cambios de formulas o
criterios de ajuste.
