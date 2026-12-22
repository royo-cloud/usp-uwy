# USP con triángulos por año de suscripción

Método para estimar la volatilidad a un año (σ) de los riesgos de reserva y de prima cuando solo hay triángulos por año de suscripción (UWY), el caso habitual en reaseguro.

## Para qué sirve

Un triángulo UWY mezcla siniestros ya ocurridos con exposición sin devengar. Aplicarle Merz-Wüthrich sin más, o reconstruir el triángulo por año de accidente (AY), puede sesgar la σ. Este método estima los componentes de la volatilidad en el triángulo UWY original y los proyecta a base AY.

- Contrastar la σ de la fórmula estándar con datos propios (segunda línea, ORSA).
- Comprobar una USP calculada con los métodos oficiales.
- Calibrar un modelo interno parcial.

**No es un método USP aprobable.** La vía oficial compatible con datos UWY (Método 1 de reserva y método de prima, con cortes de cierre) está en el apartado 7 de la nota técnica.

## Contenido

| Ruta | Qué es |
|---|---|
| `docs/Nota_tecnica` | Método, demostraciones, pruebas, vía USP y límites (PDF y Word) |
| `docs/Adenda_incurridos` | Versión para triángulos de incurridos (PDF y Word) |
| `excel/USP_UWY_v1.xlsx` | Cálculo con pagos, 12 × 12, con fórmulas y sin macros |
| `excel/USP_UWY_incurridos_v1.xlsx` | Cálculo con incurridos y pagos |
| `usp_uwy.py` | Código, para cualquier tamaño y más métodos de BE |

## Uso

```bash
pip install -r requirements.txt
python usp_uwy.py                                              # caso de prueba, pagos
python usp_uwy.py excel/USP_UWY_v1.xlsx                        # datos del Excel
python usp_uwy.py --simular 200                                # demostración por simulación
python usp_uwy.py --incurrido                                  # caso de prueba, incurridos
python usp_uwy.py --incurrido excel/USP_UWY_incurridos_v1.xlsx
python usp_uwy.py --simular-incurrido 200
```

Los datos de ejemplo son simulados.

## Límites

- No se ha probado con una cartera real que tenga las dos bases. En las pruebas con triángulos reales, la base UWY se derivó de la AY.
- Supone contratos anuales que se devengan en dos años naturales como máximo. Quedan fuera los tratados risk attaching que no empiezan el 1 de enero, los plurianuales y las catástrofes.
- La σ de prima es preliminar.
- El motor de las validaciones masivas no está en el repositorio. Las opciones `--simular` permiten una comprobación reducida.
