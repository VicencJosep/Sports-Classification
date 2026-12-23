# Esquemas comparados v2: PAVE frente a nuestra cadena

Cuatro láminas A3 que comparan pieza a pieza PAVE (ganador de PCBAS 2026) con T-DEED SNB_tv3 + estado del juego, cada
una seguida de una página de explicación en llano.

- `HECHOS.md`: única fuente de cifras (con lo dudoso, lo deducido y los errores de la v1).
- `base.py`: librería de dibujo (lienzo SVG A3, pictogramas, guardado); `python3 base.py` saca el muestrario.
- `lamina_N.py` (1-4): `dibujar()` → la lámina; `lamina_N_explicacion.md`: su página en llano.
- `generar.py`: guarda las láminas y monta el PDF y el Word.

Regenerar (en el host; PyMuPDF y python-docx en el PYTHONPATH, p. ej. `pip install --target <dir> pymupdf python-docx`):

    PYTHONPATH=<dir> python3 scripts/esquema_comparado/generar.py

Salida en `docs/estado_del_arte/pave_esquema/`: `lamina_N_<slug>.svg|png` (PNG a 200 dpi), `esquemas_pave.pdf` (9 páginas
vectoriales: portada y, por lámina, lámina + explicación) y `esquemas_pave.docx` (misma secuencia). La v1 está en `v1/` y
la genera `scripts/esquema_pave.py`.
