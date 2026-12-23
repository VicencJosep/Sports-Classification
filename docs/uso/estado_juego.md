# Segunda etapa «estado del juego» (`scripts/estado_juego/`)

Modelo pequeño que decide la acción a partir de las **posiciones de los 22 jugadores** (datos tácticos de FOOTPASS) y de
las **curvas del spotter congelado** (`SNB_tv3`). Es el equivalente del DST de PAVE con nuestro spotter en el papel del
TAAD. Resultados y lectura: `docs/comparativa_benchmark/7.41_estado_juego_footpass.md` (techo con posiciones perfectas) y
`7.42_estado_juego_fuga.md` (paso 2, balón y por qué valen tanto: la imputación de FOOTPASS lleva la etiqueta).

## Ficheros

| Fichero | Qué hace |
|---|---|
| `comprobar.py` | Paso 0: el h5 táctico, las etiquetas y la caché del spotter comparten reloj (tabla por partido). |
| `preparar.py` | Paso 1: un `.npz` por partido a 12,5 Hz en `datasets/SoccerNet/pcbas-2026/estado_juego/` (jugadores, rol, máscara, curvas, eventos). |
| `modelo.py` | Rama de posiciones (atención entre jugadores + token «campo») y rama del spotter; transformer temporal de `W` pasos; 9 salidas. |
| `entrenar.py` | Entrena (42 partidos), para con 6 de reserva, mide val, exporta la caché `<vídeo>.tdeed.EJ_<nombre>.npz`. |
| `oficial.py` | Macro-F1@0,15 oficial de PCBAS frente a `SNB_tv3`, `SNB_tv3L` y PAVE (necesita `eval_bas.py` antes). |
| `degradar.py` | Paso 2: estropea las posiciones como nuestro tracking (`--degradar en_plano,sin_rol,equipo=P,ruido=M,huecos=P,sin_campo,todo`); `reimputar` (los sin caja interpolados por nosotros, sin anclas) y `sin_repeticiones` (pasos sin cajas vacíos) quitan la fuga de §7.42 §5. Ojo: `ruido` recalcula la velocidad a partir de las posiciones ruidosas y eso la destroza; mide la velocidad, no la precisión. |
| `sensibilidad.py` | Sin entrenar: `sensibilidad` (al modelo guardado se le estropea la entrada de val canal a canal) y `eventos` (dónde gana un modelo a otro: por clase, visibilidad del ejecutor G1/G2/G3 y duración del tramo sin cajas). |
| `balon.py` | Balón de nuestro YOLO (`models/ball/yolo11s_snt_ball.pt`, 1280 px) a 12,5 Hz → `<partido>.balon.npz`; `entrenar.py --balon` lo añade como token. ~100 fps de vídeo. |
| `cola_paso2.sh` | Las diez degradaciones del paso 2, cinco por GPU, más `eval_bas.py`, `oficial.py` y la vara al final. |
| `cola_balon.sh` | Espera a los 51 `.balon.npz` y al fin del paso 2; entrena cuatro variantes con `--balon` (perfecta, en plano, píxeles, `sin_jugadores` = spotter + balón). |
| `cola_fuga.sh` | Cuatro afinados sin la fuga (`reimputar` con dos semillas, `sin_repeticiones`, ambas), dos por GPU, más oficial y vara (`cola_fuga_resto.sh` remata si la sesión muere). |
| `aplicar.py` | Aplica la segunda etapa solo sobre curvas a cualquier caché de `SNB_tv3` y escribe `<vídeo>.tdeed.<nombre>.npz` con el formato del pipeline (`--vara` = los seis vídeos de la vara). §7.43: no viaja fuera de FOOTPASS. |
| `tracking_val.py` | §7.44: la cadena de posiciones del pipeline (tracking a stride 2, equipos, homografía con propagación, cinemática) sobre un partido de val de FOOTPASS → `output/estado_juego/tracking/<partido>/tracks_2d.jsonl`. ~2,5 h de GPU por partido. |
| `tracking_vs_footpass.py` | Banco de medida de nuestras posiciones contra el h5 táctico (emparejamiento por IoU): detección, identidad, cobertura y error de la homografía por origen de la H, orientación de los ejes, velocidad y equipo → `benchmark.md/json`. |
| `preparar_tracking.py` | El npz de `preparar.py` pero con nuestras posiciones (solo visibles, velocidad del pipeline en unidades de FOOTPASS con `k` calibrado, huecos cortos interpolados, equipo `left_to_right` por el portero); `--oraculo` = lo mismo desde las cajas de FOOTPASS (identidad y posición perfectas). |
| `evaluar_tracking.py` | Modelos guardados con nuestras posiciones frente a las de FOOTPASS y al control; `--exportar --oficial` saca la cifra oficial. |
| `cola_posiciones.sh` | Espera a los tres `tracks_2d.jsonl` y a los entrenamientos de referencia y corre banco, conversores y evaluaciones. |

## Uso (en el contenedor, con `-e PYTHONPATH=/app`)

```bash
python scripts/estado_juego/comprobar.py --split train              # CPU, minutos
python scripts/estado_juego/preparar.py --split all                 # CPU, ~15 min, 829 MB
python scripts/estado_juego/entrenar.py --nombre ambas --exportar   # GPU, ~45 min (1,5 min/época)
python scripts/estado_juego/entrenar.py --nombre solo_spot --sin-posiciones --exportar   # ~25 min
python scripts/estado_juego/entrenar.py --nombre solo_pos --sin-spotter --exportar       # ~1,5 h
python scripts/benchmark/eval_bas.py --model EJ_ambas --dataset pcbas --merge-high-pass
python scripts/estado_juego/oficial.py EJ_ambas EJ_solo_spot EJ_solo_pos
python scripts/spotter_tv/evaluar_iteracion.py EJ_ambas --sin-md    # vara de §7.40
```

Salidas en `output/estado_juego/<nombre>/` (`log.md` con la tabla por época, `mejor.pt`, `mejor.json`).

## Opciones de `entrenar.py`

`--semilla`, `--epocas 30`, `--paciencia 8`, `--W 384` (30,7 s), `--batch 32`, `--lr 3e-4` (calentamiento 1 época +
coseno con `SequentialLR`), `--radio 2` (pasos etiquetados alrededor del evento), `--peso-fondo 1.0`, `--pesos-clase
no|sqrt`, `--d 192`, `--capas-t 4`, `--gpu`, `--humo` (prueba de 20 iteraciones).

## Trampas

- La métrica interna del entrenador (máximo local ±6 pasos, voraz a ±6) se parece a la oficial pero no es idéntica:
  `SNB_tv3` crudo da 55,1 (reserva) / 56,5 (val) frente a 54,7 oficial. La cifra que se publica sale de `oficial.py`.
- La reserva (`game_10, 21, 23, 32, 38, 45`) la fija `particion()` con semilla 0: no cambiarla entre variantes.
- FOOTPASS no trae balón y solo 6-11 de los 22 tienen caja; las posiciones salen del propio vídeo de TV (tracking de
  Footovision) y los que no se ven se **infieren**. Esa imputación lleva la etiqueta (codos en los eventos y la posición
  anotada del ejecutor aunque nadie lo vea; §7.42 §5): cualquier ganancia en tramos sin cajas (G2) no es información del
  vídeo. Mide siempre por grupo de visibilidad (`sensibilidad.py eventos`) antes de atribuir una mejora a las posiciones.
- Los ficheros que escribe el contenedor son de root: borrarlos con `docker exec`.
