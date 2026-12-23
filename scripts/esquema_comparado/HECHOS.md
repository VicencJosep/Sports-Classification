# Hechos para las láminas PAVE frente a nuestra cadena (v2)

> Para qué: única fuente de cifras de las láminas v2 (`lamina_N.py`) y de sus explicaciones (`lamina_N_explicacion.md`).
> Regenerar: `PYTHONPATH=<pymupdf + python-docx> python3 scripts/esquema_comparado/generar.py` (ver `README.md`).

Única fuente de cifras (verificado 2026-12-21). (?) = dudoso; [ded] = deducido. Fuentes: P = papers/PAVE-2606.28389v1.md ·
SN = papers/SoccerNet-2026-results-2607.07320v1.md · PV = estado_del_arte/pave_valoracion.md · 4B = datasets_catalogo/
4B_util_en_el_futuro.md · 7.NN = comparativa_benchmark/7.NN_*.md · BS = core/ball_spotting.py · EJ = scripts/estado_juego/.

## 0. Respuesta corta
- **Igual**: dos etapas. Una red de vídeo puntúa cada clase en cada fotograma; luego un transformer de unos 30 s, con
  atención entre jugadores, vuelve a decidir. Mismos datos (FOOTPASS), mismas 8 clases, ±12 f y umbral 0,15.
- **Distinto, etapa 1**: PAVE mira a cada jugador (X3D-L + RoI-Align, 2 s) y sabe «quién». Nosotros miramos la imagen
  entera (T-DEED, 8 s): «qué y cuándo».
- **Distinto, etapa 2**: PAVE escribe (fotograma, acción, rol), y de ahí equipo y dorsal. La nuestra da 9 probabilidades
  por instante.
- **Distinto, decisión**: PAVE vota con 4 modelos; nosotros usamos 1 con NMS suave. Su votación, copiada, es ruido.
- **Cifras**: PAVE 60,9 en val y 58,9 en challenge, con equipo y dorsal. Nosotros 54,7 → 61,9 en val, solo la clase. No es
  la misma métrica.
- **Desde el 18-12**: las posiciones de FOOTPASS esconden la respuesta (fuga). Sin ella aportan +1,7; con nuestro tracking,
  +0. La etapa 2 no viaja fuera de FOOTPASS: vía cerrada el 19-12. PAVE usa esos mismos datos.

## 1. Por bloque (PAVE | NUESTRO)

**Entrada**
| PAVE | NUESTRO |
|---|---|
| Vídeo 1920×1080 a 25 fps; trabaja a 352×640, como el baseline (PAVE no lo declara) (?) (4B l.6-11) | El mismo vídeo en val. La red ve la imagen entera a 796×448, 1 de cada 2 f (12,5 Hz) (BS). SN-BAS en 720p |
| + datos tácticos de los 22 por fotograma: x, y, vx, vy, equipo (lado 0/1), dorsal, rol (13 × 2 = 26 huecos), caja o NaN; sin balón (4B l.7; PV §1) | Etapa 2: 31 curvas de `SNB_tv3` + las mismas posiciones de FOOTPASS (EJ/preparar.py) |
| No detecta ni sigue: usa los tracklets del dataset (PV §0) | Tracking propio, medido en §7.44 |

- **FOOTPASS = SN-PCBAS-2026**, 54 partidos de 2023/24; la unidad es la mitad. Train: 48 partidos (96 mitades), 91.327
  eventos. Val: game_18/24/47, 6.070. Challenge: game_0/36/50, 5.595, etiquetas ocultas (4B l.6-12; recuento del h5).
- **Eventos**: pase · conducción · cabezazo · centro · banda · bloqueo · tiro · entrada.
  - train: 45.621 · 35.527 · 3.642 · 2.156 · 1.730 · 1.269 · 1.097 · 285 (h5);
  - val: 3.059 · 2.470 · 162 · 111 · 97 · 78 · 67 · 26 (7.41 §2).
- **Etiqueta**: (fotograma, equipo, dorsal, clase) (4B l.13).
- **Con caja**: 8,7 jugadores por paso en val (7,4 / 10,2 / 9,4 por partido) y 8,4 en train (comprobar_*.md; 7.42 §1).
  G2, nadie con caja: 614 de 6.070 eventos de val (7.42 §4).
- **Fuga**: las posiciones de quien no se ve están interpoladas. En los tramos sin cámara, la aceleración máxima en los
  eventos es ×5 la de un instante al azar, y la fila del ejecutor coincide con la anotación en el 74-79 % de los G2
  (7.42 §0.3, §5).

**Etapa 1**
| PAVE: TAAD | NUESTRO: T-DEED `SNB_tv3` |
|---|---|
| 2 s = 50 f, del baseline (?) (PV §1) | 8 s = 100 f muestreados de 200 (train_fase1.py) |
| X3D-L (CNN 3D) + RoI-Align con la caja: un vector por jugador y fotograma (P §2.1) | RegNetY-800MF 2D + GSF (1/4 de canales); 1 ficha de 768 por fotograma (shift.py) |
| Transformer temporal: d 256, 4 capas, 8 cabezas; no dice si quita la TCN (?) (P §2.1) | «U» de SGP 100→50→25→50→100 con saltos; ventanas de 9 y 41 fichas (0,7 y 3,3 s) |
| 9 logits por jugador y fotograma, congelados (P §2.1-2.2) | 31 curvas (13 BAS + 18 SN-v2) + desplazamiento, para todo el campo (BS) |
| Arreglan el lr; fondo 0,05; 4 → 6 tracklets (P §2.2). Sin código (PV §1) | Desde challenge2: FOOTPASS 0,5 · SN-BAS 0,33 · SoccerTrack 0,17; 8.000 clips; 1 GPU (args.json) |
| TAAD baseline, test: 23,8 (PV §2) | Val: 54,7 (7.41 §2); ≈ 46 M de parámetros [ded de 7.31] |

**Etapa 2**
| PAVE: DST | NUESTRO: «estado del juego» (§7.41) |
|---|---|
| 750 f = 30 s, del baseline (?) (PV §1) | 384 pasos = 30,7 s (modelo.py) |
| 26 huecos × (x, y, vx, vy, visible + 9 logits) = 364 por fotograma (P §3.1) | 22 × 9 rasgos (x, y, vx, vy, equipo, con caja, cx, cy, alto) + rol + token «campo»; curvas [p, log p] = 62 |
| Espacial: 1 capa, d_p 64, 4 cabezas, solo estado; luego temporal por jugador. Espacial primero: +1,87 (P §3.1-3.2) | Entre jugadores: 2 capas, d_p 64, 4 cabezas. Sin temporal por jugador |
| Media + «game-state logits» → se suma a la entrada, con un «Frame One-Hot Encoding» sin definir (?) (P Fig. 1) | campo + media → 192, curvas → 192: se suman |
| Codificador 6 + decodificador 6, d 512 (P §3.3) | Temporal de 4 capas, d 192, 8 cabezas |
| Escribe (fotograma, acción, rol) → equipo y dorsal [ded] | 9 probabilidades por paso, sin jugador |
| 10 épocas; la mejor por barrido, sin decir en qué conjunto (P §3.3) | 42 de train + 6 de reserva; val solo mide; 1,96 M (log.md) |

**Decisión y salida**
| PAVE | NUESTRO |
|---|---|
| 4 DST en val: A 56,7 · B 57,1 · C 57,2 · D (en paralelo) 56,9 (P §3.3) | Un modelo; 2 semillas promediadas, no ensemble |
| Fusión por (equipo, dorsal, clase) a ±12 f: media × √(n/4) (×1 / ×0,87 / ×0,71). Con 1 voto se tira, salvo la entrada (P §4) | Candidatos ≥ 0,01; NMS suave ±12 pasos (±0,96 s); umbral 0,15; 1 a 1 a ±12 f (eval_bas.py) |
| τ = 0: elegirlo por clase en val da 48,0 frente a 48,6 en challenge (P §3.4) | Su fusión en nuestros modelos: 86,9 / 82,1 frente a 86,3 / 82,3; mejor ensemble 86,9 / 82,5 (F1 al mejor umbral, Mboro / FOOTPASS) (7.33) |
| Salida: (fotograma, clase, equipo, dorsal) [ded] | Salida: (instante, clase, confianza); en producción solo la etapa 1 |

## 2. Métrica y comparabilidad
- **Macro-F1@0,15** (SN §3.2): se descarta lo que puntúa < 0,15. Acierto = a ±12 f (±0,48 s) con la misma clase, equipo y
  dorsal. Se promedian las 8 clases: la entrada (26) pesa lo mismo que el pase (3.059).
- **Nosotros**: mismos partidos, tolerancia y umbral, pero solo la clase. Es una cota superior; se pone al lado de PAVE con
  el aviso «PAVE: + equipo y dorsal».
- **Challenge**: son otros partidos y no tenemos cifra. PAVE frente a baseline, siempre en challenge.
- **Val es optimista**: PAVE elige en val (+1-2, 7.41 §3.6) y `SNB_tv3` eligió checkpoint con FOOTPASS val (7.39 §4.1).
- **Baselines de test**: tres por separado (SN l.470), no una cadena. TAAD 23,8 · + GNN 34,5 · + DST 46,4 en macro; en micro
  35,9 · 52,1 · 67,5 (4B l.10).
- **Otras varas**, en otra gráfica: F1 al mejor umbral (82,3 / 86,3), mAP, amateur.
- **Ruido**: 1,6 entre semillas de `SNB_tv3` (7.39 l.266); 1,0-1,3 en la etapa 2 (7.41 §0). A-D, dentro del ruido.
- **Con fuga**: 67,2 / 66,2 van tachados. Parte del 60,9 de PAVE viene de esos datos; no sabemos cuánto.
- **Oráculo**: 61,1 (`SNB_tv3` con umbral 0,25 elegido en val), no comparable. El τ de PAVE ≠ el umbral 0,15.

## 3. Resultados (Macro-F1@0,15) y lecciones
- **PAVE, challenge**: 46,4 (baseline) → 48,6 → 55,1 → 58,9 (ensemble): 1.º de 6, +12,5; el 2.º 56,40 (SN tabla 2).
- **PAVE, val**: 54,1 → 54,9 → 56,7 → 60,9 (P tabla 1). De val a challenge pierde 5,5 · 1,6 · 2,0. Ensemble: +4,2 sobre A,
  +3,7 sobre C.
- **Nosotros, val, solo clase** (7.39 §6; 7.41-7.44):
  - challenge2 46,3 · `SNB_tv3` 54,7 · `SNB_tv3L` 57,5;
  - etapa 2 solo curvas 61,9 / 60,6 (61,3) · solo posiciones 54,7;
  - posiciones de FOOTPASS 67,2 / 66,2 (66,7, con fuga) · sin fuga 62,3 / 63,6 (63,0) · nuestro tracking 61,9 (1 semilla).
- **Escalera** (resta nuestra): 54,7 → +6,6 leer las curvas → +1,7 posiciones honestas → +3,7 fuga = 66,7.

| Por clase | cond. | pase | centro | banda | tiro | cabez. | entrada | bloqueo |
|---|---|---|---|---|---|---|---|---|
| PAVE (P tabla 2) | 83,9 | 84,0 | 76,4 | 82,8 | 67,7 | 45,0 | 12,3 | 35,4 |
| `SNB_tv3` | 64,4 | 74,2 | 69,4 | 57,3 | 48,4 | 67,0 | 19,0 | 37,6 |
| Solo curvas, s0 | 81,1 | 80,6 | 65,3 | 77,5 | 64,1 | 70,8 | 17,0 | 38,5 |
| Con fuga, s0 | 83,8 | 87,8 | 73,3 | 90,5 | 64,6 | 74,1 | 20,5 | 43,0 |
| Sin fuga, media (oficial_fuga.md) | 80,0 | 81,6 | 73,4 | 73,3 | 61,0 | 72,4 | 17,2 | 45,3 |
| Nuestro tracking (7.44 §3) | 80,8 | 84,9 | 71,6 | 71,7 | 65,3 | 73,0 | 9,1 | 38,5 |

PAVE gana donde decide la posición (banda, conducción, tiro); nosotros, donde decide el contacto (cabezazo, bloqueo).

**Lecciones**
- **Fuga (§7.42)**: la ganancia de las posiciones está donde no se ve a nadie. El recall de G2 pasa del 47,9 al 82,1 %; sin
  la fuga, al 52 %. La banda se gana entera en las repeticiones.
- **Sin fuga**: +1,7, al borde del ruido; +0 al mejor umbral.
- **No viaja (§7.43)**: la F1 cae en Middlesbrough (86,3 → 84,7-85,2), en Vandalia (72,2 → 56-64) y en La Roca
  (65,9 → 45-56). El modelo aprende cómo anota FOOTPASS. Vía cerrada el 19-12 (hoja_de_ruta l.106).
- **Nuestro tracking (§7.44)**: recupera el 90-97 % de las cajas y acierta el equipo en el 96 %. Falla en la identidad
  (tracklets de 4,8-6,9 s) y en la homografía propagada (1,1-2,6 m). Cuesta 4,3-5,5 h por partido y empata. Trackear los 48
  de train (≈ 9 días de GPU) está pendiente de decidir.
- **Velocidades, no metros**: sin velocidades el modelo da 10,1 / 6,2 (métrica interna, 7.42 §3).
- **El estado del juego en PAVE**: TAAD 23,8 → TAAD + DST 46,4, +22,6 (PV §2).

## 4. Glosario
- **Datos tácticos**: el «radar» del partido (metros, velocidad, equipo, dorsal y puesto de cada jugador).
- **Hueco de rol**: 26 asientos fijos (13 puestos × 2); siempre quedan 4 vacíos.
- **Imputación / fuga**: inventar la posición de quien no se ve / que la entrada esconda la respuesta (un quiebro justo en
  la acción).
- **G1 / G2 / G3**: el ejecutor tiene caja / nadie la tiene / otros sí, él no.
- **Tracklet**: el recorrido de un jugador durante unos segundos.
- **CNN 3D / GSF**: mira varios fotogramas a la vez / deja a una red de fotos sueltas asomarse a las vecinas.
- **RoI-Align**: recortar del resumen de la imagen la zona de un jugador.
- **Atención**: cada ficha consulta a las demás. **Espacial**: entre jugadores. **Temporal**: entre instantes.
- **SGP**: la mezcla temporal de T-DEED, con convoluciones.
- **Autorregresivo**: escribe pieza a pieza, como un acta.
- **Logit / fondo**: la puntuación bruta / «no pasa nada».
- **Curva**: la probabilidad de una clase en el tiempo.
- **Ensemble**: votan varios modelos. **NMS suave**: rebaja los picos vecinos.
- **F1 / macro / micro**: precisión y recall en una sola nota / media por clase / todos los eventos juntos.
- **Control**: el mismo modelo sin la señal que se prueba. **Oráculo**: elegido mirando las respuestas.
- **H propagada**: la homografía arrastrada desde otro fotograma.

## 5. Errores de la v1 → corrección
- **«+4,2 sobre el mejor»** → es sobre A; sobre C, +3,7.
- **«4 DST espacial-primero»** → D va en paralelo.
- **«Entrada 26/96 mitades»** → 285 en train y 26 en val (errata del informe).
- **«~6 → ~2, reduce la varianza»** → 5,5 · 1,6 · 2,0.
- **«TAAD → GNN → DST»** → tres baselines separados.
- **Métrica**: añadir el 0,15. **τ** → «ajuste τ»; el 48,0 y el 48,6 son de challenge.
- **«Logits TAAD» y «one-hot de ventana»** → sin definir en el informe.
- **«Sustituye la TCN»** → se añade.
- **«Centrados», 352×640 y 4-5 tracklets** → son del baseline.
- **Progresión de PAVE**: añadir el 46,4. **Rol → dorsal**: [ded]. **Datos tácticos**: aviso de fuga.
- **`SNB_tv3`**:
  - 1 GPU, no DDP; sin mixup; lr con la nota de §7.37;
  - la cabeza SN no está congelada: no se entrena;
  - candidatos ≥ 0,01 y NMS suave ±12, no máximos locales ±6;
  - PyAV solo al entrenar; SN-BAS 720p y amateur a 30 fps.
- **«PAVE recorta al jugador»** → fotograma entero + RoI-Align.
- **«Misma métrica»** → no lo es. **«66,7 frente a 60,9»** → tachar; las cifras reales son 61,9 / 63,0 / 61,9.
- **«+5,4 de posiciones», insignia «TECHO»** → +1,7 honestos + ≈ 3,7 de fuga; insignia «CON FUGA».
- **Otras cifras**: «2,6 M» → 1,96 M; «media 7,9» → 8,7; «~1 min por época» → 0,4-1,5.
- **«Tiro sin cambio»** → 48,4 → 64,6 / 68,4, igual que el control.
- **«Control +6,6»** → solo en FOOTPASS.
- **Plan de los pasos 2-4 y del balón** → ya hay resultados: = control; balón 67,5 frente a 67,2; banco §7.44; vía cerrada.
- **«86,9 frente a 86,3»** → etiquetar «F1 al mejor umbral».

## 6. Ideas gráficas
- **Rejilla**: 5 columnas iguales, PAVE arriba y nosotros abajo; caja gris tachada donde falta una pieza; regla de tiempo
  2 s / 8 s / 30 s.
- **Colores**: gris dataset, azul baseline, naranja PAVE, verde nuestro, rojo fuga. Sello en cada cifra: publicado / medido /
  [ded].
- **Entrada**: un fotograma con unas 9 cajas junto al campo cenital de 22 puntos (imputados, discontinuos); 26 asientos con
  4 vacíos; la fuga como trayectoria lisa con codos y la aceleración ×5.
- **Etapa 1**: la misma tira de película en las dos filas (2 s + tijeras RoI frente a 8 s enteros); un mapa 50 × 9 por
  jugador frente a 31 curvas.
- **Etapa 2**: cubos 750 × 26 × 14 frente a 384 × 22 × 9; la atención como líneas entre puntos y arcos en el tiempo; el
  decodificador como máquina de escribir.
- **Decisión**: 4 carriles con bandas de ±12 f y el contador de votos.
- **Métrica**: una ventana de ±0,48 s con tres predicciones (✓ / dorsal mal ✗ / fuera ✗) y un termómetro con la raya en 0,15.
- **Resultados**: una cascada 54,7 → 66,7 con el tramo de la fuga rayado en rojo; PAVE como rombo hueco; puntos por clase;
  tres paneles «¿viaja?».
