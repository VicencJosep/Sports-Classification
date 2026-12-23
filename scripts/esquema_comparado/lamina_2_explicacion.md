# Lámina 2 · Cómo ve la acción cada uno: jugador a jugador o la imagen entera

## Qué muestra

La Etapa 1 · ver la acción, por dentro. Las dos puntúan cada clase en cada fotograma, pero miran cosas distintas: PAVE mira a cada jugador por separado, con la caja que le da el dataset; nosotros (T-DEED SNB_tv3) miramos la imagen entera, sin saber quién es quién. Abajo, ventajas y precio.

## Cómo leerla

Arriba, PAVE en naranja; abajo, NUESTRO en verde; las cuatro columnas (qué mira, red de imagen, red temporal, qué sale) son las mismas en las dos franjas. En PAVE, el color de cada barra dice de dónde sale la pieza: gris, del dataset; azul gris, del baseline de FOOTPASS; naranja, de PAVE. La banda del medio pone un chip por columna: ≠ distinto, ≈ parecido.

Las cotas en letra de máquina son la forma del dato: (100, 768) son 100 fotogramas de 768 números; J, los jugadores con caja. La resolución se da como ancho × alto (640 × 352 y 796 × 448), aunque las cotas la escriben al revés. La regla de tiempo es la misma en las dos. Lo marcado con (?) no lo publica PAVE y se supone igual que en el baseline. En la tabla, ✓ es ventaja, ✗ precio y – ni lo uno ni lo otro.

## Pieza a pieza

1. **Tracklet.** El recorrido de un jugador durante unos segundos: su caja, fotograma a fotograma (naranja, con su estela). En FOOTPASS las cajas, el equipo y el dorsal vienen hechos; PAVE no detecta ni sigue a nadie. Clips de 2 s (50 fotogramas), como el baseline (?).
2. **CNN 3D (X3D-L).** Mira varios fotogramas a la vez y por eso ve el movimiento. Recibe el fotograma entero, no un recorte; viene del baseline.
3. **RoI-Align.** Con la caja, recorta del resumen de la red la zona del jugador: un vector por jugador y fotograma.
4. **Transformer.** Lo que añade PAVE: 4 capas de atención (d 256, 8 cabezas) en las que cada instante de un jugador consulta a sus otros instantes. No dice si quita la TCN del baseline. Al entrenar arregla un fallo del ritmo de aprendizaje (lr), baja el peso del fondo a 0,05 y usa 6 tracklets por clip, no 4.
5. **Logit.** La puntuación bruta de cada clase antes de pasarla a probabilidad: 9 por jugador y fotograma (8 acciones y el fondo, «no pasa nada»). Se congelan y entran tal cual en la Etapa 2 · leer la jugada (estado del juego).
6. **GSF.** Nuestra red de imagen, RegNetY-800MF, mira foto a foto. GSF le deja asomarse a los vecinos: una cuarta parte de los canales se mezcla con los fotogramas de al lado. Sale una ficha de 768 números por fotograma: 100, uno de cada dos (8 s).
7. **SGP.** La mezcla temporal de T-DEED, con convoluciones en forma de U: resume los 100 pasos a 50 y a 25 y los vuelve a abrir; los saltos devuelven el detalle perdido. Ventanas de 9 y 41 fichas (0,7 y 3,3 s).
8. **Curva y desplazamiento.** 31 curvas: 13 de la cabeza BAS, que se afina, y 18 de la de SoccerNet-v2, que no se entrena (sale de challenge2). El desplazamiento corrige cada pico para clavar el instante. Cubren todo el partido.

## Qué significa para nosotros

- Cambia la pregunta. PAVE contesta **quién hizo qué**; nosotros, **qué pasó y cuándo**. Por eso el 54,7 de SNB_tv3 (val, solo la clase, optimista: la versión del modelo se eligió con val) y el 23,8 del TAAD del baseline (test, con equipo y dorsal) no se restan.
- Mirar por jugador, solo, da poco: el TAAD del baseline saca 23,8 y, con la Etapa 2, 46,4; la mejora de PAVE en la Etapa 1 lo sube a 48,6 (challenge). Lo demás sale de su Etapa 2 y de la votación (láminas 3 y 4).
- Copiarla fuera de FOOTPASS exige cajas e identidades. Nuestro tracking (§7.44) recupera el 90-97 % de las cajas y acierta el equipo en el 96 %, pero pierde la identidad (tracklets de 4,8-6,9 s) y cuesta 4,3-5,5 h por partido.
- Lo barato de su Etapa 1 ya está probado en T-DEED: el fondo a 0,05 no ayudó en TV (§7.33), arreglar nuestro fallo del lr empata (§7.37) y una red 3D (X3D-M) no se acercó a SNB_tv3 (§7.31): pesa más el preentreno en SoccerNet.
