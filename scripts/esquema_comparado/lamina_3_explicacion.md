# Lámina 3 · Leer la jugada: el estado del juego

## Qué muestra

La Etapa 2 · leer la jugada (estado del juego) de las dos cadenas: tras ver la acción en la Etapa 1, relee unos 30 segundos de partido sabiendo dónde está cada jugador. Arriba, el DST de PAVE; abajo, nuestro «estado del juego» sobre T-DEED SNB_tv3. El recuadro rojo cuenta lo que aprendimos de las posiciones de FOOTPASS.

## Cómo leerla

Las dos franjas tienen las mismas cuatro columnas: qué entra, atención entre jugadores, a lo largo del tiempo y qué sale. Entre ellas, un chip por columna: = si hacen lo mismo, ≠ si no.

Cada franja tiene dos carriles: arriba, las posiciones van a la atención entre jugadores; abajo, lo que vio la Etapa 1 va directo a la suma. Las cajas grises tachadas son piezas que PAVE tiene y nosotros no. «(?)» marca lo que el informe de PAVE no publica o no define. Las cotas en letra de máquina son tamaños: capas (repeticiones), d (números por ficha) y cabezas (atenciones en paralelo). Tablas, trayectoria y mapas de calor son ejemplos dibujados.

## Pieza a pieza

1. **Atención.** Cada jugador consulta a los demás y decide a quién hacer caso (las líneas más gruesas). PAVE usa 1 capa, d_p 64 y 4 cabezas, solo con los 5 números de estado; nosotros, 2 capas, d_p 64 y 4 cabezas sobre 9 rasgos y el rol. Luego PAVE sigue en el tiempo a cada jugador por separado; nosotros no.
2. **Hueco de rol.** PAVE ordena la entrada en 26 asientos fijos, 13 puestos por equipo; siempre quedan 4 vacíos. Cada asiento lleva 14 números por fotograma: 5 de estado y 9 logits TAAD, las puntuaciones brutas que su Etapa 1 da a ese jugador. Son 364 por fotograma durante 750 fotogramas, 30 s (del baseline; PAVE no lo dice). Por eso la salida puede decir de quién es la acción.
3. **Ficha «campo».** Nosotros no usamos asientos: entran los 22 jugadores, con el rol como un rasgo más, y una ficha extra que no es ningún jugador. Esa ficha escucha a todos y, con la media de los jugadores, resume el instante en 192 números. Las 31 curvas de SNB_tv3 (con su logaritmo, 62 números) pasan también a 192 y se suman.
4. **Autorregresivo.** El decodificador de PAVE (6 capas, d 512, como el codificador) escribe la respuesta tupla a tupla: (fotograma, acción, rol). Cada tupla escrita vuelve a entrar. Del rol salen equipo y dorsal (deducido: el informe no lo explica).
5. **Clasificación densa.** Nuestro transformer temporal (4 capas, d 192, 8 cabezas; 1,96 M de parámetros el modelo entero) no escribe nada: en cada uno de los 384 pasos (30,7 s) da 9 probabilidades, fondo y 8 acciones. Sabe qué y cuándo, no quién.
6. **Imputación.** FOOTPASS da la posición de los 22 aunque no salgan en la imagen: a los que no se ven los rellena con su algoritmo. En los tramos sin nadie con caja (repeticiones, primeros planos) esas posiciones son trayectorias inventadas, casi rectas.
7. **Fuga de la etiqueta.** Esas trayectorias doblan justo en los eventos: allí la aceleración máxima es 5 veces la de un instante al azar, y la posición inventada del ejecutor cae justo donde se anotó el evento en el 74-79 % de los eventos que nadie ve. El modelo aprende «codo = evento»: lee la respuesta escondida en los datos, no el juego.

## Qué significa para nosotros

- Con las posiciones de FOOTPASS la Etapa 2 llega a 66,7 en val, cifra tachada: de los 5,4 puntos que suman las posiciones, unos 3,7 son fuga. Sin ella queda en 63,0, +1,7 sobre el control (el mismo modelo sin posiciones, 61,3), al borde del ruido entre semillas (1,0-1,3). Con nuestro tracking, 61,9 con una sola semilla: empata. Es Macro-F1@0,15 solo de la clase; PAVE exige además equipo y dorsal: es otra prueba.
- El modelo lee velocidades, no metros: sin velocidades se hunde a 10,1 / 6,2 (métrica interna). Le basta con trayectorias suaves.
- La Etapa 2 no viaja fuera de FOOTPASS: aun con solo curvas, la F1 al mejor umbral baja en Middlesbrough (86,3 → 84,7-85,2), Vandalia (72,2 → 56-64) y La Roca (65,9 → 45-56): en la tarjeta, del punto gris (Etapa 1 sola) a la barra roja. Vía cerrada el 19-12; en producción solo va la Etapa 1.
- PAVE usa estas mismas posiciones en su DST: parte de su 60,9 en val viene de ahí, y no sabemos cuánto.
