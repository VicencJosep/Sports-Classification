# Lámina 1 · Vista general: las dos cadenas, una encima de otra

## Qué muestra

Las dos cadenas, PAVE (ganador de PCBAS 2026) arriba y la nuestra (T-DEED SNB_tv3 + estado del juego) abajo, partidas en los mismos cinco pasos. Enseña que siguen la misma idea en dos etapas aunque los dibujos se parezcan poco. Las láminas 2, 3 y 4 detallan la Etapa 1, la Etapa 2 y la decisión final con los resultados.

## Cómo leerla

La fila azul «IDEA» nombra los cinco pasos comunes y dice qué lámina detalla cada uno. Naranja es PAVE y verde NUESTRO; cada pieza de PAVE tiene debajo la nuestra que hace el mismo trabajo y la banda del medio las compara (= igual, ≠ distinto, ≈ parecido). Gris es dato de FOOTPASS: la flecha gris lleva las posiciones a la Etapa 2 (a trazos en lo nuestro: son prestadas). Rojo es fuga o aviso. «No publicado» y «deducido» marcan lo que PAVE no dice. En la escalera, verde oscuro es la Etapa 1 y verde claro lo que añade la Etapa 2.

## Pieza a pieza

1. **Le dan quién es quién.** FOOTPASS trae, en cada fotograma, la posición, la velocidad, el equipo, el dorsal y el puesto de los 22 jugadores. PAVE no detecta ni sigue a nadie: lo recibe hecho. Nosotros las tomamos prestadas solo para medir.
2. **Mira jugador a jugador.** La Etapa 1 de PAVE (TAAD) ve unos 2 s del fotograma entero con una red 3D (X3D-L) y recorta de ese resumen (no de la imagen) la zona de cada jugador según su caja: eso es el RoI-Align. Los 2 s y la resolución son del baseline: PAVE no los publica. Sale una tabla de 9 puntuaciones (las 8 acciones y «nada») por jugador y fotograma, que ya llevan nombre.
3. **Mira la imagen entera.** T-DEED SNB_tv3 ve 8 s de vídeo a 796×448 y los mezcla en el tiempo con su «U». Sale una curva por acción para todo el campo (31: las 13 de SN-BAS y las 18 de SoccerNet-v2). Sabe qué pasa y cuándo, no quién.
4. **La Etapa 2 es la misma idea.** En las dos, un transformer mira unos 30 s (en PAVE, dato del baseline) con todos los jugadores y cada uno consulta a los demás (las líneas son esa «atención»). PAVE usa 26 asientos fijos, uno por puesto, y escribe (fotograma, acción, rol); de ahí saldrían equipo y dorsal (deducido). El nuestro usa los 22 más una ficha «campo», suma las 31 curvas y da 9 probabilidades por instante, sin jugador.
5. **Cuatro votan; nosotros, uno.** PAVE entrena cuatro versiones de su Etapa 2 y se queda con lo que repiten al menos dos (la entrada pasa con uno). Nosotros usamos un modelo, con NMS suave (rebaja el pico vecino) y umbral 0,15. Su votación, probada con nuestros modelos, no suma (§7.33).
6. **No es la misma prueba.** La nota es la Macro-F1: junta aciertos y falsas alarmas en un número de 0 a 100, con el mismo peso para cada acción, sea rara o frecuente. Cuenta lo que puntúa 0,15 o más y cae a ±12 fotogramas. PAVE solo acierta si da con la acción, el equipo y el dorsal; nosotros, solo con la acción, que es más fácil. Val es optimista para los dos: ambos eligen ajustes mirándolo. En challenge PAVE saca 58,9; ahí no tenemos cifra.
7. **La fuga de la etiqueta.** Las posiciones de quien no sale en cámara están interpoladas y, justo en la acción, dibujan un quiebro que delata la respuesta. La escalera lo separa: 54,7 con la Etapa 1 sola; +6,6 al leer las curvas (61,3: media de dos «semillas», entrenamientos iguales con distinto azar); +1,7 con posiciones sin fuga (63,0, al borde del ruido: dos semillas ya difieren 1,0-1,3); y +3,7 que solo da la fuga (66,7, tachado). Con nuestro tracking, 61,9 con una semilla: empata. Parte del 60,9 de PAVE sale de esos mismos datos; no sabemos cuánto.

## Qué significa para nosotros

- Ya tenemos el esqueleto de PAVE. Nos falta el «quién», que FOOTPASS da hecho y que en nuestros partidos habría que sacar del vídeo.
- La Etapa 2 sube la nota en FOOTPASS, pero no viaja: en Middlesbrough, Vandalia y La Roca la F1 al mejor umbral baja. Aprende cómo anota FOOTPASS. Vía cerrada el 19-12; en producción solo va la Etapa 1.
- Nuestro tracking empata. Trackear los 48 partidos de entrenamiento sigue pendiente de decidir (lámina 4).
