# Lámina 4 · Decisión final, métrica y resultados

## Qué muestra

La Decisión final y la Salida: cómo pasa cada sistema de «probabilidades por instante» a una lista de eventos, cómo puntúa esa lista la prueba de PCBAS 2026 y qué cifras sacó cada uno en FOOTPASS val. Y qué nos llevamos.

## Cómo leerla

Arriba, cuatro columnas numeradas: PAVE en la franja naranja y NUESTRO en la verde, cada pieza debajo de la suya, con un chip entre ambas (= igual, ≠ distinto, ≈ parecido). La franja azul cuenta cómo se puntúa (5 a 7) y la gris, los resultados (8 y 9). Listas y curvas son ejemplos; las cifras, publicadas o medidas.

## Pieza a pieza

1. **Cuántos modelos.** PAVE entrena cuatro variantes de su Etapa 2 (el DST): A es la base, B más ancha, C con dos capas entre jugadores y D en paralelo. Solas sacan de 56,7 a 57,2 en val, dentro del ruido. Nosotros, un modelo (T-DEED SNB_tv3 más la Etapa 2); las cifras son la media de dos semillas (el mismo entrenamiento con otro azar), no un ensemble.
2. **Cómo se juntan.** PAVE agrupa lo que dicen sus modelos sobre el mismo jugador (equipo y dorsal) y la misma acción a ±12 fotogramas. Su nota es la media por √(n/4): ×1 si votan cuatro, ×0,87 si tres, ×0,71 si dos. Lo que dice uno solo se tira, salvo la entrada (es tan rara que se perdería). Nosotros no votamos: promediamos un modelo donde se pisan sus ventanas de 30,7 s. Su votación, probada con 9 variantes de SNB_tv3, no suma en F1 al mejor umbral (la F1 con el corte que mejor sale): 82,3 → 82,1 en FOOTPASS y 86,3 → 86,9 en Middlesbrough, nuestro partido de TV de prueba. Es ruido: las variantes apenas discrepan.
3. **Cómo se filtra.** Los dos tiran lo que puntúa menos de 0,15: lo fija la prueba. PAVE no retoca las notas (ajuste τ = 0): elegir τ por clase en val les salió peor en challenge, 48,0 frente a 48,6. En el termómetro, el 2/4 pasó la votación pero puntúa menos de 0,15: no cuenta. Nosotros, con un NMS suave de ±12 pasos (±0,96 s), rebajamos los picos vecinos de una misma jugada y queda uno.
4. **Salida.** PAVE entrega fotograma, acción, equipo, dorsal y nota; equipo y dorsal son deducidos: su DST escribe un rol y el informe no lo detalla. Nosotros, instante, acción y nota.
5. **Ventana.** Una predicción acierta si es de la misma acción y cae a ±12 fotogramas (±0,48 s) del evento real. La c llega tarde: fallo.
6. **Quién.** A PAVE se le exige además equipo y dorsal: la b, con el dorsal mal, es acierto para nosotros y fallo para él.
7. **Macro-F1@0,15.** La F1 junta precisión (de lo que dices, cuánto es verdad) y recall (de lo que pasó, cuánto encuentras). «Macro» es la media de las 8 clases: la entrada (26 en val) pesa lo mismo que el pase (3.059).
8. **Barras.** El ensemble de PAVE sube a 60,9 (+4,2 sobre A, +3,7 sobre C). Lo nuestro: SNB_tv3 54,7; con la Etapa 2 sobre sus curvas, 61,3; con nuestro tracking, 61,9 (1 semilla), lo mismo que esa semilla sin posiciones; con posiciones de FOOTPASS sin fuga, 63,0; con fuga, 66,7, rayado porque no vale. Nuestra cifra es una cota superior: lo más que sacaríamos si además acertáramos siempre quién. Puntos huecos: cada semilla. El eje empieza en 40 para que se vean diferencias de 1-2 puntos.
9. **Por clase.** PAVE gana donde decide la posición (banda, conducción, tiro; también pase y centro); nosotros, donde decide el contacto (cabezazo, bloqueo; también la entrada, con solo 26 casos).

## Qué significa para nosotros

- **Leer la jugada sirve, pero solo en FOOTPASS.** La Etapa 2 sobre nuestras curvas suma 6,6 puntos en FOOTPASS; fuera (Middlesbrough, Vandalia, La Roca) queda por debajo de la Etapa 1 sola en F1 al mejor umbral (lámina 3): aprende cómo anota FOOTPASS. Vía cerrada el 19-12.
- **Las posiciones de FOOTPASS esconden la respuesta** (fuga de la etiqueta). Las honestas aportan +1,7; la fuga, 3,7 más. PAVE usa esos mismos datos: parte de su 60,9 viene de ahí y no sabemos cuánto.
- **Nuestro tracking empata** (61,9 con y sin él) y cuesta 4,3-5,5 h por partido. Trackear los 48 partidos de train (≈ 9 días de GPU) sigue sin decidir.
- **En producción sigue la Etapa 1** (T-DEED SNB_tv3). En challenge PAVE sacó 58,9 (1.º de 6); allí no tenemos cifra.
