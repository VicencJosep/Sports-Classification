# El dorsal como ancla y la plantilla como cierre: respaldado en clips, sin medir a partido entero

**Resumen ejecutivo.** A diciembre de 2026 nadie ha publicado, con su método, una medida de identidad persistente de
jugadores en un partido entero de la señal de televisión con verdad anotada a mano. Lo más cercano son LTPI (un
partido de 101 min de cámara táctica, con las identidades anotadas a mano) y la clasificación del reto SoccerNet 2027
(una mitad de cámara principal, 82,6-85,8 de GS-HOTA, sin métodos publicados). Lo que sí está medido apunta en una
dirección coherente: **enlazar tracklets solo por apariencia pierde con la duración; los sistemas que mejor sostienen
la identidad en clips la anclan en el dorsal y el equipo y la cierran con restricciones de mundo cerrado (a longitud
de partido eso no está medido en televisión); en calibración, seguir la cámara en el tiempo da cobertura completa y
parámetros estables, pero la exactitud por fotograma la deciden el modelo de lente y el detector de marcas; y fuera
de cámara el error lo manda la duración del hueco: la mejor línea base causal sin entrenar se queda en 15,6-16,9 m
pasados diez segundos, y el mejor método aprendido, con los dos extremos observados y datos limpios, en 2,6 m con
huecos de 17 s.** Casi todo lo aprovechable se itera en CPU si la pasada de GPU vuelca lo que hoy calcula y tira;
un prototipo local ya lo ha comprobado en un plano (nota 14). El plan que ordena esto en el tiempo está en
`docs/identidad/plan.md`.

## Cómo leer este informe

Separa tres niveles. «Medido» es una cifra publicada, con su tabla o sección, o medida en este repositorio (§7.NN de
`docs/comparativa_benchmark.md`). «Afirmación» es lo que un artículo o un fabricante dice sin medirlo. *Inferencia* es
una deducción de quienes prepararon las notas o del autor del informe. «Sin verificar» marca lo visto solo en un
buscador o en una fuente secundaria. El detalle, con todas las fuentes, está en las quince notas de
`docs/investigacion/research_notes/Estado del arte identidad persistente y posiciones/`; cada sección cita la suya.

*Nota de método.* Se preparó en tres pasadas. La primera, nueve notas en paralelo por tema (asociación global, ReID,
dorsales, reconstrucción del estado del juego, calibración temporal, cámaras amateur, imputación, datasets y métricas,
y estadísticas por jugador). La segunda cerró sus huecos: un barrido en serie de arXiv de 2025 y 2026 (48 consultas,
1.332 artículos únicos; recupera 67 de los 72 identificadores de esos años que ya citaban las notas), la lectura del
código del kit del reto SoccerNet 2027 y de la clasificación de Codabench, la comprobación de la licencia de cada
repositorio y conjunto de datos en su propio fichero `LICENSE`, la lectura y ejecución en CPU del código local de
calibración y de identidad, la semántica de FOOTPASS reconstruida desde su devkit público, y un crítico de completitud
que buscó fuera de arXiv (patentes, grafo de citas, hubs de modelos). La tercera contrastó cada afirmación de este
informe con su fuente: cuatro verificadores independientes encontraron 88 puntos que corregir, 21 de ellos
importantes; casi todos eran atribuciones demasiado amplias o condiciones omitidas, no cifras mal copiadas, y están
aplicados. Las afirmaciones de ausencia («no se ha encontrado») descansan en búsquedas acotadas: el barrido es solo de
arXiv y solo de título y resumen. Los enlaces van a las fuentes primarias.

## Enlazar solo por apariencia se degrada con la duración; la única medida a mitad entera es de panorámica fija

La única medida de reconstrucción del estado del juego a longitud de mitad publicada con su método es la de
SoccerTrack v2: 20 mitades de 45-49 min de panorámica fija de fútbol universitario, con la verdad del proveedor
(BePro, sin auditar) y una cadena parecida a la nuestra (RF-DETR, BoT-SORT, PRTReID y GTA-Link sobre TrackLab;
nosotros usamos otro detector y otro ReID, y GTA-Link solo lo tenemos medido en clips). El GS-HOTA medio cae de
**31,35 en los primeros 30 s a 12,25 en la mitad entera** (DetA 8,53, AssA 18,24, LocA 82,71), con 123-422 tracklets
por mitad para 22-35 identidades y unas 37 h de GPU por mitad
([SoccerTrack v2, versión 2](https://arxiv.org/html/2508.01802v2)). De esos 19 puntos, unos 8 son de atributos (la
predicción de la mitad entera, recortada a sus primeros 30 s, da 23,21) y los autores avisan de que parte del descenso
es intrínseco a puntuar trayectorias más largas. En los prefijos de una mitad la nota toca techo al minuto (47,59) y
baja de forma monótona hasta 18,09; sin exigir atributos esa mitad puntúa 26,04, y desde ahí la asociación perfecta
la llevaría a 71,6 y la detección perfecta solo a 36,6. Los autores atribuyen la pérdida a identidades reutilizadas a
través de huecos más que a la fragmentación, y avisan de que su línea base se configuró con metraje que incluye
prefijos de una mitad de test. El acierto de dorsal de esa cadena es del 46 % en su mejor mitad: el hundimiento es
propio de ese montaje (jugadores diminutos, dorsal ilegible, enlace solo por apariencia), no una ley.

Es panorámica y no televisión, y el fallo no tiene las mismas proporciones. Nuestra cadena en televisión, medida
todavía sin enlace offline (detector híbrido, BoT-SORT y OSNet), sobre todo fragmenta: tracklets puros al 95 %,
122-153 fragmentos por jugador y mitad y 9-13 cambios de identidad por minuto contra FOOTPASS (§7.44; lo que sí
compartimos con SoccerTrack v2 es que interpolar huecos cose identidades distintas). En los clips de 30 s de
SoccerNet-Tracking el tracker online recupera por apariencia el 4,2 % de las reentradas y GTA-Link offline el 44 %
(§7.10); a longitud de mitad ese enlace no está medido en este repositorio. La otra cifra pública a esa longitud es
la clasificación del reto SoccerNet 2027: 82,6-85,8 de GS-HOTA (GS-AssA 85-87) en una mitad de cámara principal de
televisión, sin método publicado (véase más abajo). Si esos equipos sostienen una mitad sin el dorsal como ancla, la
lectura de esta sección cambia para televisión.

Una causa está medida, aunque solo dentro de clips de 30 s: con un ReID afinado en fútbol, el acierto al emparejar al
mismo jugador baja del 99,1 % a un fotograma al 79,1 % a 50 y al **62,2 % a 300 fotogramas** (12 s); sin afinar, al
33,0 % ([SportsSUSHI](https://arxiv.org/html/2502.21242), tabla 3). A minutos de separación nadie lo ha medido.
GTA-Link, el conector por apariencia para el que el repositorio tiene un envoltorio
(`scripts/benchmark/gta_link.py`; el código que envuelve no está en esta máquina, nota 14), suma +3,8 HOTA y +6,7
IDF1 en SportsMOT con detecciones YOLOX y +3,7 HOTA en SoccerNet con cajas de oráculo, siempre en clips de 30-60 s
([GTA-Link](https://arxiv.org/html/2411.08216)); sobre McByte++ gana +4,5 HOTA con cajas de oráculo y +3,3 con YOLOX,
en splits distintos ([McByte++](https://arxiv.org/html/2608.15688)), y con nuestras cajas medimos +1,9 HOTA (§7.10):
con detecciones propias la ganancia conserva el signo y encoge. En televisión hay además una dificultad que la
panorámica no tiene: con solo una parte de los 22 en plano (6-11 con caja por fotograma en FOOTPASS, §7.44; 9-12
visibles de media según su artículo) la exclusión temporal («dos tracklets simultáneos no son el mismo jugador»)
descarta pocas parejas, así que un clustering por umbral tiene poco que lo frene (*inferencia* de la nota 01).

Fuera del fútbol el cuadro es parecido y hay ya una medida en vídeo largo con cortes. PHALP++ sigue personas en dos
episodios editados de 20 min de una comedia de televisión, con cientos de cortes de plano: 48,9 de IDF1 estricto
frente a 13,4 como mucho de los seguidores de extremo a extremo y 30,8 de SAM 3 con el prompt de la verdad; SAM 3 con
un solo prompt inicial es casi perfecto el primer minuto y después varios de sus objetos convergen sobre las mismas
personas. Su ablación dice qué sostiene la identidad: sin la pista fuerte (la cara) el IDF1 baja de 77,8 a 45,9, y
aun con ella a 20 min se pierde la mitad ([PHALP++](https://arxiv.org/abs/2612.04681), diciembre de 2026; el artículo
no enlaza código). El diseño es el que aquí se propone con la cara en el lugar del dorsal: una pista fuerte y escasa
como ancla, la apariencia del cuerpo sola únicamente en condiciones restringidas, pistas «dormidas» en el corte de
plano en vez de muertas, una memoria por identidad que no se actualiza con asociaciones dudosas, y un modelo
aprendido que solo puede vetar o reordenar lo que la regla admite. En baloncesto de televisión con cortes (MuPNIT,
vídeos de hasta 5 min) una galería por identidad sube la AssA de 14,4 a solo 22,1, y el enlace offline de GTA-Link
llega a 30,6 y gana por 7 puntos de HOTA al enlace online con galería (48,7 frente a 41,5)
([GIF](https://github.com/Wojak27/GIF), WACV 2026). El barrido en serie de arXiv de 2025-2026 (nota 10) no encontró
ningún otro resultado de identidad a duración de parte: los seguidores nuevos contrastados (MOTIP2, SAMIDARE,
LiAM-SAM) suben entre 1 y 5 puntos de HOTA en clips de SportsMOT y no cambian nada.

## En clips, los sistemas que funcionan anclan en dorsal y equipo y cierran con restricciones

En los clips de 30 s de SoccerNet-GSR la línea base está en 22 de GS-HOTA y los mejores en 61-64. Las ablaciones de
Broadcast2Pitch ordenan así sus piezas: el reconocedor de atributos (18,11 → 60,13 al cambiar solo ese bloque; un VLM
encima suma 1,35 más), la calibración (+10,3) y el refinado de tracklets (+3,0); el detector afinado, que en la línea
base es el módulo que más resta (35,28 con todo lo demás de oráculo), no lo aísla ningún sistema puntero
([Broadcast2Pitch](https://openaccess.thecvf.com/content/WACV2026/papers/Oo_Broadcast2Pitch_Game_State_Reconstruction_from_Unconstrained_Soccer_Videos_WACV_2026_paper.pdf)).

Los punteros con método publicado cosen los tracklets offline usando los atributos como restricción, pero no con la
misma receta. La de Constructor.tech (primero en 2024 con GS-AssA 82,23 frente a 55,69 de la línea base) es la más
completa: partir los tracklets donde el voto de dorsal o de equipo se contradice, fusionar primero los de igual equipo
y dorsal exigiendo que no se solapen en el tiempo y que el desplazamiento sea recorrible, fusionar el resto por ReID
bajo las mismas restricciones, y solo entonces interpolar ([Constructor.tech](https://arxiv.org/html/2504.06357); su
único dato del efecto es cualitativo: «una reducción del 90 % en el número de tracklets»). Broadcast2Pitch (primero
en 2025) parte por incoherencia de los atributos y hace una sola fusión por ReID que veta los pares cuya identidad
predicha (dorsal, color o rol) no coincide; lianyou (tercero, GS-AssA 85,33) agrega los rasgos del tracklet con un
transformer y Playbox & MIXI (cuarto, GS-AssA 84,36) usa GTA-Link, solo por apariencia
([informe de SoccerNet 2025](https://arxiv.org/html/2508.19182)). En clips de 30 s las cuatro variantes quedan entre
79,6 y 85,3 de GS-AssA: a esa duración la evidencia no distingue entre recetas. Ninguno publica umbrales de
plausibilidad física ni ablaciones de la fusión por dorsal frente a la de ReID. Los vetos sí tienen cifra suelta: en
Kalisteo, con cajas de oráculo, quitar el veto de «teletransporte» cuesta 0,85 de HOTA
([Kalisteo](https://www.mdpi.com/1424-8220/23/18/7938)), y un veto por color de equipo en el enlace (rechazar, no
repuntuar) suma +2,2 de HOTA y +4,0 de AssA en clips de SoccerNet-Tracking, con el aviso de que funciona en
oclusiones de 1-3 s y falla por encima
([fusión por pistas, Journal of Imaging 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13705825/)).

La evidencia publicada más directa de que el orden importa es SMP, aunque no es una ablación: su variante del
conector de GTA, que antepone un nivel «mismo dorsal + mismo equipo» a la apariencia, añade vetos de solape y
prescinde del divisor de tracklets, gana el doble que el GTA original en SportsMOT (Deep-EIoU 78,9 / 70,7 / 81,3 de
HOTA / AssA / IDF1 pasa a 86,7 / 83,6 / 93,3 en val; el GTA original ganaba +3,8 / +6,9 / +6,7 en test), sin que el
artículo aísle cuánto aporta el nivel de dorsal ([SMP](https://arxiv.org/html/2606.13033), preprint de un solo autor,
sin código localizado). La parte de segmentación con SAM 3 de ese sistema aporta solo +1,5-1,8.

Dos piezas de «mundo cerrado» tienen cifra y la tercera es una formulación. La máscara de plantilla: multiplicar las
probabilidades de dorsal del tracklet por los dorsales que existen en el equipo suma +4,9 puntos de identificación en
hockey, y falla cuando el equipo está mal clasificado ([Vats et al.](https://ar5iv.labs.arxiv.org/html/2110.03090)).
La asignación a una plantilla cerrada: un clasificador de K identidades (los jugadores de un equipo) sobre rasgos ReID
congelados, entrenado con unos 3,5 tracklets anotados a mano por jugador, da un IDF1 medio del 75 % en tres clips de
40 s de rugby a siete con cámara móvil; en la comparación con seguidores genéricos su tabla 1 da un 81 % de media,
+26 puntos sobre ByteTrack. En el partido entero (2 × 7 min, evaluado solo en 32 fotogramas muestreados y con unos
seis tracklets anotados por jugador) no hay IDF1: acierta detección e identidad en el 53,6 % de las cajas (67,9 % en
las grandes) afinando el ReID, y en el 32,7-34,5 % con el ReID congelado
([Maglo et al. 2022](https://arxiv.org/html/2204.04049)). Y la formulación exacta existe desde 2014, aunque sin cifra
en tabla: flujo multi-mercancía con un grupo por identidad y un tope de identidades por equipo, que en baloncesto
multicámara aprovecha dorsales leídos una vez cada varios cientos de fotogramas (en su secuencia de fútbol los
dorsales no se leían) ([Ben Shitrit et al.](https://www.fleuret.org/papers/benshitrit-et-al-tpami2013.pdf);
resultados solo en gráficas). La cadena comercial que generó FOOTPASS hace lo mismo: emparejamiento en varias pasadas
con equipo, dorsales reconocidos, la lista de dorsales del partido, color por zonas del cuerpo, rasgos profundos y
priors de posición y rol ([FOOTPASS](https://arxiv.org/html/2511.16183)). Una patente de un proveedor describe la
misma arquitectura por etapas para señal de televisión, con un detalle aprovechable: la galería de apariencia de cada
pista se forma con recortes de espalda, que es cuando se lee el dorsal
([Stats LLC, US 12,288,342 B2](https://patents.google.com/patent/US12288342B2/en); su reivindicación principal cubre
el enlace de dos pistas por similitud con umbral, lo que es un riesgo de producto en Estados Unidos, no de
investigación).

Hay un contraejemplo que acota la receta. En LTPI, un partido de 101 min con cámara táctica única y cajas de
24,9 × 54,2 px, el dorsal solo cubre el 15,1 % de los fragmentos y ponerlo como primera etapa no mejora (0,709 de
CSIS con dorsal, alineación y apariencia frente a 0,716 sin el dorsal: un dorsal mal leído pisa una coincidencia
visual correcta). Lo que funciona allí es inscribir a cada jugador con sus primeros 60 s etiquetados y afinar el ReID
con ellos (CSIS de 0,531 a 0,704, cobertura del 26,7 % al 82,5 %, con un 20,8 % de identificaciones erróneas; con
30 s etiquetados, 0,652, y con 120 s, 0,712)
([LTPI](https://openaccess.thecvf.com/content/CVPR2026W/CVsports/papers/Dusov_LTPI_A_Benchmark_for_Long-term_Player_Identification_from_Single-Camera_Football_CVPRW_2026_paper.pdf)).
De su tabla 3 se deduce (*inferencia* del crítico de completitud) que el lector de dorsal acierta en torno al 51 % de
lo que asigna y que la alineación lo sube al 82 %, y que la rama visual supervisada se queda en un 75-78 % de
precisión: ni con inscripción humana se llega allí al 95 %. Además sus fragmentos son los de la verdad (44,7 s de
media), no los de un tracker.

*Inferencia*: LTPI no contradice lo anterior, lo condiciona al tamaño del jugador en píxeles. En televisión los
jugadores miden en torno a 100 px de alto (mediana de 102 px, y entre 64 y 151 px del percentil 10 al 90, en 24 clips
públicos de SN-GSR a 1080p; medido para este informe), casi el doble que en panorámica o cámara táctica (55 px), y
el dorsal se lee a ratos; en panorámica o cámara táctica casi nunca, y entonces el ancla tiene que venir de una
inscripción (pase de lista, alineación, etiquetas humanas). La lección de diseño es que el dorsal vote con su
confianza calibrada y no mande solo.

Aprender la fusión de señales en vez de fijarla con reglas gana con las mismas señales (CAMELTrack: 75,8 → 79,4 de
HOTA en SportsMOT val, [artículo](https://arxiv.org/html/2505.01257)). Y un modelo aprendido aprovecha señales nuevas:
en SportsSUSHI, con cajas de la verdad y clips de 30 s, añadir la posición en el campo como rasgo de arista sube AssA
de 79,36 a 84,25 y el dorsal a 85,35 ([SportsSUSHI](https://arxiv.org/html/2502.21242)). La búsqueda de la nota 01 no
encontró ningún clasificador sencillo de pares «mismo / distinto jugador» con árboles sobre rasgos de tracklet: parece
un hueco, y es barato de probar con FOOTPASS.

Dos antecedentes fuera de arXiv completan el cuadro. El trabajo previo sobre identidad entre clips de televisión
disjuntos usaba la formación del equipo y se quedaba en un 58,4 % de acierto combinado de rol e identidad por
tracklet ([Soomro, Khokhar y Shah, ICCVW 2015](https://www.cv-foundation.org/openaccess/content_iccv_2015_workshops/w21/papers/Soomro_Tracking_When_the_ICCV_2015_paper.pdf)):
la formación sola no basta. Y en un estudio con comentaristas expertos, el 84,5 % de las identificaciones correctas
se apoyó en algo más que el plano general ([GameSight](https://arxiv.org/html/2604.00057)): los planos medios y
cortos, que una cadena de tracking aparta, son donde el dorsal se lee mejor, y pueden servir para inducir la
plantilla aunque no para la cinemática (*inferencia*).

## El dorsal se ve poco: hay que agregarlo con rechazo

Solo el 12,35 % de las imágenes de SoccerNet-Jersey pasan el filtro automático de fotogramas con dorsal legible de
[Balaji et al.](https://ar5iv.labs.arxiv.org/html/2309.06285) (253.350 de 2.052.306; no es una visibilidad anotada, y
con un detector a umbral bajo sobre televisión propietaria Grad da en torno al 30 %), y eso con tracklets de verdad
de unos 19 s; con tracklets de 5-7 s como los nuestros la cobertura por tracklet no la da ninguna fuente y **es lo
primero que hay que medir**. Entre los métodos publicados con código, el acierto por tracklet en el test de ese
dataset está en 86-88 % (los tres primeros del reto de 2023 dieron entre 88,08 y 92,85 % en el split de reto, sin
código y no comparable): 87,45 % con detector de legibilidad, recorte del torso por pose, PARSeq afinado y agregación
([Koshkina y Elder](https://arxiv.org/html/2405.13896v1); código CC BY-NC 3.0 y pesos en Google Drive, sin licencia
aparte) y 86,37 % con un lector de una etapa con incertidumbre de Dirichlet y pesos públicos
([Grad](https://github.com/lukaszgrad/uncertainty-jnr); su `LICENSE` es CC BY-NC-SA 4.0 aunque el README diga CC
BY-SA). Los dos sirven como herramienta de medida, no para un producto. La agregación vale unos 2 puntos, más de lo
que separa a esos dos lectores (afinar el lector al dominio vale 7: de 80,51 a 87,45): voto ponderado por confianza,
umbral sobre la confianza acumulada para declarar «sin dorsal» y sesgo hacia las lecturas de dos dígitos ganan 2,2
puntos a la suma de log-verosimilitudes, y la confusión dominante es leer un dorsal de dos dígitos como uno (48 %
frente a un 7 % en sentido contrario en su matriz de confusión).

SoccerMaster, nuestro detector, lee el dorsal como una clasificación de 101 clases en la propia cabeza de detección:
80,0 % de exactitud por detección con la clase «ilegible» dominando (codificadores genéricos congelados llegan a
75,6-78,8 % en esa misma métrica, así que la cifra no dice nada de la precisión de una lectura no nula), entrenada
con pseudoetiquetas de Qwen2.5-VL y con las etiquetas manuales de SoccerNet-GSR; al portero y al árbitro la tarea les
fija el dorsal nulo, y los autores admiten en su apéndice lecturas de dorsal incorrectas y porteros clasificados como
jugadores ([SoccerMaster](https://arxiv.org/html/2512.11016v1)). Hoy el repositorio guarda solo el `argmax`, sin
confianza. En el único fichero local disponible (un clip amateur de 2 min) el 4,2 % de las detecciones lleva dorsal,
90 de 1.088 tracklets tienen alguno y 56 de esos 90 tienen más de un número distinto.

La lectura del código local (nota 14) precisa qué es esa salida y cambia cómo hay que usarla:

- La cabeza está entrenada con pérdida focal sigmoide, no con softmax: la probabilidad correcta es la sigmoide por
  clase, conjunta con «es una persona». La clase 100 significa «dorsal no legible en este fotograma», no «persona sin
  dorsal».
- Las sigmoides salen bajas: en un plano de televisión de 2,4 s, cuando gana un número su sigmoide vale 0,20-0,48 (y
  su softmax 0,07-0,23). Un umbral de confianza de 0,5 tiraría todas las lecturas; hay que calibrar una temperatura
  por cabeza con datos de desarrollo.
- Hay una cabeza holística (101 clases) y dos de dígitos (decena y unidad) que el código nunca combina. En ese plano
  discrepan en el 40 % de las lecturas con número, casi siempre en la decena (9 frente a 19): la misma confusión que
  Koshkina y Elder describen. Sirven de veto, de evidencia parcial (una unidad clara apoya a todos los dorsales de la
  plantilla que acaban en ese dígito) o mezcladas.
- Hay tres veces más lecturas «blandas» (un número por encima de 0,05 aunque gane el nulo) que «duras». Sin verdad no
  se sabe si son señal; solo se puede decidir si se guardan los logits.
- Todos los logits de atributos son una función lineal exacta de un vector de 256 dimensiones por detección que el
  modelo ya devuelve. Guardarlo permite regenerar los logits y entrenar en CPU una cabeza de dorsal nueva con las
  etiquetas de los partidos de desarrollo: un segundo lector de coste cero.

Los módulos de voto y fusión de SoccerFactory que el repositorio tiene vendorizados no se pueden reutilizar: no se
importan con el Python y el pandas del contenedor, el voto con filtro falla al ejecutarse, ninguno comprueba equipo,
rol, distancia ni duración del hueco, la fusión por dorsal es todo o nada por número, y su origen es GPL-3.0. Lo
aprovechable son las reglas, que caben en unas decenas de líneas propias (nota 14).

La verificación del dorsal por tracklet con un modelo de visión y lenguaje es lo que la línea base del reto de 2027
pone en lugar del LLaMA-3.2-Vision con que Broadcast2Pitch ganó en 2025 (otro equipo de ese año ya usaba Qwen2-VL):
por cada track muestrea hasta 96 recortes por bisección, pregunta a Qwen3-VL-8B dorsal y color con la orden expresa de
contestar «no visible» ante la duda, y para en cuanto un par (dorsal, color) reúne tres votos; si no hay acuerdo se
queda el par más votado aunque tenga un solo voto, y su nota no está publicada (código leído en
[sn-gsr-2027](https://github.com/SoccerNet/sn-gsr-2027), nota 11). Aplicada a nuestros tracklets serían hasta 290.000
consultas por mitad (*inferencia*): solo tiene sentido sobre los dudosos. En vídeo amateur de voleibol con cámara fija
y dígitos de unos 20 px, ocho de nueve configuraciones de lectores comerciales de ese tipo quedan entre 0,463 y 0,585
de exactitud de identidad (la novena, sin razonamiento, en 0,220) y su confianza declarada no distingue aciertos de
fallos; un VLM afinado con esos datos casi nunca se abstiene
([arXiv 2609.28049](https://arxiv.org/html/2609.28049v1)): como indicio, y en otro deporte y a otra escala, sirven
para confirmar, no como lector único. No se ha encontrado ningún banco público de lectura de dorsal con VLM.

## La apariencia sirve si se adapta al partido

Entrenar en el dominio pesa más que la arquitectura: en SN-GSR test (recuperación dentro de clips de 30 s), tres
extractores reentrenados con los mismos datos quedan entre 76,64 y 82,41 mAP y el PRTReID publicado, sin reentrenar,
en 69,96; y en SportsMOT el mismo SOLIDER entrenado solo con baloncesto y voleibol baja de 82,82 mAP en esos deportes
a 55,00 en fútbol ([ContextReID](https://arxiv.org/html/2610.13259v2), tablas 2 y 3). Pero lo más rentable publicado
no entrena ninguna red: HAT ajusta por vídeo un discriminante lineal de Fisher con los tracklets como clases y sube
la AssA de 52,3 a 69,9 en SportsMOT test con un seguidor que solo usa apariencia (de 63,3 a 75,6 sobre OC-SORT con
ReID), con un coste de CPU ([HAT](https://arxiv.org/html/2503.12562), Apache-2.0; sus autores avisan de que la
ganancia en seguidores híbridos, como nuestro BoT-SORT, es más limitada). Afinar la red por clip con la co-ocurrencia
como supervisión, la receta del ganador de SoccerNet-Tracking de 2022 y 2023, da solo +0,45 HOTA en clips de 30 s con
cajas de oráculo, de 96,12 a 96,57 ([Kalisteo](https://www.mdpi.com/1424-8220/23/18/7938), tabla 6): medido en
saturación, no dice cuánto valdría en nuestro régimen. El OSNet «sports» que usa nuestro tracker parte de Market-1501
afinado con 31.279 recortes de SportsMOT; es, byte a byte, el fichero que GTA-Link distribuye bajo licencia MIT,
aunque SportsMOT es CC BY-NC (nota 12). Hay pesos alternativos sin cifras publicadas ni licencia declarada
(`osnet_x1_0_soccernet`, del paquete `reid` de Roboflow): cambiar a ellos se decide solo por exactitud. El token de
consulta de 256 dimensiones de SoccerMaster ya se calcula en cada detección y no se ha evaluado como ReID por
distancia; el propio artículo lo usa con un decodificador de identidad aprendido y queda en 53,9 de AssA frente a
58,6 de YOLOv8 con PRTReID en SoccerNet-Tracking test.

Usar el dorsal como anotador automático de un clasificador de identidad por partido —la versión sin humano de Maglo
2022— no se ha encontrado publicado en las búsquedas de las notas 01 y 02: es *inferencia* de esas notas y el
experimento con mejor relación entre coste y novedad.

## En calibración lo temporal da cobertura y estabilidad; la exactitud la deciden el modelo de lente y la red

BroadTrack sube el JaC@5 de 37,14 (NBJW) a 56,88 y la cobertura de 93,67 % a 100 % en el test de SN-GSR a 1080p (49
clips de 30 s de cámara principal) sin entrenar ninguna red: sigue la cámara con la segmentación de marcas de TVCalib
y solo usa los puntos de NBJW para arrancar y para reiniciar cuando la confianza cae. Su ablación reparte la
ganancia: optimizar desde la cámara del fotograma anterior da 42,09 (los autores escriben que eso apenas mejora a
NBJW), añadir un coeficiente de distorsión radial 54,1 (+12,0), el flujo óptico +1,9 y la restricción de trípode
+0,9. Estima ocho parámetros por fotograma (focal, distorsión, pan, tilt, roll y posición) con el centro atado a un
trípode; con el centro fijo del todo se queda en 50,97 ([BroadTrack](https://arxiv.org/html/2412.01721v1), tablas 1 y
3). Su licencia es de uso interno no comercial: sirve la idea, no el código. Y el mejor JaC@5 publicado en ese test,
69,38, es de un calibrador por fotograma con otra red y sin modelo temporal (Broadcast2Pitch; comparación entre
artículos).

La propia verdad de calibración de SoccerNet-GSR recurre a la cámara de centro fijo donde faltan marcas: los
fotogramas con marcas suficientes se calibraron uno a uno (homografía convertida a cámara, más un coeficiente radial)
y en el resto se fijó la posición de cámara en la mediana 3D de esas cámaras y se estimaron focal, pan y tilt con una
variante del método de dos puntos; los que aún fallaban, con una herramienta industrial
([SoccerNet-GSR](https://arxiv.org/html/2404.11335v1), suplemento A;
[Chen, Zhu y Little](https://ar5iv.labs.arxiv.org/html/1801.09005)). En 2026, Theiner et al. estiman una única
posición de cámara por partido con cinco fotogramas y la mantienen con una penalización suave: 47,8 de JaC@5 en vídeo
sin seguimiento frente a 37,1 de NBJW (evaluado a 1 fotograma por segundo y con los segmentos de NBJW; con segmentos
anotados llega a 67,0: el techo lo pone el detector de marcas)
([Theiner et al.](https://openaccess.thecvf.com/content/CVPR2026W/CVsports/papers/Theiner_Unified_Sports_Field_Registration_with_Lens_Distortion_Modeling_CVPRW_2026_paper.pdf)).
No se ha encontrado un calibrador por fotograma abierto que mejore a PnLCalib tal cual: el de Broadcast2Pitch (97
puntos, 21 canales de líneas en el código, 18 líneas en el artículo, y ajuste con la cónica del círculo central)
tiene el código público sin licencia y los pesos en una carpeta pública de Google Drive enlazada desde su
repositorio, también sin licencia (el kit del reto redistribuye los mismos ficheros tras su acuerdo), y el de Theiner
et al. no está publicado (nota 12). Nadie ha medido PnLCalib en SN-GSR: allí solo está NBJW.

Lo que justifica una pista de cámara en este repositorio no es, por tanto, lo publicado sobre exactitud, sino la
medida propia de cobertura y de fallos gruesos, que JaC@5 no ve: hay homografía en el 69-75 % de los fotogramas y,
con H propagada, la mediana es de 1,1-2,6 m y el p90 de 13-15 m (§7.44). Esas cifras salen de encadenar homografías
libres de 8 grados de libertad desde una sola ancla, sin evidencia del campo dentro del tramo; los sistemas que no
derivan reoptimizan en cada fotograma una cámara física con las marcas del campo como residuo y el centro acotado:
BroadTrack, ocho parámetros con la posición atada a un trípode; Theiner et al., la cámara completa con la posición
regularizada; solo la verdad de SN-GSR se queda en focal, pan y tilt, y únicamente en los fotogramas con pocas marcas
(*inferencia* de la nota 05, coherente con el código). Con el centro y la orientación de la base de la cámara
conocidos (roll ≈ 0) bastan dos correspondencias en vez de cuatro, lo que permitiría recuperar fotogramas con dos o
tres marcas que hoy se descartan (*inferencia*: no está medido cuántos son). La cámara que implica cada H por separado
solo sirve de filtro grueso: en la prueba local, 20 fotogramas seguidos con H buena dan focales de 2.544 a 5.271 px,
una posición con 7-18 m de desviación típica en el plano y un roll entre −3,6° y +3,8°, así que solo delataría
disparates; un filtro fino pide el ajuste con centro compartido (nota 13).

La copia local de PnLCalib trae un calibrador secuencial sin documentar (`SequentialCalib`) que se leyó y se ejecutó
en CPU para este informe: no es un atajo. Tal cual casi no usa el fotograma anterior, deja libre el centro de cámara,
forzado rechaza 8 de 20 fotogramas y cuesta 0,3 s por fotograma. En la misma prueba, un prototipo de 30 líneas con el
centro compartido y solo pan, tilt y focal por fotograma ajusta igual que la cámara libre (RMS mediano de 5,1 px
frente a 5,0), da un pan suave y una focal estable a 0,9 ms por fotograma, y con los 2-3 puntos de más confianza queda
a 0,10-0,24 m de la solución con todos (medido en 20 fotogramas de un plano de 1,5 s de un partido juvenil, sin verdad
de terreno: prueba la estabilidad del ajuste, no su exactitud; el centro compartido salió de ese mismo plano y no es
de fiar, y los 2-3 puntos se tomaron de fotogramas que tenían 10 o más; nota 13). BroadTrack mide que fijar del todo
el centro cuesta 5,9 puntos de JaC@5 y que la distorsión aporta 12: la exactitud de una cámara de tres parámetros sin
distorsión no está medida y esos dos datos van en su contra. Dos hallazgos más de esa lectura: los umbrales de
PnLCalib son un parámetro libre que hoy queda congelado dentro de la pasada de GPU (pasar de 0,3434 / 0,7867 a los
0,1611 / 0,3434 de `sn-gamestate` mueve la H 1,0 m de mediana en esos mismos 20 fotogramas sin que el error de
reproyección lo note; es la diferencia entre dos soluciones, no un error), y las cabezas de campo de SoccerMaster
predicen los mismos 57 puntos y 23 líneas dentro del forward que el tracking ya ejecuta. Los picos crudos de PnLCalib
reproducen la H cacheada bit a bit en CPU a 1,1 ms por fotograma.

La calibración mueve también la nota de asociación, no solo la de posición: con el mismo detector y el mismo tracker
en imagen (las pistas son idénticas), pasar de H por puntos a líneas, círculo y puntos sube GS-HOTA de 48,23 a 58,51
y GS-AssA de 66,91 a 76,72 (Broadcast2Pitch, tabla 4), porque GS-HOTA empareja en metros sobre el campo. Que la
posición mejore el enlace en sí solo lo mide SportsSUSHI, con cajas de oráculo y en clips (AssA de 79,36 a 84,25).
Para usar la posición en el campo como señal de asociación en el tracker no hay receta contrastada: UCMCTrack y
FieldMOT sustituyen el IoU por una distancia en el suelo (UCMCTrack solo supera al IoU cuando modela la covarianza de
la proyección, y con una H fija por secuencia; FieldMOT gana con cambios de cámara en fútbol sintético y queda por
debajo de BoT-SORT con una sola cámara, 0,625 frente a 0,660 de IDF1), e IMM-JHSE mezcla la distancia en el suelo con
el IoU y pierde 0,8 de HOTA sin él (DanceTrack). Ninguna se ha medido en fútbol de televisión; que convenga añadirla
al IoU y no sustituirlo es *inferencia* de la nota 05.

Sobre cortes de plano y repeticiones no se ha localizado ningún detector con código confirmado posterior a AutoShot
(2023): los de 2026 (OmniShotCut, PERSIST, TransVLM) no tienen código verificado ni medida en fútbol. La receta
vigente es TransNetV2 para los cortes (F1 0,89 en 20 partidos de fútbol sin afinar y con dos fotogramas de
tolerancia; 0,71 al fotograma exacto) y clasificar la cámara principal por la estabilidad de la homografía dentro del
plano (F1 0,88) ([Theiner et al. 2022](https://ar5iv.labs.arxiv.org/html/2110.11107)). En SoccerNet-v2 hay un cambio
de cámara cada 9 s y el 13,3 % de los planos son repeticiones; sus etiquetas de cámara (`Labels-cameras.json`, 200
partidos, 13 tipos de cámara) figuran entre los datos del proyecto (`docs/datasets.md`) y servirían de verdad
independiente para una máscara de «directo» si algún partido coincide.

## Fuera de cámara manda la duración del hueco

El antecedente directo es de julio de 2026: una escalera de líneas base causales sin entrenamiento sobre Metrica
(primeras partes de tres partidos) con una cámara simulada que sigue al balón, sin zoom, y que deja ver 14,6-15,0 de
los 22 jugadores. Mantener la última posición, con decaimiento hacia la media de los visibles, da 17,9-19,6 m de error
mediano en los ocultos; anclar al jugador a su posición relativa de rol respecto al centroide del equipo, votado por
los visibles, 9,7-11,6 m. Por duración: **3,3-3,7 m hasta 2 s, 7,2-8,9 m de 2 a 9,6 s y 15,6-16,9 m por encima**, y
entre el 50 y el 57 % de las muestras ocultas llevan más de 9,6 s fuera
([Choi](https://arxiv.org/html/2607.11548v1); código MIT, CPU, dos ficheros de Python). El autor avisa de que en
retransmisión real, con zoom, el reparto de duraciones puede ser otro; no hay errores de identidad ni de homografía:
es una cota de lo alcanzable con posiciones perfectas de los visibles. Los métodos aprendidos bajan a 1-3 m solo con
ventanas de 8-20 s, extremos observados y datos limpios (MIDAS: 1,23 m en Metrica frente a 3,11 m de la interpolación
lineal y 1,92 m de un spline cúbico, y 2,55 m sin velocidades observadas; 2,61 m con 17 s ausentes dentro de ventanas
de 20 s; [MIDAS](https://arxiv.org/html/2408.10878v4)); ninguno de los leídos informa de huecos de más de 20 s ni de
pistas fragmentadas.

Los proveedores comerciales tampoco lo resuelven. En la validación independiente de tres de ellos contra TRACAB (un
partido del Mundial 2022), los dos mejores tienen un RMSE de posición de 0,44-2,23 m cuando el jugador se detecta
(1,07-1,14 m el proveedor 1 en señal de programa) y de **4,6-12,2 m cuando se extrapola**; el tercero, de 2,5-16,2 m y
de 9,8-19,4 m; en señal de programa se detecta el 36-42 % de las muestras y el sesgo de distancia total por jugador
va de −21,8 % a +24,3 % ([Crang et al.](https://arxiv.org/abs/2508.19477)).

FOOTPASS no sirve de verdad para los ocultos: sus posiciones sin caja son la imputación de Footovision (interpolación
con límites de velocidad y aceleración más priors de rol), y en este repositorio ya se midió que esa imputación filtra
la etiqueta de los eventos (§7.42). Posición medida de los 22 solo hay en 20 partidos públicos sin retransmisión real
(Metrica 3, IDSSE 7, SoccerTrack v2 10); la de SoccerTrack v2 es la del sistema del proveedor (BePro), sin auditoría,
cuantizada a 1,05 × 0,68 m y coherente con la calibración solo a 2-3 m, así que no sirve para diferencias de menos de
unos 2 m. Usar la posición imputada como prior para reidentificar al jugador que vuelve a entrar casi no está
publicado (una regla de 3 m / 2 s en Choi y la asignación húngara de Penn et al. sobre un ARMAX, que renuncia a la
identidad individual): es un hueco aprovechable y, por *inferencia* de la nota 07, la forma de que la imputación ayude
a la identidad en vez de depender de ella.

## FOOTPASS es verdad plateada, con cajas interpoladas, y nadie ha medido tracking contra ella

FOOTPASS da, para 54 partidos de televisión, 22 filas por fotograma con identificador de jugador, dorsal, rol,
posición y, solo para los jugadores visibles y aislados, la caja en la imagen. Es el único conjunto que ya tenemos que
permite medir identidad con nombre a partido entero sobre vídeo de retransmisión real, y el único con cajas en la
imagen; por eso es el banco de este trabajo. Existe un segundo sin abrir: PFF FC del Mundial 2022 (64 partidos de
televisión a 720p con tracking automático refinado a mano, dorsal y marca de visible o estimado por jugador; nota
08), que no trae cajas —habría que emparejar por posición en el campo— y cuyos términos de uso no están verificados.

La semántica de sus columnas se reconstruyó desde el devkit público, uniendo dos ficheros de eventos que casan en
79.385 de 79.385 casos; el fichero de datos tácticos no está en la máquina donde se hizo, así que todo sale de los
instantes de evento con caja y queda un guion de un minuto de CPU para confirmarlo en todas las filas (nota 15):

- **`PLAYER_ID` es una persona y vale para el partido entero**: en 1.569 jugadores-partido la relación con (club,
  dorsal) es uno a uno, y los 1.079 identificadores presentes en las dos mitades conservan el dorsal. El club es la
  centena del identificador; `LEFT_TO_RIGHT` es el lado y se invierte en el descanso.
- **El rango es 100-115 y 200-215**: x00-x10 son los once titulares por dorsal ascendente y x11-x15 los suplentes, que
  estrenan identificador al entrar. Hay 13-16 identidades por equipo y partido, y al menos 13 de 51 partidos tienen un
  cambio antes del descanso. Qué ocurre en una expulsión no lo dice ninguna fuente.
- **El portero se identifica por `ROLE_ID == 1`**, no por el identificador x00. El rol es táctico y cambia en el
  tiempo.
- **Las cajas están interpoladas**: los huecos de menos de 50 fotogramas (2 s) se rellenaron, así que una caja
  «visible» puede ser una recta que cruza una melé, y en esta verdad nadie sale y vuelve en menos de 2 s. Solo tienen
  caja los jugadores aislados, dentro del campo y en fotogramas calibrados; no hay árbitros ni balón.
- **No hay columna de repetición**: la marca oficial es «fotograma sin ninguna caja», que incluye primeros planos y
  cualquier fotograma en vivo sin calibrar.
- Va a 25 fps; los eventos caen por igual en fotogramas pares e impares.

Tiene cuatro límites para medir. Lo generó la cadena comercial de Footovision y no hay error publicado (el artículo
solo afirma que el proceso está certificado como EPTS por la FIFA, un estándar que comprueba distancia y velocidad,
no identidad): todo lo que se mida es «acuerdo con FOOTPASS», y diferencias de 1-2 puntos no significan nada sin
auditar una muestra a mano. Su identidad usa la lista de dorsales del partido como dato de entrada, así que un
sistema sin alineación juega con desventaja frente a esa verdad. Sus cajas no son exhaustivas (según un indicador de
§7.42, entre el 35 y el 43 % de los jugadores «sin caja» caen dentro del rectángulo de campo, ampliado 5 m, que
ocupan los que sí la tienen), así que ni la precisión de detección ni DetA ni MOTA significan nada sobre él, y la
identidad dentro de las melés, que es donde se producen los cambios, no se puede medir. Y las posiciones de los no
visibles son una imputación acoplada a los eventos (§7.42). Sus condiciones de uso son de investigación no comercial,
con acuerdo de confidencialidad y sin redistribución. El grafo de citas confirma que nadie ha publicado una evaluación
de tracking o de identidad contra sus datos tácticos: este banco sería el primero y no tendrá cifra externa con la que
compararse.

Para la atribución de eventos sí hay una referencia, sacada para este informe de las predicciones públicas de la
línea base del reto PCBAS en val: de los eventos que acierta en clase e instante, lleva el (lado, dorsal) correcto el
90,0 %, y el 94,7 % si el ejecutor tiene caja, **con la identidad de Footovision como entrada** (nota 15). Ninguno de
los métodos descritos en ese reto lee el dorsal del vídeo ni publica la exactitud de atribución aislada.

La única medida de reconstrucción del estado del juego con etiquetas manuales a longitud de mitad es el reto
SoccerNet 2027 «Long Form Game State Reconstruction» ([repositorio](https://github.com/SoccerNet/sn-gsr-2027),
verificado leyendo su código en la nota 11). La mitad de reto es la secuencia `SNGS-201`: una mitad entera de cámara
principal única (que no tenga cortes ni repeticiones es *inferencia*: el fichero no se ha abierto), de unos 74.000
fotogramas a 1080p según el número de ficheros del zip, con las etiquetas ocultas. El evaluador exige igualdad
estricta de rol, equipo y dorsal; el dorsal solo cuenta para el rol `player` y hay que escribirlo como cadena (con un
entero no empareja nunca, aunque el README diga lo contrario). El servidor admite un envío al día y **diez en
total**, hasta el 26 de abril de 2027. A 24 de diciembre de 2026 hay tres equipos entre 82,6 y 85,8 de GS-HOTA y un
cuarto en 69,9, con 42 inscritos; la línea base no figura y su nota no está publicada. Las reglas admiten datos,
pesos y modelos externos si son públicos bajo licencia abierta, reproducibles y declarados (los sistemas cerrados o
accesibles solo por API no son elegibles; FOOTPASS queda en zona gris), y prohíben la anotación manual, el ajuste
manual por mitad, los metadatos del partido (alineaciones) y los fotogramas de otras mitades. La línea base es
Broadcast2Pitch más la verificación de dorsal con Qwen3-VL y un refinado de tracklets (IDATR) que no tiene límite de
hueco temporal ni restricción espacial efectiva y que nunca fusiona un tracklet sin dorsal con otro que lo tiene;
declara unas 32 h por mitad en una NVIDIA GB10 antes de optimizar.

*Inferencia* sobre si conviene ir: para ganar, no. Con fragmentos puros la asociación de un jugador vale
aproximadamente la suma de los cuadrados de las fracciones de su tiempo en cada fragmento; con 122-153 fragmentos por
jugador y mitad eso son unos pocos puntos, y GS-HOTA quedaría entre 5 y 12, del orden de la única cifra publicada con
método descrito a esa duración (12,25 en la panorámica de SoccerTrack v2, que allí sale por otra vía: DetA 8,53 y
AssA 18,24) y muy lejos de los 69,9-85,8 de la clasificación. Además el dominio no es el nuestro (cámara principal
profesional), las reglas vetan las palancas útiles para un producto (alineación dada, nombre puesto por el usuario) y
allí puntúa dar siempre un dorsal, mientras que un producto necesita abstenerse. Como control externo, sí: es la
única medida de identidad a mitad entera con etiquetas manuales, independiente de Footovision, y castiga exactamente
la fragmentación; cuesta 1-2 h de sesión de código para adaptarlo si el exportador se hace de todos modos, más la firma del acuerdo de
uso no comercial, unos 50 GB de disco y 2-5 h de GPU por pasada (estimaciones de la nota 11), y conviene validarlo
antes en los clips públicos de SN-GSR-2025, porque un error de formato da 0,00 y gasta un envío.

Fuera de eso y de PFF FC, los bancos largos son de otro dominio: SoccerTrack v2 (panorámica fija, 20 mitades, CC BY
4.0), LTPI (cámara táctica, un partido de 101 min, no comercial), MuPNIT (baloncesto, hasta 5 min) y los episodios
de PHALP++.

## La cámara cambia el problema

La disyuntiva es real y sus dos lados tienen cifra. La panorámica fija tiene a los 22 jugadores siempre en cuadro y
una calibración por partido, así que no hay nada que imputar por salida de cuadro, pero el dorsal casi no sirve: caja
mediana de 25 × 55 px y 46 % de acierto de dorsal en la mejor mitad del test de SoccerTrack v2, con el filtro de área
relajado y solo sobre los pares emparejados; en la cámara táctica de LTPI, con cajas del mismo tamaño, el dorsal
cubre el 15 % de los fragmentos. La cámara que sigue el balón es lo contrario: en nuestros dos partidos amateur,
jugadores de 107-200 px de altura y homografía «válida» en el 6-10 % de los fotogramas, más de la mitad de ellas
falsas en uno de los dos (§7.34). Los productos que dan estadística por jugador graban con panorámica fija (Veo,
Spiideo, zone14) y ninguno publica precisión; Veo y Spiideo piden la alineación al usuario y dependen de que el
dorsal se lea (Spiideo admite además vídeo subido de cualquier cámara y, sin dorsales visibles, solo etiqueta eventos
de equipo), y zone14 no explica cómo resuelve la identidad; Veo marca los partidos dudosos con una etiqueta de
«precisión reducida», deja reasignar eventos a mano y recomienda que los jugadores enseñen el dorsal a cámara antes
de cada parte ([Veo](https://support.veo.com/hc/en-us/articles/49272029444241)). De un club con Veo solo se puede
descargar la vista que sigue el balón, no la panorámica
([Veo](https://support.veo.com/hc/en-us/articles/4451733961361)). No existe ningún banco público de calibración en
fútbol amateur con cámara baja o que sigue el balón, ni ningún conjunto grabado con Veo, Pixellot o Hudl. De
identidad, lo único público con equipos amateur es SoccerTrack v2 (diez partidos universitarios en panorámica fija):
nada con cámara que siga el balón.

Dos datos más para la rama amateur. El reglamento solo permite sustituciones de ida y vuelta en fútbol juvenil, de
veteranos, de discapacidad y de base ([IFAB, Regla 3](https://www.theifab.com/laws/latest/the-players/)): allí un
jugador puede salir y volver, y un único intervalo de actividad por dorsal es falso. Y una tesis de máster con cuatro
cámaras calibradas declara un GS-HOTA de 0,844 estable entre 5 y 45 min
([UPC, 2026](https://upcommons.upc.edu/handle/2117/460744); solo se ha leído el resumen del registro): varias cámaras
fijas es la salida estructural, no una mejora del algoritmo.

## Estadísticas por jugador: qué es defendible

*Inferencia* de la nota 09, sin validar en nuestra cadena: en televisión, con homografía de modelo y dorsal
confirmado en el tracklet, serían defendibles las métricas de pico (velocidad punta con filtro, sprints observados
como «al menos N»), la distancia y el ritmo por equipo mientras los jugadores están en plano y los recuentos de
eventos con una categoría «autor sin identificar». En la cámara amateur de hoy, con homografía en el 6-10 % de los
fotogramas (§7.34), solo los recuentos de eventos y los clips por jugador. La única validación publicada de una
métrica de pico es del propio proveedor (SkillCorner: r = 0,96 frente a óptico promediando los tres mejores valores
de cada jugador).

No son defendibles las de volumen por jugador a 90 minutos: en televisión queda sin detectar el 58-64 % de los
jugador-fotograma y casi todo el sesgo de distancia nace ahí (en la parte no detectada de la señal de programa a
720p, −1,5 a −1,7 km por jugador en dos proveedores y +1,8 km en el tercero; a 1080p uno de los dos primeros se queda
en −0,75 km; un solo partido;
[Crang et al.](https://shura.shu.ac.uk/37394/1/Mills-ConcurrentValidityOf%28VoR%29.pdf)). La velocidad desde GSR
monocular tiene, en los clips de 30 s del test de SN-GSR, un RMSE de 1,10 m/s (MAE 0,49) con ventana de 1,64 s, del
orden del ancho de una banda de velocidad (*inferencia* de la nota 09: no separa carrera de alta velocidad de
sprint). El 30 % de trayectorias «más fiables» baja a un MAE de 0,23 m/s, pero ese grupo se elige con una nota que
usa la propia verdad (correlación y error) además de la fracción de fotogramas detectados, así que no equivale a
filtrar por cobertura ([Bou et al.](https://arxiv.org/html/2604.05636)). Los pases y centros se detectan bien incluso
desde tracking de retransmisión con el mejor proveedor (F1 máximo de 0,91-0,93 y media entre proveedores de 0,78-0,81
en señal de programa y cámara 1, frente a 0,93 con tracking óptico; un partido, sin exigir jugador) y los tiros no
(0,24 en el mejor caso de retransmisión y solo 0,48 con óptico, sobre 27 tiros)
([Mills et al.](https://shura.shu.ac.uk/37410/1/Mills-AutomaticEventDetection%28VoR%29.pdf)); en FOOTPASS el 18,5 %
de los eventos no tiene caja del autor. No se ha encontrado ninguna referencia publicada de recuento de pases por
jugador desde televisión.

La práctica de SkillCorner, el proveedor que lo documenta, es entregar todo con bandera de visto o estimado y un
índice de calidad, y filtrar solo los agregados (`is_detected`, índice 0-6, agregados con índice ≥ 3 y más de 60
minutos); pide la alineación como dato de entrada y declara que «alrededor del 97 %» de las identidades que entrega
son correctas, sin método publicado
([SkillCorner open data](https://raw.githubusercontent.com/SkillCorner/opendata/master/README.md)).

## Qué nos sirve

Ordenado por valor frente a coste. «Propio» significa que se reimplementa la idea con numpy, scipy y sklearn, que ya
están en el contenedor; la licencia que se cita es la de la referencia. El coste es tiempo de sesión de código (escribir,
probar y corregir), estimado y sin contar GPU, revisión ni copias de datos.

**Se adopta ya** (CPU tras una pasada de GPU con volcado; sin entrenar redes):

| Qué | Respaldo | Dónde entra | Coste | Licencia |
|---|---|---|---|---|
| Volcar por detección lo que la GPU calcula y tira: logits del dorsal y del rol, vector de 256 de la consulta, ReID del tracker, afín de la compensación de cámara, picos de calibración antes del umbral | Lo piden como condición previa las notas 01 a 06 y la 13; prototipo local: el enganche no cambia la salida y el tracker se repite desde el volcado, sin vídeo ni GPU, con salida idéntica (nota 14, un plano de 2,4 s) | `core/tracking.py`, `core/homography.py` | 1-2 h | Propio |
| Banco de identidad con nombre y por ventanas crecientes (30 s → mitad) | Protocolo de SoccerTrack v2; métricas de cobertura y exactitud con nombre; MOTA no ve la identidad a largo plazo (nota 14) | `scripts/identidad/banco.py` | ≈ 1 h | Propio |
| Partir tracklets donde el dorsal o el equipo se contradicen y fusionar por (equipo, dorsal) con exclusión temporal y veto físico | Constructor.tech (primero en 2024), SMP (+7,8 HOTA en SportsMOT val con niveles de dorsal y equipo antes de la apariencia; el GTA original, +3,8 en test; sin ablación del nivel de dorsal). Todo en clips; LTPI avisa de que el dorsal no debe mandar solo | Capa offline tras BoT-SORT | 1-2 h | Propio (las reglas de SoccerFactory se reescriben: su código es GPL-3.0 y no funciona aquí) |
| Voto de dorsal con rechazo, crédito a los dos dígitos y plantilla cerrada como máscara; sigmoides calibradas y cabezas de dígitos como veto | Koshkina y Elder (+2,2 puntos de la agregación), Vats (+4,9 de la plantilla, en hockey), LTPI (la alineación sube la precisión del dorsal de ≈ 51 % a ≈ 82 %); nota 14 | Capa offline | ≈ 1 h | Propio |
| Clasificador de identidad del partido con el dorsal como anotador | Maglo 2022 (con humano; IDF1 del 75 % en clips de 40 s), HAT (discriminante lineal por vídeo, Apache-2.0); sin humano no se ha encontrado publicado | Capa offline | 1-2 h | Propio |
| Procedencia de cada H, filtro grueso de H disparatadas y resolución desde los picos crudos | Notas 05 y 13 | `core/camera_motion.py`, `core/homography.py` | ≈ 1 h | Propio (PnLCalib sigue siendo GPL) |
| Bandera observado / estimado, contabilidad separada y marca de precisión reducida | SkillCorner, Veo, Crang et al. | Salidas y estadísticas | ≈ 0,5 h | Propio |
| Ancla de rol para los ocultos y banco con cámara simulada | Choi (B4, 2026) | `core/offscreen.py`; IDSSE y Metrica | 2-3 h | MIT; IDSSE CC BY 4.0; Metrica sin licencia formal |
| Evaluador oficial de GS-HOTA con sus opciones (atributos sí o no, espacio de imagen o de campo) | Kit del reto 2027; sobre FOOTPASS solo es interpretable su parte de asociación | Exportador | ≈ 1 h | MIT (`sn-trackeval`) |

**Detrás de una puerta** (se prueba solo si la medida anterior lo pide):

| Qué | Respaldo | Cuándo | Licencia |
|---|---|---|---|
| Pista de cámara: centro compartido por grupo de planos, pan, tilt y focal por fotograma, un coeficiente de distorsión, flujo como odometría y suavizado entre fijaciones | BroadTrack (+19,7 de JaC@5 con su modelo completo, de los que 12 son de la distorsión radial; +13,8 con el centro fijo), Chen 2018, Theiner 2026; prototipo local estable, exactitud sin medir | Si la H propagada sigue con p90 por encima del umbral tras los arreglos baratos; y antes de volver a amateur | Propio (no se copia BroadTrack) |
| Covarianza de la posición proyectada y puerta de Mahalanobis al coser huecos cortos | Fórmula de UCMCTrack; sin cifra en fútbol de TV | Con la pista de cámara | MIT |
| Cabeza de dorsal nueva sobre el vector de 256, ajustada en CPU con los partidos de desarrollo | Nota 14 (los logits son lineales en ese vector); sin medida | Si la cabeza actual no ancla | Propio |
| Segundo lector de dorsal sobre los recortes más legibles, o verificación con VLM por tracklet | Receta del kit 2027 (sin nota publicada); Koshkina y Grad (86,4-87,5 % por tracklet con los pesos públicos) | Si las semillas por dorsal cubren demasiado poco tiempo visible | Qwen3-VL Apache-2.0; Koshkina y Grad, no comerciales |
| Asignación global exacta (flujo por identidad o programa entero) | Ben Shitrit 2014 | Si la asignación voraz deja conflictos | Propio |
| Afinidad de pares aprendida con árboles | CAMELTrack y SportsSUSHI ganan al aprender la fusión; con árboles no se ha encontrado publicado | Con más partidos de desarrollo | Propio |
| ReID afinado por partido con negativos por co-ocurrencia | Kalisteo (+0,45 HOTA en clips de 30 s con cajas de oráculo); con etiquetas en vez de co-ocurrencia, LTPI (0,531 → 0,704 con 60 s etiquetados por jugador) | Si la confusión dominante es entre compañeros | Propio |
| Posición imputada como prior de reentrada | Casi sin precedentes (una regla de 3 m y 2 s en Choi; Penn et al.) | Con identidad y ancla de rol funcionando | Propio |
| Inscripción por partido: pase de lista o unos pocos grupos confirmados a mano (≥ 60 s por jugador) | LTPI, Maglo 2022, Veo | Amateur, equipaciones ilegibles, o si la vía automática no llega al objetivo | Propio |
| Planos medios y cortos como votantes de la plantilla | GameSight (84,5 % de las identificaciones expertas usan algo más que el plano general); sin medida propia | Con la plantilla inducida funcionando | Propio |
| Detector de cortes TransNetV2 | F1 0,89 en fútbol sin afinar, con dos fotogramas de tolerancia | Si la máscara de directo propia no llega | MIT |

**Solo como referencia o como medida**: GTA-Link (MIT) como línea base del conector; el refinado IDATR del kit 2027
(sirven sus vetos por rol, equipo y dorsal distinto; no su falta de límites ni el veto entre un tracklet sin dorsal y
otro con él); BroadTrack (las ideas, no el código); el reto SN-GSR-2027 como control externo; `uncertainty-jnr` y la
cadena de Koshkina como segundo lector de medida; la exactitud de atribución de la línea base de PCBAS (94,7 % con el
ejecutor en plano) como referencia para «quién hizo el pase».

**Descartado por ahora**: SAM 2 o SAM 3 como memoria de identidad a largo plazo (PHALP++ lo mide para SAM 3; SAM 2
se descarta por coste: 2-5 fotogramas por segundo con 30 objetos en una A100); cambiar BoT-SORT por un seguidor de
extremo a extremo (se miden en clips, y en los vídeos de 20 min de PHALP++ no pasan de 13,4 de IDF1); las redes de
grafos de SportsSUSHI y NOOUGAT (sin código publicado, y +1,1 de AssA por el dorsal en clips de 30 s con cajas de
oráculo); `SequentialCalib`; los módulos de voto y fusión de SoccerFactory tal cual; MIDAS y los imputadores por
difusión (sin licencia o sin código, ventanas de 20 s como mucho, datos privados); un VLM como lector único de dorsal
(0,46-0,59 de exactitud en vídeo amateur de voleibol, con una confianza declarada que no informa; sin medida en
fútbol de televisión); la formación del equipo como señal principal de identidad (58,4 % en 2015); reentrenar el
detector para amateur (no hay etiquetas con las que medirlo).

## Lo que no se sabe

- **Cuánto ancla el dorsal de SoccerMaster en televisión con tracklets de 5-7 s.** Ninguna fuente lo da (lo más
  cercano es un «≈ 45 %» de cobertura de dorsal en la cadena de Choi, sin definir) y es lo primero que hay que medir;
  se puede hacer sin GPU sobre las salidas de §7.44, que están solo en el servidor principal y traen el dorsal como
  argmax por detección, sin voto.
- **Ninguna cifra con método descrito de identidad a partido entero en televisión con verdad manual.** Lo más cercano
  son las cuatro notas de la clasificación del reto de 2027 (69,9-85,8 de GS-HOTA en una mitad de cámara principal),
  sin informe de método. La de este trabajo será contra verdad plateada; el reto daría una independiente con diez
  envíos.
- El error de la identidad de FOOTPASS, qué fracción de sus cajas es interpolada, qué hace su fichero en una expulsión
  y si el rol de portero de SoccerMaster falla allí.
- Cómo consiguen 82-86 de GS-HOTA los tres primeros del reto, y la nota de su línea base. Que las etiquetas ocultas
  de la mitad de reto sean manuales se deduce de cómo se anotó SN-GSR; el kit solo dice «anotada de forma continua».
- La exactitud contra verdad de la cámara de tres parámetros con centro compartido: solo está medida su estabilidad,
  en un plano de 1,5 s.
- Si el token de consulta de SoccerMaster vale como ReID por distancia, y cuál de las dos vías de dorsal (holística o
  dígitos) acierta cuando discrepan.
- Nada del prototipo de volcado está comprobado en GPU ni en un partido entero: la igualdad con media precisión, la
  ganancia de saltarse las capas temporales del detector (la mitad del tiempo en CPU) y la repetición exacta del
  tracker más allá de 30 fotogramas.
- La distribución real de la duración de los huecos en televisión y el error de cualquier imputador por encima de
  20 s.
- Si las medidas de tamaño de jugador en 24 clips de SN-GSR (clips de 30 s centrados en acciones) representan un
  partido entero de televisión o los vídeos de FOOTPASS.
- Los tiempos de la cadena en la RTX 4060 Ti y la velocidad de un VLM por recorte.
- El alcance real de las patentes de reidentificación en señal de televisión: solo se ha leído una, sin análisis
  jurídico.
- Sin leer: Hughes et al. (CVIU 2026) sobre imputación, y Jo et al. (CIKM 2025) y la versión TPAMI de GC-VRNN más
  allá del resumen; el texto de la tesis de la UPC. Sin abrir: los términos de uso de PFF FC, el foro del reto en
  Codabench, el contenido real del fichero de la mitad de reto (exige firmar su acuerdo) y las carpetas de pesos de
  Koshkina, Grad y Broadcast2Pitch. Las reglas de sustitución de las competiciones juveniles concretas tampoco se
  han mirado.

## Conclusión

La identidad persistente a partido entero no la resuelve un tracker mejor ni un ReID mejor. En lo medido, la cadena
de SoccerTrack v2, que enlaza por apariencia, pierde el 46 % de su GS-HOTA entre el primer minuto y los diez (47,59 →
25,60) y el 62 % en la mitad entera (18,09); un ReID afinado en fútbol ya falla más de un tercio de los pares a 12 s
(99,1 % → 62,2 %); y en vídeo editado los seguidores sin pista fuerte se quedan en una décima parte de su IDF1 a los
diez minutos (PHALP++). Ninguna de esas medidas aísla la apariencia en un partido de televisión.

Lo que sostiene la identidad en lo medido —clips de 30 s de televisión, rugby y cámara táctica con inscripción
humana, series con caras— es una pista fuerte y escasa que nombra unos pocos tracklets por identidad y un mundo
cerrado (dos equipos, una plantilla, nadie en dos sitios a la vez) que propaga esos nombres al resto y permite
abstenerse. Que el dorsal haga ese papel a partido entero en televisión es la hipótesis de este trabajo
(*inferencia*): nadie lo ha medido, y el único precedente a esa duración (LTPI) dice que con jugadores pequeños el
dorsal no basta y que hace falta inscripción humana. La apariencia entra adaptada al partido y con los tracklets
nombrados como clases; la posición, como veto y como prior allí donde la cámara es fiable. Por eso la cámara importa
a la identidad y no solo al mapa: una cámara física con el centro acotado en lugar de una homografía libre, suavizada
entre fijaciones, y una incertidumbre por muestra que diga cuándo una posición puede vetar un enlace y cuándo no.

Fuera de cámara no hay atajo. Como regla de diseño (*inferencia* a partir de la escalera causal de Choi, medida en
cámara simulada): con la identidad resuelta a los dos lados, un hueco de unos segundos se interpola; hasta unos diez
se estima con el bloque del equipo (7-9 m de error mediano); y más allá solo cabe decir que no se sabe y no sumar esa
distancia.

Nada de esto exige entrenar un modelo ni una GPU más allá de la pasada que ya se hace, siempre que esa pasada guarde
lo que hoy tira. Y casi todo descansa en una cifra que nadie ha publicado para una cadena como esta y que este
repositorio puede medir sin GPU si se copian las salidas de §7.44: cuánto del tiempo visible de un jugador de
televisión cae en tracklets con el dorsal leído.
