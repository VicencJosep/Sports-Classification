# 12 · Licencias, código, pesos y actividad de lo que las notas proponen reutilizar

Notas de verificación (2026-12-23, 22:45-23:45 UTC). Ángulo: comprobar, leyendo los ficheros y no las etiquetas, con qué
licencia se publica cada repositorio y dataset que las notas 01-09 proponen reutilizar, si hay código y pesos, si el
proyecto sigue vivo, y qué se puede hacer con cada uno hoy (trabajo de fin de grado) y el día que haya producto.

Marcas de evidencia: **[P]** fuente primaria leída en esta sesión (fichero del repositorio, ficha o API pública) ·
**[S]** fuente secundaria o buscador · **[C]** código local (`fichero:línea`) · **[M]** medido ahora en este servidor ·
**[I]** inferencia mía. Las valoraciones de «qué permite la licencia» son **[I]** y no son asesoría jurídica.

Cómo se ha verificado:

- **Licencia**: clon superficial de 71 repositorios (`git clone --depth 1 --filter=blob:none --no-checkout`, sin ejecutar
  nada) y lectura del `LICENSE` y del README en el HEAD de la rama por defecto. Todo lo que dice la columna «Licencia
  leída» es [P] salvo que se indique otra cosa. La etiqueta de GitHub solo se cita cuando no coincide.
- **Actividad**: `pushed_at` de la API de GitHub (una llamada por repositorio, 71 en total; ninguno está archivado)
  [P]. Cuenta los push a cualquier rama, así que puede ser posterior al último commit de la rama por defecto. Donde
  pone «commit» es la fecha de ese último commit, leída del clon.
- **Pesos y datasets**: README de cada repositorio, API pública de Hugging Face, Zenodo, figshare y PyPI, y el texto del
  NDA de SoccerNet [P].

## 1. Lo más importante

1. **Para investigar no hay nada bloqueado; la única cautela fuerte es BroadTrack.** Su acuerdo (EVS) deja ejecutarlo
   para investigación interna no comercial, pero cualquier derivado pasa a ser propiedad de EVS y no se puede
   redistribuir [P]: no se copia ni se adapta código suyo dentro del nuestro; lo que interese se reimplementa desde el
   artículo [I].
2. **Las seis contradicciones quedan resueltas** (§2): GTA-Link es MIT; PnLCalib es GPL-2.0-or-later (nunca fue
   GPL-3.0); Broadcast2Pitch sí tiene código público, sin licencia; el calibrador de Theiner 2026 no está publicado
   (solo la herramienta de anotación); HAT es `MCG-NJU/HATReID-MOT` (Apache-2.0) y lo de Roboflow es el repositorio
   `roboflow/re-ID`, paquete `reid` (Apache-2.0 el código); SoccerMaster no tiene licencia en GitHub y lleva la
   etiqueta `apache-2.0` en Hugging Face.
3. **Tres correcciones que cambian candidatos de las notas** (§7): `uncertainty-jnr` es **no comercial** (su `LICENSE`
   es CC BY-NC-SA 4.0 aunque el README diga CC BY-SA 4.0); `sports-SUSHI` **no tiene código** (solo un README); y los
   pesos `osnet_x1_0_soccernet` de Roboflow **no tienen licencia declarada**, así que cambiar a ellos no «resuelve la
   falta de licencia» del OSNet actual.
4. **El OSNet «sports» que usamos es, byte a byte, el fichero que distribuye GTA-Link dentro de su repositorio MIT**
   (mismo hash) [M]. La procedencia mejora (ya no depende de Deep-EIoU, sin licencia), pero está entrenado con
   SportsMOT, que es CC BY-NC 4.0 [P]: para producto sigue siendo dudoso [I].
5. **Lo que hoy bloquearía un producto ya está en la cadena, no en lo que proponen las notas** (§5): `ultralytics`
   (AGPL-3.0; de ahí salen el BoT-SORT y el YOLO11x del balón), el código de SoccerMaster (sin licencia), PRTReID
   (Licencia Hipocrática 3.0), PnLCalib (GPL) y T-DEED (GPL-3.0).
6. **Casi todo lo que las notas recomiendan implementar primero es permisivo**: GTA-Link (MIT), HAT (Apache-2.0),
   McByte++ (Apache-2.0), UCMCTrack e IMM-JHSE (MIT), offscreen-impute (MIT), TransNetV2 (MIT), sn-trackeval (MIT),
   el evaluador y los datos de SoccerTrack v2 (MIT y CC BY 4.0), IDSSE (CC BY 4.0), kloppy (BSD-3-Clause), floodlight
   y mplsoccer (MIT) [P].
7. **Los datos de SoccerNet (FOOTPASS incluido) son solo para investigación no comercial y no se redistribuyen** [P].
   Cualquier pieza *aprendida* con ellos (clasificador de afinidad, offsets de rol, ReID reentrenado, umbrales) hereda
   esa duda para producto [I]: conviene apuntar con qué datos se ajusta cada artefacto. Los datos con permiso comercial
   expreso son SoccerTrack v2 e IDSSE (CC BY 4.0) y SkillCorner (MIT).
8. **Dependencias que arrastran licencias peores que la suya**: TrackLab (MIT) instala `ultralytics` (AGPL-3.0);
   CAMELTrack (Apache-2.0) instala TrackLab y un fork de KPR (Hipocrática); sn-gamestate (GPL-3.0) instala PRTReID y
   BPBreID (Hipocrática) [P].

## 2. Contradicciones entre notas, resueltas

| | Pregunta | Respuesta verificada | Evidencia |
|---|---|---|---|
| a | GTA-Link ¿MIT o sin licencia? | **MIT.** `LICENSE` en la raíz («MIT License, Copyright (c) 2024 Jiacheng Sun»), creado el **2024-12-05**; la etiqueta de GitHub coincide. Tenían razón las notas 01, 02 y 04; está desfasado `docs/estado_del_arte/tracking.md:257` | [P] <https://github.com/sjc042/gta-link/blob/main/LICENSE> · historial del fichero: <https://github.com/sjc042/gta-link/commits/main/LICENSE.atom> |
| b | PnLCalib ¿GPL-2.0 o GPL-3.0? | **GPL-2.0-or-later.** La cabecera del `LICENSE` lo dice con su SPDX desde el commit «Clarify licensing: GPL-2.0-or-later code, CC BY 4.0 weights» (2026-10-26); antes era el texto de la GPLv2 a secas (2024-10-23). El «GPL-3.0» sale de `docs/estado_del_arte/tracking.md:258`, no del repositorio. El «or later» permite a quien redistribuye acogerse a la v3. **Nuestra copia local es anterior a la aclaración** (commit `8c87391`, 2026-03-17: texto GPLv2 sin cabecera y README sin sección de licencia) [M] | [P] <https://github.com/mguti97/PnLCalib/blob/main/LICENSE> · <https://github.com/mguti97/PnLCalib#license> |
| c | ¿Hay código público de Broadcast2Pitch? | **Sí:** <https://github.com/yinmayoo185/SoccernetGSR> (README: «Broadcast2Pitch… WACV 2026 Best Paper: Application… official implementation»). **Sin licencia.** Lo confirma SoccerNet en los avisos de terceros de la línea base 2027: «no license file upstream; reused with the authors' permission». Se equivocaban la nota 01 (§ huecos) y la 05 | [P] README del repositorio · <https://github.com/SoccerNet/sn-gsr-2027/blob/main/baselines/THIRD_PARTY_NOTICES.md> |
| d | ¿Código de Theiner et al., CVPRW 2026? | **El calibrador no está publicado.** El artículo solo dice «The source code will be made available to the research community». Lo único publicado es la herramienta de anotación y las anotaciones de MultiSports-Calib: <https://github.com/jtheiner/sportscalib-annotator> (último commit 2026-07-05, **sin fichero de licencia**). La organización MM4SPA tiene 4 repositorios públicos (`tvcalib`, `eigd`, `project`, `.github`) y ninguno es el calibrador; `tvcalib` no recibe cambios desde 2024-04-27 | [P] PDF del artículo · README del anotador · listado de <https://github.com/MM4SPA> y de <https://github.com/jtheiner> · [S] búsqueda web sin resultado |
| e | Nombre y licencia de HAT y del paquete de Roboflow | **HAT**: `MCG-NJU/HATReID-MOT`, **Apache-2.0** en la raíz desde el primer commit (2025-03-15); el README anuncia la aceptación en ECCV 2026. **Roboflow**: repositorio `roboflow/re-ID`, paquete de PyPI **`reid`** (0.1.0, 2026-11-03), **Apache-2.0 el código**; el README dice «The code is released under the Apache 2.0 license» y no dice nada de los pesos | [P] <https://github.com/MCG-NJU/HATReID-MOT/blob/main/LICENSE> · <https://github.com/roboflow/re-ID> · <https://pypi.org/project/reid/> |
| f | SoccerMaster: GitHub frente a Hugging Face | **GitHub: sin licencia** (ni `LICENSE` en la raíz ni la palabra «license» en el README; etiqueta vacía). **Hugging Face (`xleprime/SoccerMaster`): `license: apache-2.0`** en la ficha, que no tiene más texto ni fichero de licencia. Las dos notas tenían razón: la etiqueta Apache cubre lo que el autor subió a HF (los pesos), no el código | [P] <https://github.com/haolinyang-hlyang/SoccerMaster> · <https://huggingface.co/xleprime/SoccerMaster> |

## 3. Repositorios

«Dependencia» = se puede instalar o copiar conservando el aviso de licencia. «Reimplementar» = se lee y se escribe código
propio (las ideas no tienen licencia). «Solo investigar» = se puede ejecutar y medir, no integrar en algo que se entregue.

### 3.1 Asociación de tracklets, tracking y ReID

| Repositorio | Licencia leída en el fichero | Último push | Pesos (dónde y con qué licencia) | Qué se puede hacer |
|---|---|---|---|---|
| [sjc042/gta-link](https://github.com/sjc042/gta-link) | **MIT** (`LICENSE` desde 2024-12-05) | 2025-12-12 | Dentro del repositorio: `reid_checkpoints/sports_model.pth.tar-60` (30,4 MB) y un OSNet de Market-1501; sin mención aparte | **Dependencia.** Ya lo usamos como envoltorio (`scripts/benchmark/gta_link.py:1`) [C] |
| [MCG-NJU/HATReID-MOT](https://github.com/MCG-NJU/HATReID-MOT) | **Apache-2.0** en la raíz. Subproyectos con la suya: `HAT-SORT` MIT (ByteTrack), `fast_reid` Apache-2.0, TrackEval MIT | 2026-07-23 | No hacen falta (no se entrena) | **Dependencia**: copiar el núcleo (`HAT-MASA/transform/lda/lda.py`, 317 líneas; torch, scipy y sklearn) con su cabecera y la licencia, o reimplementarlo |
| [tstanczyk95/McBytePlusPlus](https://github.com/tstanczyk95/McBytePlusPlus) | **Apache-2.0**; terceros dentro: torchreid MIT, EdgeTAM Apache-2.0 | 2026-09-08 | YOLOX de SportsMOT y el mismo `sports_model.pth.tar-60` («originate from GTA-link») | Dependencia posible; nos basta **reimplementar** la memoria de identidad |
| [roboflow/trackers](https://github.com/roboflow/trackers) | **Apache-2.0**; PyPI `trackers` 2.7.1 | 2026-12-22 | — | **Dependencia.** BoT-SORT, ByteTrack, OC-SORT y McByte «clean-room», con compensación de cámara y ReID opcional: sustituto permisivo del BoT-SORT de ultralytics |
| [roboflow/re-ID](https://github.com/roboflow/re-ID) | **Apache-2.0** (código); PyPI `reid` 0.1.0, «Alpha» | 2026-12-22 | Almacenamiento de Roboflow: `osnet_x1_0_soccernet` (10,9 MB, 2026-10-12), `_sportsmot`, etc. **Sin licencia declarada**; entrenados con recortes de SoccerNet y SportsMOT | Código y protocolo de reasociación: **dependencia**. Pesos: solo investigar |
| [roboflow/sports](https://github.com/roboflow/sports) | **MIT** | 2026-12-15 | — | Dependencia (dibujo de radar y utilidades); su ejemplo de fútbol instala `ultralytics` |
| [TrackingLaboratory/tracklab](https://github.com/TrackingLaboratory/tracklab) | **MIT**; PyPI 1.3.24 | 2026-05-01 | — | Dependencia para evaluar. **Instala `ultralytics` (AGPL-3.0) como dependencia fija** (`pyproject.toml`) |
| [TrackingLaboratory/CAMELTrack](https://github.com/TrackingLaboratory/CAMELTrack) | **Apache-2.0** | 2026-11-10 | HF `trackinglaboratory/CAMELTrack`, etiqueta `apache-2.0` | Solo investigar o reimplementar: instala TrackLab y `torchreid` desde un fork de KPR (Hipocrática) |
| [VlSomers/prtreid](https://github.com/VlSomers/prtreid) | **Licencia Hipocrática 3.0** (módulos LAW-MEDIA-MIL-SOC-SV). Ojo: `setup.py` y el paquete instalado dicen «MIT» (heredado de torchreid) [M] | 2025-04-11 | Zenodo 10653453, **CC BY 4.0** | Ya en la cadena. Investigar sí; producto: leer cláusulas con asesoría o sustituir (§6) |
| [hsiangwei0903/Deep-EIoU](https://github.com/hsiangwei0903/Deep-EIoU) | **Sin licencia** (el único `LICENSE` es el MIT de torchreid en `Deep-EIoU/reid/`) | 2024-08-22 | Google Drive, sin licencia | **Solo investigar.** No copiar código. Sus pesos OSNet «sports» están también en GTA-Link |
| [corfyi/UCMCTrack](https://github.com/corfyi/UCMCTrack) | **MIT** (© 2023 Kefu Yi) | 2024-03-26 | — | Dependencia (fórmula de la covarianza proyectada) |
| [Paulkie99/imm-jhse](https://github.com/Paulkie99/imm-jhse) | **MIT** (hereda el `LICENSE` de UCMCTrack) | 2024-11-25 | — | Dependencia (mezcla de Mahalanobis en el suelo con IoU) |
| [tinyvision/SOLIDER-REID](https://github.com/tinyvision/SOLIDER-REID) | **MIT** (© 2021 heshuting555); el preentrenamiento `tinyvision/SOLIDER` es Apache-2.0 | 2023-08-29 | Google Drive (Swin-T/S/B de peatones) | Dependencia y base para reentrenar |
| [mkoshkina/sports-SUSHI](https://github.com/mkoshkina/sports-SUSHI) | **No hay código**: 3 ficheros (README y dos imágenes), «Code: Coming soon». La sección de licencia del README (CC BY-NC 3.0) está comentada | 2025-03-03 | No | Nada que reutilizar: solo el artículo |

### 3.2 Dorsal y reconstrucción del estado del juego (GSR)

| Repositorio | Licencia leída en el fichero | Último push | Pesos (dónde y con qué licencia) | Qué se puede hacer |
|---|---|---|---|---|
| [haolinyang-hlyang/SoccerMaster](https://github.com/haolinyang-hlyang/SoccerMaster) | **Sin licencia.** Dentro lleva `codes/sam2` (Apache-2.0), `codes/tracklab` (MIT), `codes/sn-gamestate` (GPL-3.0 en origen, aquí sin su `LICENSE`) y utilidades de PnLCalib (GPL) | 2026-08-22 | HF `xleprime/SoccerMaster`, etiqueta `apache-2.0`; 7 ficheros de pesos, entre ellos `yolo_v8x6_finetuned.pt` (YOLOv8 de ultralytics). El dataset Soccer Factory está en Dropbox, sin licencia | Ya en la cadena. Investigar: uso de hecho, citando. Producto: **pedir licencia escrita a los autores** |
| [lukaszgrad/uncertainty-jnr](https://github.com/lukaszgrad/uncertainty-jnr) | **`LICENSE` = CC BY-NC-SA 4.0** (añadido el 2025-06-12 con ese nombre). El README y `pyproject.toml` dicen «CC-BY-SA-4.0»: contradicción dentro del propio repositorio | 2025-06-24 | Google Drive (ViT-S y ViT-B entrenados con SoccerNet) | **Solo investigar.** Tratarlo como no comercial hasta que el autor lo aclare |
| [mkoshkina/jersey-number-pipeline](https://github.com/mkoshkina/jersey-number-pipeline) | **CC BY-NC 3.0** (`license.txt` y README) | 2024-10-07 | Google Drive (PARSeq afinado, legibilidad, Centroid-ReID) | **Solo investigar**; la regla de agregación se reimplementa |
| [SoccerNet/sn-gsr-2027](https://github.com/SoccerNet/sn-gsr-2027) | **Sin licencia global.** `baselines/THIRD_PARTY_NOTICES.md` lista cada pieza: YOLOX Apache-2.0; ByteTrack, BoT-SORT y GTA-Link MIT; Deep-EIoU y Broadcast2Pitch «no license file upstream» | 2026-11-25 | 4 checkpoints dentro del dataset de HF con NDA; Qwen3-VL-8B y CLIP del Hub (Apache-2.0 y MIT) | **Solo investigar** y participar en el reto. `sngsr/idatr/` adapta GTA-Link (MIT) pero el resto viene de Broadcast2Pitch |
| [yinmayoo185/SoccernetGSR](https://github.com/yinmayoo185/SoccernetGSR) (Broadcast2Pitch) | **Sin licencia** (el único `LICENSE` es el MIT de `sn-trackeval/`) | 2026-06-02 | Google Drive (`download_properties.py`): YOLOX, OSNet «sports», EfficientNet de campo, CLIP_Jersey, LoRA de LLaMA | **Solo investigar**; reimplementar la calibración si se quiere |
| [SoccerNet/sn-gamestate](https://github.com/SoccerNet/sn-gamestate) | **GPL-3.0** (texto de la v3) | 2026-05-02 | Se descargan solos; el de PRTReID viene de Zenodo (CC BY 4.0) | Banco de pruebas. No enlazarlo en nada que se distribuya. Instala PRTReID y BPBreID (Hipocrática) |
| [SoccerNet/sn-trackeval](https://github.com/SoccerNet/sn-trackeval) | **MIT** (© 2020 Jonathon Luiten); PyPI 0.4.0 | 2025-07-29 | — | **Dependencia** (evaluador GS-HOTA) |
| [AtomScott/SoccerTrack-v2](https://github.com/AtomScott/SoccerTrack-v2) | **MIT** (código) y `LICENSE-DATA` **CC BY 4.0** (datos) | 2026-10-05 | — | **Dependencia** (evaluador de mitad entera y cargadores) |
| [FrontierSport/ltpi-benchmark](https://github.com/FrontierSport/ltpi-benchmark) | **CC BY-NC 4.0** (código); datos «non-commercial research use only» | 2026-06-09 | OneDrive (PRTReID afinado, PARSeq, clasificador de equipo) | **Reimplementar** la idea de inscripción por partido |

### 3.3 Calibración

| Repositorio | Licencia leída en el fichero | Último push | Pesos (dónde y con qué licencia) | Qué se puede hacer |
|---|---|---|---|---|
| [mguti97/PnLCalib](https://github.com/mguti97/PnLCalib) | **GPL-2.0-or-later** (§2 b). Terceros: HRNet (MIT, Microsoft); `sn_calibration/` «for evaluation purposes only» | 2026-10-26 | Releases de GitHub, **CC BY 4.0**: «for any purpose, including commercial use, provided you give attribution… the weights contain no footage and carry no further restrictions» | Ya en la cadena; la clase `SequentialCalib` que propone la nota 05 (`utils/utils_calib_seq.py`) va con la misma GPL. Investigar sí. Producto: los **pesos** valen; el **código** obliga a GPL si se distribuye (§6) |
| [mguti97/No-Bells-Just-Whistles](https://github.com/mguti97/No-Bells-Just-Whistles) | **GPL-2.0-only** («version 2, June 1991», sin «or later») | 2024-10-25 | Releases v1.0.0, sin licencia propia | Solo investigar; al no tener «or later» no se puede combinar con código GPL-3.0 [I] |
| [MM4SPA/tvcalib](https://github.com/MM4SPA/tvcalib) | **MIT** (© 2022 MM4SPA) | 2024-04-27 | `train_59.pt` en la nube de TIB, sin mención aparte | **Dependencia** (pérdida de segmentos) |
| [evs-broadcast/BroadTrack](https://github.com/evs-broadcast/BroadTrack) | **Acuerdo propio de EVS**, sin equivalente estándar: uso «for your own noncommercial internal research purposes»; «all and any such derivatives and modifications will be owned by Licensor»; confidencialidad; prohibido redistribuir; ley belga | 2025-02-17 | No enlaza pesos | Ejecutarlo para medir, sí. **No copiar ni adaptar su código**: se reimplementa desde el artículo |
| Theiner et al. 2026 | Calibrador sin publicar; [jtheiner/sportscalib-annotator](https://github.com/jtheiner/sportscalib-annotator) sin licencia | 2026-07-05 | — | **Reimplementar** desde el artículo (como ya suponía la nota 06) |

### 3.4 Imputación, planos, eventos y estadística

| Repositorio | Licencia leída en el fichero | Último push | Pesos (dónde y con qué licencia) | Qué se puede hacer |
|---|---|---|---|---|
| [nowayfootball/offscreen-impute](https://github.com/nowayfootball/offscreen-impute) | **MIT** (© 2026) | 2026-10-09 | No hay (no entrena). Los datos de Metrica los baja un script: «not redistributed here» | **Dependencia**: portar `impute_bench.py` |
| [gkswns95/midas](https://github.com/gkswns95/midas) | **Sin licencia** (solo el MIT de `set_transformer/`, de terceros) | 2025-06-20 | No publica pesos | **Reimplementar** o pedir permiso |
| [mpenn114/Football-Tracking-Interpolation](https://github.com/mpenn114/Football-Tracking-Interpolation) | **Sin licencia** | 2025-09-16 | No | **Reimplementar** |
| [pientist/soccercpd](https://github.com/hyunsungkim-ds/soccercpd) (hoy redirige a `hyunsungkim-ds/soccercpd`) | **Sin licencia**; el README solo pide citar el artículo | 2023-07-11 (commit) | — | **Reimplementar** (además exige R) |
| [soCzech/TransNetV2](https://github.com/soCzech/TransNetV2) | **MIT** (© 2020 Tomáš Souček) | 2023-12-04 (rama principal: 2021-07-28) | Dentro del repositorio (`inference/transnetv2-weights/`) | **Dependencia**; sin mantenimiento, pero es un modelo cerrado y estable |
| [hyunsungkim-ds/pathcrf](https://github.com/hyunsungkim-ds/pathcrf) (PathCRF, arXiv 2602.12080) | **MPL-2.0** | 2026-06-08 | Dentro del repositorio (`saved/100` a `saved/140`) | **Dependencia** posible: copyleft por fichero (los cambios a sus ficheros se publican; el resto no) |
| [PySport/kloppy](https://github.com/PySport/kloppy) | **BSD-3-Clause**; PyPI 3.19.1 | 2026-12-23 | — | **Dependencia** |
| [floodlight-sports/floodlight](https://github.com/floodlight-sports/floodlight) | **MIT**; PyPI 1.2.0 | 2026-05-04 | — | **Dependencia** |
| [andrewRowlinson/mplsoccer](https://github.com/andrewRowlinson/mplsoccer) | **MIT**; PyPI 1.8.2 | 2026-12-14 | — | **Dependencia** |
| [SkillCorner/opendata](https://github.com/SkillCorner/opendata) | **MIT** (© 2020 SkillCorner), el repositorio contiene los datos | 2026-09-14 | — | Datos y formato de referencia (`is_detected`) |

### 3.5 Otros repositorios citados en las notas (comprobación rápida del `LICENSE`)

Entre paréntesis, el último push según la API [P].

- **Permisivos** [P]: `dvl-tum/SUSHI` MIT (2024-12-22) · `KaiyangZhou/deep-person-reid`, es decir torchreid, MIT
  (2026-01-09) · `baudm/parseq` Apache-2.0 (2024-05-29) · `Spiideo/soccersegcal` MIT (2023-08-03) · `ericsujw/KpSFR`
  MIT (2022-10-10) · `Robotmurlock/TDLP` MIT (2026-05-23) · `colorfulfuture/UniTraj-pytorch` Apache-2.0 (2025-03-17) ·
  `wentaozhu/AutoShot` MIT (2023-04-18) · `JonathonLuiten/TrackEval` MIT (2024-07-03) · `cheind/py-motmetrics` MIT
  (2026-07-17) · `ML-KULeuven/socceraction` MIT (2026-10-18) · `SoccerNet/sn-reid` MIT (2023-07-07) ·
  `JeremieOchin/FOOTPASS` Apache-2.0 (2026-06-17; ver §4).
- **Dependencias de terceros, solo el `LICENSE`** [P]: YOLOX, SAM 2, EdgeTAM, MOTIP, MASA, fast-reid, ViTPose y MMOCR
  Apache-2.0; ByteTrack, BoT-SORT, CLIP, supervision, Cutie, DiffMOT y centroids-reid MIT. RF-DETR es Apache-2.0 en el
  paquete `rfdetr` y en los modelos Nano, Small, Medium y Large; los tamaños Atto, Femto, Pico, XL y 2XL van con otra
  licencia (PML 1.0 de Roboflow), que para uso comercial autoalojado exige contrato.
- **Copyleft** [P]: `gjgjh/PTZ-Calib` GPL-3.0 (2025-10-15) · `arturxe2/T-DEED` GPL-3.0 (2026-01-07) ·
  `ultralytics/ultralytics` AGPL-3.0 (2026-12-23) · `UnravelSports/unravelsports` MPL-2.0 (2026-01-16) ·
  `hyunsungkim-ds/elastic` MPL-2.0 (2026-12-15).
- **Hipocrática 3.0** [P]: `VlSomers/bpbreid` (2025-11-05) y `VlSomers/keypoint_promptable_reidentification`
  (2025-06-12); mismo texto que PRTReID (mismo SHA-256 [M]).
- **Sin fichero de licencia** [P]: `NikolasEnt/soccernet-calibration-sportlight` (2024-12-30), `maomao726/FieldTrack`
  (2024-12-07), `ron941/GTATrack-STC2025` (2026-01-29; embebe ultralytics, AGPL-3.0), `felixykliu/NAOMI` (2019-10-25),
  `lupalab/NRTSI` (2023-06-02), `lulufa390/Pan-tilt-zoom-SLAM` (2020-07-18), `SoccerNet/sn-jersey` (2024-07-02; un solo
  README), `SoccerNet/sn-tracking` (2023-07-07), `spoho-datascience/idsse-data` (2025-04-08) y
  `metrica-sports/sample-data` (2021-04-15); los datos de estos dos últimos, en §4. `Spiideo/sskit` (2026-12-10) no
  tiene `LICENSE` pero su `setup.py` declara `license='MIT'`. `MCG-NJU/SportsMOT` (2023-07-24) declara CC BY-NC 4.0 en
  el README.
- **Sin código**: `colorfulfuture/GC-VRNN` (2024-05-29) solo contiene el README y el PDF suplementario y remite a
  UniTraj [P].

## 4. Datasets y condiciones de uso

| Dataset | Dónde está y cómo se accede | Condiciones leídas | ¿Investigar? | ¿Producto? |
|---|---|---|---|---|
| **FOOTPASS / SN-PCBAS-2026** | HF `SoccerNet/SN-PCBAS-2026`, acceso con aprobación manual y firma de NDA [P] | NDA de SoccerNet (fila siguiente). El README del devkit añade: «Dataset annotations & baselines released under CC BY-NC 4.0. Redistribution of SoccerNet broadcast videos is prohibited under the NDA»; el `LICENSE` del devkit es Apache-2.0 [P] | Sí | **No**: ni los datos ni, con prudencia, lo ajustado con ellos [I] |
| **SoccerNet con NDA** (vídeo de TV, SN-GSR-2027, vídeo bruto de tracking) | HF, organización SoccerNet; «Some datasets containing protected video content are gated» [P] | NDA con KAUST (plantilla): usos permitidos, Anexo A, «Use only for non-commercial research purposes and do not distribute to tiers» (sic); no concede licencia de propiedad intelectual (cl. 8); las obligaciones caducan a los dos años (cl. 10); ley saudí. El formulario exige marcar «research and non-commercial use only», «protected by copyright» y «not to share the dataset». Las reglas del reto 2027 añaden «do not redistribute the video frames or the annotations» [P] | Sí | **No** |
| **SN-GSR-2025** | HF `SoccerNet/SN-GSR-2025`, **abierto** (sin NDA) [P] | Única indicación: etiqueta `gpl-3.0` (una licencia de software puesta a unos datos); la ficha solo trae las instrucciones de descarga. Las reglas del reto 2027 dicen que «older SoccerNet data are not private» [P] | Sí | No recomendable: son fotogramas de TV y la licencia es ambigua [I] |
| **SoccerNet-Jersey** | HF `SoccerNet/SN-Jersey-2023`, abierto, **sin licencia ni ficha** [P] | Ninguna escrita. La nota 03 lo daba por «bajo NDA»: hoy se baja sin NDA | Sí (uso habitual) | No [I] |
| **SoccerNet-Tracking** | HF `SoccerNet/SN-Tracking-2023`, abierto, sin licencia ni ficha; el vídeo bruto (`SoccerNet-Tracking-RAW-Video`) sí va con NDA [P] | Ninguna escrita | Sí | No [I] |
| **SoccerTrack v2** | HF `atomscott/soccertrack-v2` (acceso automático tras aceptar) y Google Drive [P] | **CC BY 4.0**: «for any purpose, even commercially»; recogido con aprobación ética y consentimiento informado; sin nombres [P] | Sí | **Sí**, con atribución |
| **IDSSE / Sportec Open DFL** | figshare 28196177 (2,6 GB, 7 partidos) [P] | **CC BY 4.0**; hay que nombrar a la DFL y citar el artículo [P] | Sí | **Sí**, con atribución |
| **SkillCorner opendata** | GitHub (10 partidos de la A-League 2024/25) [P] | `LICENSE` MIT en el repositorio que contiene los datos; «we kindly ask that you credit SkillCorner» [P] | Sí | Sí, con el aviso MIT [I] |
| **Metrica sample-data** | GitHub (3 partidos; sin cambios desde 2021-04-15) [P] | Sin licencia formal. «Please be responsible with the use of this data. If you use it for anything public, please aknowledge the source» [P] | Sí | Dudoso: pedir permiso [I] |
| **PFF FC, Mundial 2022** | Formulario de PFF (hoy Gradient Sports [S]); espejo HF `OpenSportsLab/PFF` con aprobación manual y etiqueta `gpl-3.0` [P] | La página de PFF solo dice «fill out the form… to gain instant access»; no publica términos [P]. El espejo añade el vídeo de TV | Sí, tras leer lo que se firme | **Sin verificar** |
| **SportsMOT** (afecta a pesos) | GitHub `MCG-NJU/SportsMOT` | **CC BY-NC 4.0** [P]. La tabla de `roboflow/trackers` lo lista como CC BY 4.0: no coincide con el repositorio oficial | Sí | No; por arrastre, dudosos los pesos entrenados con él [I] |

## 5. Lo que ya está en nuestra cadena

| Pieza | Dónde | Licencia | Nota |
|---|---|---|---|
| `ultralytics` 8.4.211: BoT-SORT y YOLO del balón | `core/tracking.py:288` y `:654-656` [C]; `models/yolo11x.pt` | **AGPL-3.0** [M][P]. Ultralytics: «An Enterprise License is required if you want to use Ultralytics YOLO without open-sourcing your entire project» [P] | El bloqueo más serio para un producto. Sustitutos permisivos: `roboflow/trackers` (BoT-SORT, Apache-2.0) y un detector Apache-2.0 como RF-DETR en sus tamaños Nano a Large (§3.5) |
| SoccerMaster (detector, rol y dorsal) | `core/tracking.py:119` [C] | Código **sin licencia**; pesos con etiqueta `apache-2.0` [P] | Nuestro repositorio versiona 3 ficheros de `Soccer_Master/SoccerMaster/` que difieren del original [M]. Los tres llevan la cabecera Apache-2.0 de Deformable DETR; `models/soccer_master.py` contiene además el modelo propio de SoccerMaster, que no tiene licencia: no publicarlo sin permiso de los autores [I] |
| PnLCalib | `models/homography/PnLCalib` en el commit `8c87391` [M]; pesos `SV_kp` y `SV_lines` (`config.py:257-258`) [C] | Código GPL (texto v2; aguas arriba, GPL-2.0-or-later); pesos CC BY 4.0 [P] | Carpeta ignorada por git: no la redistribuimos [M] |
| PRTReID (equipos) | `config.py:228` [C]; paquete `prtreid` 1.3.1 [M] | Código **Hipocrática 3.0**; pesos CC BY 4.0 (Zenodo) [P] | El metadato del paquete dice «MIT»: es un resto de torchreid, manda el `LICENSE` |
| OSNet «sports» (ReID del tracker) | `config.py:63`, `core/osnet.py:39` [C] | Mismo fichero que `reid_checkpoints/sports_model.pth.tar-60` de GTA-Link (MIT): blob `7c19f5a6…`, 30.393.613 bytes en ambos [M] | Entrenado con SportsMOT (CC BY-NC 4.0). El comentario de `core/osnet.py:14-18` («sus repos no tienen licencia») se puede corregir |
| sn-gamestate (copia local; de ahí se cargan pesos) | `Soccer_Master/sn-gamestate`, sin `LICENSE` local [M] | GPL-3.0 en origen [P] | Si se copia alguno de sus módulos a `core/` (voto de dorsal por tracklet, fusión), sigue siendo GPL-3.0: mejor reimplementar la regla [I] |
| T-DEED (eventos) | `docs/hoja_de_ruta.md:207` [C] | GPL-3.0 [P] | Ya anotado en la hoja de ruta |
| torchreid 1.2.4, supervision 0.29.1 | contenedor [M] | MIT | Sin problema |

## 6. Qué es seguro para investigar y qué bloquearía un producto

**Para el TFG (investigación, sin distribuir):**

- Se puede ejecutar, medir y citar todo lo de §3 y §4. Lo no comercial lo permite expresamente; lo que no tiene
  licencia no concede nada, pero ejecutarlo sin redistribuirlo es la práctica habitual y para eso se publica [I].
- Cautela fuerte: **BroadTrack**. Se puede ejecutar para medir, pero no copiar ni adaptar su código dentro del nuestro
  (los derivados serían de EVS, no se pueden redistribuir y hay cláusula de confidencialidad) [P].
- Dos cautelas al publicar la memoria o el repositorio: no subir código ajeno sin licencia (SoccerMaster, Broadcast2Pitch,
  Deep-EIoU, MIDAS, SoccerCPD) ni datos o fotogramas de SoccerNet; y citar cada licencia donde se copie código permisivo.
- `ultralytics` es AGPL-3.0 también al investigar. Mientras el código no se distribuya ni se ofrezca como servicio no
  obliga a nada [I]; si el repositorio se publica, lo coherente es hacerlo bajo AGPL-3.0 (hoy no tiene `LICENSE` en la
  raíz [M]). Ultralytics incluye entre los casos de licencia de pago los «R&D projects that are not fully open-sourced»
  [P]: es la lectura del vendedor, más estricta que el texto de la licencia [I].

**Para un producto**, de más a menos grave [I]:

1. **Sin licencia** (no hay ningún derecho concedido; solo vale pedir permiso o reimplementar): código de SoccerMaster,
   Deep-EIoU, Broadcast2Pitch y las partes de `sn-gsr-2027` que salen de él, MIDAS, Football-Tracking-Interpolation,
   SoccerCPD, el anotador de Theiner, Sportlight, FieldTrack.
2. **No comercial** (no hay arreglo sin el titular): `uncertainty-jnr`, `jersey-number-pipeline`, `ltpi-benchmark`,
   BroadTrack; los datos de SoccerNet, FOOTPASS y SportsMOT, y por prudencia los pesos y ajustes sacados de ellos (OSNet
   «sports», los `osnet_x1_0_*` de Roboflow, los de `uncertainty-jnr`, un clasificador de afinidad entrenado con
   FOOTPASS).
3. **AGPL-3.0** (`ultralytics`): obliga a abrir el proyecto entero o a comprar la licencia Enterprise, también si se
   ofrece como servicio web. Lo arrastran TrackLab, CAMELTrack y el ejemplo de `roboflow/sports`.
4. **GPL** (PnLCalib, NBJW, sn-gamestate, T-DEED, PTZ-Calib): obliga a publicar bajo GPL lo que se **distribuya**
   enlazado con ello. Un servicio que corre en servidores propios no distribuye; una aplicación instalada o una imagen
   entregada a un cliente, sí. Decidirlo con asesoría.
5. **Hipocrática 3.0** (PRTReID, BPBreID, KPR): permite uso comercial, pero condicionado a normas éticas y laborales
   (cl. 3), con deber de diligencia sobre la cadena de suministro (cl. 4) y obligación de distribuir los derivados con la
   misma licencia (cl. 5.2). No es una licencia estándar: revisarla o cambiar de modelo de equipos.
6. **Datos con licencia ambigua**: SN-GSR-2025 (etiqueta GPL-3.0), SoccerNet-Jersey y SoccerNet-Tracking (sin licencia),
   Metrica (sin licencia formal), PFF (sin verificar).
7. **Copyleft por fichero** (MPL-2.0: PathCRF, ELASTIC): usable; solo hay que publicar los cambios a sus ficheros.
8. **Sin restricción práctica** (MIT, BSD, Apache-2.0, CC BY 4.0): GTA-Link, HAT, McByte++, `roboflow/trackers`,
   `reid` (código), `roboflow/sports`, UCMCTrack, IMM-JHSE, SOLIDER-REID, TVCalib, TransNetV2, offscreen-impute,
   sn-trackeval, SoccerTrack v2 (código y datos), IDSSE, SkillCorner, kloppy, floodlight, mplsoccer; y los pesos de
   PnLCalib y de PRTReID (CC BY 4.0).

## 7. Correcciones a las notas 01-09 y a la documentación del repositorio

| Dónde | Decía | Verificado |
|---|---|---|
| Nota 03 (§ candidatos, fila 6 y tabla de código) | `uncertainty-jnr` «CC BY-SA 4.0» | El `LICENSE` es **CC BY-NC-SA 4.0**; el README y `pyproject.toml` dicen CC-BY-SA-4.0. El segundo lector de dorsal queda como herramienta de medida, igual que el de Koshkina |
| Notas 01, 03 y 05 | `sports-SUSHI` «sin licencia», «250 épocas» | No hay código publicado |
| Nota 02 (candidato A4) y resumen | Cambiar a `osnet_x1_0_soccernet` de Roboflow «resuelve la falta de licencia» | Los pesos no tienen licencia declarada y salen de recortes de SoccerNet. Decidir A4 solo por exactitud |
| Notas 01 (§ huecos) y 05 | Broadcast2Pitch «sin código» | Código público sin licencia (§2 c) |
| Nota 03 | SoccerNet-Jersey «datos bajo NDA» | En HF está abierto, sin licencia escrita |
| Nota 03 | FOOTPASS «Apache-2.0 (código); anotaciones CC BY-NC 4.0» | Cierto, y el README pone también los *baselines* (los modelos de referencia) bajo CC BY-NC 4.0 |
| Nota 06 | `sskit` «licencia no comprobada» | Sin `LICENSE`; `setup.py` declara MIT |
| Nota 07 | GC-VRNN «sin licencia» | No hay código en el repositorio |
| Notas 01 y 02 | CAMELTrack y TrackLab como Apache-2.0 y MIT sin más | Sus dependencias instalan KPR (Hipocrática) y `ultralytics` (AGPL-3.0) |
| `docs/estado_del_arte/tracking.md:257` | GTA-Link y su OSNet «sports» «no tienen licencia» | GTA-Link es MIT desde 2024-12-05 y contiene ese fichero |
| `docs/estado_del_arte/tracking.md:258` | «TrackLab/CAMELTrack y PnLCalib son abiertos (MIT / GPL-3.0 según módulo)» | TrackLab MIT, CAMELTrack Apache-2.0, PnLCalib GPL-2.0-or-later (pesos CC BY 4.0); GPL-3.0 es sn-gamestate |
| `docs/comparativa_benchmark.md:115` | El OSNet deportivo solo está en Deep-EIoU y GTATrack, «ambos sin licencia» | También en GTA-Link (MIT), mismo hash |

Confirmado sin cambios [P]: TrackLab MIT; sn-gamestate y PTZ-Calib GPL-3.0; NBJW GPL-2.0; CAMELTrack, McByte++ y HAT
Apache-2.0; PRTReID, BPBreID y KPR Hipocrática 3.0; `jersey-number-pipeline` CC BY-NC 3.0; LTPI CC BY-NC 4.0; BroadTrack
no comercial; SoccerTrack v2 MIT y CC BY 4.0; offscreen-impute MIT; PathCRF MPL-2.0; kloppy BSD-3-Clause; floodlight,
mplsoccer, TransNetV2, UCMCTrack, IMM-JHSE, TVCalib y SOLIDER-REID MIT; MIDAS, SoccerCPD, el código de Penn et al.,
Deep-EIoU y SoccerMaster sin licencia. Las fechas de último push de las notas 01, 03 y 04 coinciden con la API.

## 8. Fuentes

- Repositorios: los de las tablas, leídos en el HEAD de su rama por defecto a 2026-12-23. Clones en
  `/tmp/claude-1000/s/820946171749/scratchpad/inv/repos/` y ficheros de licencia extraídos en
  `/tmp/claude-1000/s/820946171749/scratchpad/inv/lic-out/files/` (temporales).
- API de GitHub, `https://api.github.com/repos/<propietario>/<repositorio>`: `pushed_at`, etiqueta de licencia, `archived`
  (ninguno está archivado).
- Historial de ficheros de licencia: `https://github.com/<propietario>/<repositorio>/commits/<rama>/LICENSE.atom`.
- Hugging Face: <https://huggingface.co/api/datasets?author=SoccerNet> · <https://huggingface.co/datasets/SoccerNet/SN-PCBAS-2026> ·
  <https://huggingface.co/datasets/SoccerNet/SN-GSR-2027> · <https://huggingface.co/datasets/SoccerNet/SN-GSR-2025> ·
  <https://huggingface.co/datasets/atomscott/soccertrack-v2> · <https://huggingface.co/datasets/OpenSportsLab/PFF> ·
  <https://huggingface.co/xleprime/SoccerMaster> · <https://huggingface.co/trackinglaboratory/CAMELTrack>
- NDA de SoccerNet (plantilla de KAUST; es el `license_link` de las fichas de HF, leído exportado como texto):
  <https://docs.google.com/document/d/1Efz8yP-baa8CtcMB7SYIID7Bn5sH7sGTB4-u1YdVRf4/export?format=pdf> · página de datos:
  <https://www.soccer-net.org/data>
- Zenodo: <https://zenodo.org/records/10653453> (pesos de PRTReID) · <https://zenodo.org/records/10604211> (BPBreID).
- figshare: <https://doi.org/10.6084/m9.figshare.28196177> (Sportec Open DFL).
- Pesos de Roboflow: `https://storage.googleapis.com/com-roboflow-marketing/trackers/trackers_reid_finetuned_encoders/reid_soccernet_osnet_x1_0/weights.safetensors`
  (ruta leída en `src/reid/catalog.py`).
- SportsMOT: <https://github.com/MCG-NJU/SportsMOT#license> · Ultralytics: <https://www.ultralytics.com/license> y
  <https://github.com/ultralytics/ultralytics/blob/main/LICENSE>
- Theiner et al., CVPRW 2026: <https://openaccess.thecvf.com/content/CVPR2026W/CVsports/papers/Theiner_Unified_Sports_Field_Registration_with_Lens_Distortion_Modeling_CVPRW_2026_paper.pdf>
- PFF FC: <https://www.blog.fc.pff.com/blog/enhanced-2022-world-cup-dataset> ·
  <https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data>
- RF-DETR (README de la rama `develop`): <https://github.com/roboflow/rf-detr>
- PyPI: <https://pypi.org/project/reid/> · <https://pypi.org/project/trackers/> · <https://pypi.org/project/sn-trackeval/>

## 9. Tabla resumen ordenada por riesgo

| Riesgo | Qué | Motivo | ¿Investigar? | ¿Producto? |
|---|---|---|---|---|
| 1. No tocar el código | BroadTrack | Acuerdo de EVS: derivados propiedad de EVS, confidencialidad, solo investigación interna no comercial | Ejecutar para medir; no adaptar ni redistribuir | No |
| 2. Sin licencia | SoccerMaster (código, **en la cadena**), Deep-EIoU, Broadcast2Pitch, `sn-gsr-2027` (global), MIDAS, Football-Tracking-Interpolation, SoccerCPD, anotador de Theiner, Sportlight, FieldTrack | Ningún derecho concedido | Sí, sin redistribuir | No sin permiso escrito |
| 3. No comercial | `uncertainty-jnr` (CC BY-NC-SA 4.0), `jersey-number-pipeline` (CC BY-NC 3.0), `ltpi-benchmark` (CC BY-NC 4.0); datos de SoccerNet con NDA, FOOTPASS, SN-GSR-2027, SportsMOT; pesos derivados (OSNet «sports», `osnet_x1_0_*` de Roboflow) | Uso comercial excluido por el titular | Sí | No |
| 4. AGPL-3.0 | `ultralytics` (**en la cadena**: BoT-SORT y YOLO11x); la arrastran TrackLab y CAMELTrack | Abrir todo el proyecto o licencia Enterprise, también como servicio | Sí | No sin Enterprise o sustitución |
| 5. GPL | PnLCalib (2.0-or-later, **en la cadena**), NBJW (2.0-only), sn-gamestate, T-DEED y PTZ-Calib (3.0) | Copyleft al distribuir | Sí | Solo como servicio no distribuido, o reimplementar |
| 6. Hipocrática 3.0 | PRTReID (**en la cadena**), BPBreID, KPR | Condiciones éticas y derivados con la misma licencia | Sí | Revisar o sustituir |
| 7. Datos ambiguos | SN-GSR-2025 (etiqueta GPL-3.0), SoccerNet-Jersey y SoccerNet-Tracking (sin licencia), Metrica (sin licencia formal), PFF (sin verificar), pesos de SoccerMaster (etiqueta Apache-2.0, pero entre ellos hay un YOLOv8 afinado y detectores entrenados con SoccerNet [I]) | Licencia ausente o que no encaja con el contenido | Sí | Aclarar antes |
| 8. Copyleft por fichero | PathCRF, ELASTIC (MPL-2.0) | Publicar solo los cambios a sus ficheros | Sí | Sí |
| 9. Permisivo | GTA-Link, HAT, McByte++, `roboflow/trackers`, `reid` (código), `roboflow/sports`, TrackLab (el código propio), UCMCTrack, IMM-JHSE, SOLIDER-REID, TVCalib, TransNetV2, offscreen-impute, sn-trackeval, SoccerTrack v2, IDSSE, SkillCorner, kloppy, floodlight, mplsoccer; pesos de PnLCalib y PRTReID (CC BY 4.0) | MIT, BSD-3-Clause, Apache-2.0, CC BY 4.0 | Sí | Sí, con atribución |

## 10. Sin verificar

- **Términos de PFF FC / Gradient Sports**: se aceptan en un formulario que no he abierto; la ficha del espejo de HF
  devuelve 401 sin sesión.
- **Fichas (README) de los datasets de HF con acceso restringido** (SN-PCBAS-2026, SN-GSR-2027, soccertrack-v2, PFF):
  devuelven 401; solo he leído sus metadatos y el formulario de acceso. El NDA leído es la plantilla; la copia
  personalizada que firma cada solicitante puede diferir.
- **Carpetas de Google Drive y OneDrive con pesos** (Deep-EIoU, Broadcast2Pitch, `uncertainty-jnr`, Koshkina, LTPI,
  SOLIDER-REID): no las he abierto; no sé si los ficheros siguen ahí ni si llevan otra licencia dentro.
- **Que el calibrador de Theiner 2026 no exista en ningún sitio**: solo he mirado los repositorios públicos de MM4SPA y
  de `jtheiner` y una búsqueda web.
- **Código de NOOUGAT, SMP, ARC-SORT, Kalisteo y Constructor.tech**: no lo he buscado; las notas dicen que no hay.
- **Alcance jurídico**: si el MIT de GTA-Link cubre el fichero de pesos, si unos pesos heredan las restricciones de sus
  datos, si un servicio web con GPL obliga a algo, y cómo se aplicaría la Hipocrática. Todo eso es [I].
- **Historial de licencias**: los clones son de profundidad 1. Solo he mirado el historial del `LICENSE` de GTA-Link,
  PnLCalib, HAT, `uncertainty-jnr` y SoccerTrack v2.
- **Licencias de los datos de preentrenamiento** (LUPerson para SOLIDER, MSMT17 y Market-1501 para OSNet) y la de la
  variante FP8 de Qwen3-VL: no consultadas. El archivo de Zenodo de offscreen-impute no respondió (el `LICENSE` del
  repositorio es MIT).
- **SoccerCPD**: la API respondió 301 porque el repositorio se ha mudado a `hyunsungkim-ds/soccercpd`; no repetí la
  llamada y la fecha que doy es la del último commit. De las dependencias de terceros de §3.5 (YOLOX, SAM 2, CLIP…)
  solo he leído el `LICENSE`, no la actividad.
- **Si nuestro repositorio es público**: no lo he mirado; de eso depende que importen ya las cautelas de §6. Tampoco he
  leído el texto de la licencia PML 1.0 de Roboflow, solo lo que dice de ella el README de RF-DETR.
