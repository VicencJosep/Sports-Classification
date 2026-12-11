#!/usr/bin/env bash
# Cola «receta de datos» (visto bueno del usuario el 2026-12-09; ~17 h en las dos GPU). Pregunta: ¿qué proporción de fuentes
# mejora a SNB_tv3 (footpass 0,5 / snbas 0,33 / soccertrack 0,17) y cómo nos situamos frente a los artículos en el test oficial?
# 1) Ocho afinados de 2 épocas (lr 1e-4, 4000 clips/época), uno por GPU, dos a la vez:
#    SNB_tv4a_s0/s1  footpass 0,40 / snbas 0,45 / soccertrack 0,15   (SN-BAS más pesado: recuperar EFL y clases raras)
#    SNB_tv4b_s0/s1  footpass 0,60 / snbas 0,40, sin SoccerTrack      (¿la cámara virtual ayuda o estorba en TV?)
#    SNB_tv4c_s0/s1  footpass 0,40 / snbas 0,30 / soccertrack 0,30   (más SoccerTrack: 183 tiros; SNB_pano1 es el único que ve
#                                                                       tiros en Vandalia, §7.28)
#    SNB_tv3_s1      receta de SNB_tv3 con semilla 1                  (banda de ruido entre semillas; la clase tiro es inestable)
#    SNB_tv4_clean   receta de SNB_tv3 partiendo de SoccerNetBall_test (RegNetY-200MF, solo split train: limpio en Stoke y
#                    Reading) → comparable con el artículo de T-DEED en el test oficial (58,91 publicado / 61,2 medido, §7.3)
#    SNB_tv3_anc     receta de SNB_tv3 con las ANCLAS MEDIDAS en §7.30 (build_labels.py --anchors 7.30 → labels_anc: pase de
#                    FOOTPASS +0,09 y no +0,17, tiro −0,08, SoccerTrack +0,24): ¿cuánto vale corregir la ancla por fuente?
#                    Se compara con SNB_tv3 y SNB_tv3_s1 (misma receta, anclas 7.03): si gana más que el ruido entre semillas, la
#                    receta ganadora se reentrena con estas anclas.
#    Orden: primero semilla y afinado limpio (lo que hace interpretables los demás), luego las tres recetas, y la variante de
#    anclas con la GPU 1 ya puntuando los modelos hechos.
# 2) Puntuar cada modelo en Middlesbrough y FOOTPASS val (y SNB_tv4_clean también en Stoke y Reading) y evaluar en CPU.
# 3) Criterios escritos antes: no-regresión Middlesbrough F1 ≥ 85,5 (producción 87,5 − 2) y FOOTPASS val F1 ≥ 81; después
#    tiro en FOOTPASS val (SNB_tv3: 68) y, para el mejor, tiros_candidatos.py en Vandalia y La Roca (vistos/tenues/ciegos).
#    Dos semillas: una diferencia en tiro menor que la de SNB_tv3_s0/s1 es ruido.
# Reanudable: salta entrenamientos con checkpoint y cachés hechas. Uso (host):
#   setsid nohup bash scripts/spotter_tv/cola_receta.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/spotter_tv/cola_receta; STATUS=output/spotter_tv/STATUS; EV=output/spotter_tv/eval
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [receta] $*" | dxi tee -a "$STATUS" >/dev/null; }
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }
ready() { dx test -s "models/tdeed/$1/checkpoint_best.pt"; }
dx mkdir -p "$D/locks" "$EV"

MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
TEST=("datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Stoke City - Huddersfield Town/720p.mp4"
      "datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Reading - Fulham/720p.mp4")
FOOTPASS=(datasets/SoccerNet/pcbas-2026/videos/game_18.mp4 datasets/SoccerNet/pcbas-2026/videos/game_24.mp4
          datasets/SoccerNet/pcbas-2026/videos/game_47.mp4)

train() {  # train <gpu> <nombre> <fuentes> <mezcla> <semilla> [extra...]
  local g=$1 n=$2 src=$3 mix=$4 seed=$5; shift 5
  ready "$n" && { st "$n ya entrenado"; return 0; }
  st "INICIO $n (GPU $g; fuentes $src; mezcla $mix; semilla $seed; lr 1e-4; 2 épocas; ${LAB:+etiquetas $LAB; }$*)"
  dx bash -c "${LAB:+SPOTTER_TV_LABELS=$LAB }PYTHONPATH=/app python -m scripts.spotter_tv.train_fase1 $n --gpus $g --sources $src --mix $mix --seed $seed \
    --epochs 2 --clips-per-epoch 4000 --batch 4 --workers 6 --lr 1e-4 $* > output/spotter_tv/$n.log 2>&1"
  st "FIN $n rc=$?"
}
score() {  # score <gpu> <modelo> <vídeo>, con candado compartido entre GPU
  local key; has "$2" "$3" && return 0
  key=$(echo "$2|$3" | md5sum | cut -c1-12); dx mkdir "$D/locks/$key" 2>/dev/null || return 0
  st "GPU $1: puntuando $2: $3"
  dx env PYTHONPATH=/app TDEED_BATCH_SIZE=1 CUDA_VISIBLE_DEVICES="$1" python -m core.ball_spotting --source "$3" \
    --model "$2" 2>&1 | dxi tee -a "$D/gpu$1.log" >/dev/null && has "$2" "$3" || st "GPU $1: FALLÓ puntuar $2 $3"
}
evaluar() {  # evaluar <modelo> [test]
  { echo "===== $1  $(date '+%F %T')"; echo "--- EFL val (Middlesbrough)"
    dx python -m scripts.benchmark.eval_bas --model "$1" --split val --metrics at1 tight
    dx python -m scripts.benchmark.eval_prf --model "$1" --dataset efl --split val
    if [ "${2:-}" = test ]; then echo "--- EFL test oficial (Stoke + Reading), mAP@1 comparable con el artículo"
      dx python -m scripts.benchmark.eval_bas --model "$1" --split test --metrics at1 tight
      dx python -m scripts.benchmark.eval_prf --model "$1" --dataset efl --split test; fi
    echo "--- FOOTPASS val, pase alto fundido (mAP@1, tight)"
    dx python -m scripts.benchmark.eval_bas --model "$1" --dataset pcbas --metrics at1 tight --merge-high-pass
    dx python -m scripts.benchmark.eval_prf --model "$1" --dataset pcbas --tag val_merged
    dx python -m scripts.benchmark.eval_prf --model "$1" --dataset pcbas --tag val_merged --cv-games
  } 2>&1 | dxi tee -a "$EV/$1.txt" >/dev/null; st "evaluado $1 -> $EV/$1.txt"
}

# 1) entrenamientos, dos a la vez (uno por GPU); 2) puntuar (lista de trabajos repartida entre las dos GPU por candados)
A="footpass=0.4,snbas=0.45,soccertrack=0.15"; B="footpass=0.6,snbas=0.4"; C="footpass=0.4,snbas=0.3,soccertrack=0.3"
T3="footpass=0.5,snbas=0.33,soccertrack=0.17"; S3="snbas footpass soccertrack"
MODELS=(SNB_tv3_s1 SNB_tv4_clean SNB_tv4a_s0 SNB_tv4a_s1 SNB_tv4b_s0 SNB_tv4b_s1 SNB_tv4c_s0 SNB_tv4c_s1 SNB_tv3_anc)
jobs_gpu() { local g=$1 m v; for m in "${MODELS[@]}"; do ready "$m" || continue
  score "$g" "$m" "$MID"; for v in "${FOOTPASS[@]}"; do score "$g" "$m" "$v"; done; done
  ready SNB_tv4_clean && for v in "${TEST[@]}"; do score "$g" SNB_tv4_clean "$v"; done; }
st "cola receta lanzada: 9 afinados de 2 épocas en parejas (una GPU cada uno) y puntuación de Middlesbrough + FOOTPASS val (+ Stoke y Reading para el limpio)"
train 0 SNB_tv3_s1 "$S3" "$T3" 1 & \
train 1 SNB_tv4_clean "$S3" "$T3" 0 --init /app/models/tdeed/SoccerNetBall_test/checkpoint_best.pt --config SoccerNetBall_challenge1 & wait
train 0 SNB_tv4a_s0 "$S3" "$A" 0 & train 1 SNB_tv4a_s1 "$S3" "$A" 1 & wait
train 0 SNB_tv4b_s0 "snbas footpass" "$B" 0 & train 1 SNB_tv4b_s1 "snbas footpass" "$B" 1 & wait
train 0 SNB_tv4c_s0 "$S3" "$C" 0 & train 1 SNB_tv4c_s1 "$S3" "$C" 1 & wait
( LAB=/app/datasets/spotter_tv/labels_anc; train 0 SNB_tv3_anc "$S3" "$T3" 0 ) & jobs_gpu 1 & wait
jobs_gpu 0 & jobs_gpu 1 & wait
for m in "${MODELS[@]}"; do ready "$m" || continue
  grep -q "===== $m " "$EV/$m.txt" 2>/dev/null && continue
  if [ "$m" = SNB_tv4_clean ]; then evaluar "$m" test; else evaluar "$m"; fi
done
st "FIN cola receta: evaluaciones en $EV/SNB_tv4*.txt, SNB_tv3_s1.txt y SNB_tv3_anc.txt; falta elegir ganador (F1 FOOTPASS con Middlesbrough ≥ 85,5), decidir si las anclas 7.30 entran y medir sus tiros en amateur"
