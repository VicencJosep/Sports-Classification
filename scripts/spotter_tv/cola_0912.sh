#!/usr/bin/env bash
# Cola del 2026-12-09 (visto bueno del usuario: «si las dos GPU están libres y funcionales, ejecuta lo pendiente»). Encadena:
# 1) scripts/spotter_tv/cola_receta.sh     receta de datos, 2.ª semilla, afinado limpio 200MF y anclas 7.30 (~17 h)
# 2) scripts/arquitectura/cola_arq.sh      X3D-M frente al control RegNetY de ImageNet (~13 h; el 06-12 cayó la GPU 0 a mitad)
# 3) scripts/arquitectura/cola_arq2.sh     X3D-M con tallo a 25 fps (~9 h)
# Antes de cada cola comprueba que CUDA responde en las dos GPU (la caída del 06-12 dejó «Unknown Error» hasta reiniciar el host);
# si no responde, para y lo anota. Todo queda en output/spotter_tv/STATUS. Cada cola es reanudable: relanzar este script sigue donde paró.
# Uso (host):  setsid nohup bash scripts/spotter_tv/cola_0912.sh > /dev/null 2>&1 < /dev/null &
# Parar todo:  pkill -f cola_0912.sh; pkill -f cola_receta.sh; pkill -f cola_arq
#              docker exec Sports-Classification bash -c 'pkill -f train_fase1; pkill -f arquitectura.entrenar; pkill -f ball_spotting; pkill -f arquitectura.puntuar'
set -u -o pipefail
cd "$(dirname "$0")/../.."
STATUS=output/spotter_tv/STATUS
st() { echo "$(date '+%F %T') [cola0912] $*" | docker exec -i -w /app Sports-Classification tee -a "$STATUS" >/dev/null; }
cuda_ok() {  # las dos GPU inicializan y multiplican
  timeout 180 docker exec -w /app Sports-Classification python -c "
import torch; assert torch.cuda.device_count() == 2
for i in range(2): (torch.randn(1024, 1024, device=f'cuda:{i}') @ torch.randn(1024, 1024, device=f'cuda:{i}')).sum().item()
print('cuda ok')" >/dev/null 2>&1
}
run() {  # run <etiqueta> <script>
  if ! cuda_ok; then st "CUDA no responde en las dos GPU: no se lanza $1; hace falta reiniciar el host y relanzar cola_0912.sh"; exit 1; fi
  st "INICIO $1 ($2)"; local t0=$SECONDS
  bash "$2"; st "FIN $1 rc=$? en $(( (SECONDS - t0) / 60 )) min"
}
st "cola 0912 lanzada: receta → arquitectura → arquitectura 2"
run receta scripts/spotter_tv/cola_receta.sh
run arquitectura scripts/arquitectura/cola_arq.sh
run arquitectura2 scripts/arquitectura/cola_arq2.sh
st "FIN cola 0912: resultados en output/spotter_tv/eval/ y output/arquitectura/eval/; faltan las fichas 7.32 (receta y anclas) y 7.31 (arquitectura)"
