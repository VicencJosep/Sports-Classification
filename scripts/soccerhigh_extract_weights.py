"""Extrae el ``state_dict`` del resumidor de un checkpoint de Lightning de SoccerHigh sin ejecutar su pickle.

Crea ``models/soccerhigh/soccerhigh_baseline_giant.pt`` (``analytics.highlights.soccerhigh.DEFAULT_CHECKPOINT``) en una
máquina que no lo tenga. El checkpoint publicado está en el repo de GitHub (37 MB, sin LFS):
https://raw.githubusercontent.com/IPCV/SoccerHigh/main/code/weights/Baseline_VideoMAEv2-Giant.ckpt
(sha256 fa2c769b...aa2 el 2026-11-29).

El ``.ckpt`` (zip de torch) referencia clases de Lightning y omegaconf en ``hyper_parameters``; aquí el unpickler solo
resuelve las funciones de torch que reconstruyen tensores y sustituye cualquier otra clase por un objeto inerte, así
que ningún código del fichero llega a ejecutarse. Se guarda solo ``state_dict`` (sin el prefijo del LightningModule)
y se comprueba que carga en ``SoccerHighSummarizer`` con ``strict=True`` (3.058.947 parámetros). Comprobación hecha:
con los rasgos de HF del Clásico, ``scripts/evaluate_soccerhigh.py`` da P 0,384 / R 0,171 / F1 0,236, lo mismo que
``docs/highlights_soccerhigh.md``.

    docker exec -w /app Sports-Classification python -I scripts/soccerhigh_extract_weights.py \\
        models/soccerhigh/descarga/Baseline_VideoMAEv2-Giant.ckpt models/soccerhigh/soccerhigh_baseline_giant.pt
"""

import collections
import pickle
import sys
import zipfile

import torch

TORCH_OK = {
    ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    ("torch._utils", "_rebuild_parameter"): torch._utils._rebuild_parameter,
    ("collections", "OrderedDict"): collections.OrderedDict,
}


class Inerte:
    """Sustituto de cualquier clase ajena: guarda argumentos y estado, no ejecuta nada."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs

    def __setstate__(self, state):
        self.state = state

    def __setitem__(self, key, value):  # SETITEMS sobre dict-likes
        self.__dict__.setdefault("items", {})[key] = value


class Unpickler(pickle.Unpickler):
    def __init__(self, f, zf: zipfile.ZipFile, prefix: str):
        super().__init__(f)
        self.zf, self.prefix, self.ajenas = zf, prefix, set()

    def find_class(self, module, name):
        if (module, name) in TORCH_OK:
            return TORCH_OK[(module, name)]
        if module == "torch" and name.endswith("Storage"):
            return getattr(torch, name)
        self.ajenas.add(f"{module}.{name}")
        return type(name, (Inerte,), {})

    def persistent_load(self, pid):
        _, storage_type, key, _location, _numel = pid
        raw = self.zf.read(f"{self.prefix}/data/{key}")
        untyped = torch.UntypedStorage.from_buffer(raw, dtype=torch.uint8)
        return torch.storage.TypedStorage(wrap_storage=untyped, dtype=storage_type(0).dtype, _internal=True)


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    with zipfile.ZipFile(src) as zf:
        pkl = next(n for n in zf.namelist() if n.endswith("data.pkl"))
        prefix = pkl.rsplit("/", 1)[0]
        with zf.open(pkl) as f:
            up = Unpickler(f, zf, prefix)
            ckpt = up.load()
    sd = ckpt["state_dict"]
    print("clases ajenas sustituidas:", sorted(up.ajenas))
    print("claves:", len(sd), list(sd)[:6])
    prefixes = {k.split(".", 1)[0] for k in sd}
    if len(prefixes) == 1 and prefixes.pop() in ("model", "net", "summarizer"):
        sd = {k.split(".", 1)[1]: v for k, v in sd.items()}
    sd = {k: v.clone().contiguous() for k, v in sd.items()}
    sys.path.insert(0, ".")
    from analytics.highlights.soccerhigh import SoccerHighSummarizer

    model = SoccerHighSummarizer()
    model.load_state_dict(sd, strict=True)
    print("parámetros:", sum(p.numel() for p in model.parameters()))
    torch.save({"state_dict": sd}, dst)
    torch.load(dst, map_location="cpu", weights_only=True)
    print("guardado en", dst)


if __name__ == "__main__":
    main()
