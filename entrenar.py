"""
============================================================
PASO 3 - ENTRENAR LA RED (RostroNet) DESDE CERO
============================================================
Entrena la red de red.py para que aprenda a distinguir rostros.

Datos:
  - datos/digiface/   miles de identidades sinteticas (preparar_digiface.py)
  - datos/rostros/    (opcional, --reales) personas reales capturadas con
                      capturar_rostros.py; cada persona es una identidad mas.
                      Las sesiones cuyo nombre empieza con "prueba" NO se usan
                      para entrenar: quedan reservadas para evaluar.

Validacion: se apartan identidades completas que la red nunca ve y se
mide si distingue "misma persona" de "personas distintas" en pares de
fotos (verificacion). Asi se mide lo que importa: reconocer caras nuevas.

Uso:
    python entrenar.py                                  # valores por defecto
    python entrenar.py --reales datos/rostros --epocas 30 --lote 96
    python entrenar.py --continuar resultados/entrenamiento/20261112_2100

Todo queda en resultados/entrenamiento/<fecha>/ :
    registro.csv     perdida y metricas por epoca (curvas del paper)
    parametros.json  configuracion usada
    mejor.pt         pesos con la mejor validacion
    ultimo.pt        para continuar si se corta
y el modelo final se exporta a modelos/rostronet.onnx
============================================================
"""

import os
import csv
import json
import math
import time
import queue
import random
import argparse
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import config as cfg
from comun import caja_red_en_captura
from red import RostroNet, CabezaMargen, contar_parametros

EXT = (".png", ".jpg", ".jpeg")


# ==================== Datos ====================
def listar_digiface(carpeta):
    """{identidad: [rutas]} de la base sintetica."""
    ids = {}
    for d in sorted(os.listdir(carpeta)):
        ruta = os.path.join(carpeta, d)
        if os.path.isdir(ruta):
            fotos = sorted(os.path.join(ruta, f) for f in os.listdir(ruta) if f.lower().endswith(EXT))
            if len(fotos) >= 2:
                ids["digi_" + d] = fotos
    return ids


def listar_reales(carpeta):
    """{persona: [rutas]} de las personas reales, sin las sesiones 'prueba*'."""
    ids = {}
    for persona in sorted(os.listdir(carpeta)):
        rp = os.path.join(carpeta, persona)
        if not os.path.isdir(rp):
            continue
        fotos = []
        for sesion in sorted(os.listdir(rp)):
            rs = os.path.join(rp, sesion)
            if os.path.isdir(rs) and not sesion.lower().startswith("prueba"):
                fotos += sorted(os.path.join(rs, f) for f in os.listdir(rs) if f.lower().endswith(EXT))
        if len(fotos) >= 2:
            ids["real_" + persona] = fotos
    return ids


def leer_imagen(ruta, caja):
    """Imagen RGB de TAM_RED x TAM_RED como arreglo uint8. Las fotos de
    capturar_rostros.py (256 px) se recortan antes al encuadre de la red."""
    img = Image.open(ruta).convert("RGB")
    if img.size[0] == cfg.TAM_RECORTE:
        img = img.crop(caja)
    if img.size != (cfg.TAM_RED, cfg.TAM_RED):
        img = img.resize((cfg.TAM_RED, cfg.TAM_RED), Image.BILINEAR)
    return np.asarray(img, np.uint8)


class Cargador:
    """Entrega lotes (imagenes uint8, etiquetas). Lee los archivos con HILOS dentro de
    este mismo proceso y prepara lotes por adelantado.

    No se usan los procesos de DataLoader: en Windows cada proceso vuelve a cargar
    las librerias de CUDA y agota la memoria virtual (WinError 1455)."""

    def __init__(self, muestras, lote, barajar, hilos, descartar_resto=False):
        self.rutas = [r for r, _ in muestras]
        self.etiquetas = np.array([e for _, e in muestras], np.int64)
        self.lote, self.barajar, self.descartar = lote, barajar, descartar_resto
        self.caja = caja_red_en_captura()
        self.grupo = ThreadPoolExecutor(max(1, hilos))

    def __len__(self):
        n = len(self.rutas)
        return n // self.lote if self.descartar else (n + self.lote - 1) // self.lote

    def __iter__(self):
        n = len(self.rutas)
        orden = np.random.permutation(n) if self.barajar else np.arange(n)
        lotes = [orden[i:i + self.lote] for i in range(0, n, self.lote)]
        if self.descartar and lotes and len(lotes[-1]) < self.lote:
            lotes.pop()
        cola = queue.Queue(maxsize=6)

        def productor():
            try:
                for idx in lotes:
                    imgs = list(self.grupo.map(lambda i: leer_imagen(self.rutas[i], self.caja), idx))
                    cola.put((np.stack(imgs), self.etiquetas[idx]))
                cola.put(None)
            except Exception as e:
                cola.put(e)

        threading.Thread(target=productor, daemon=True).start()
        while True:
            item = cola.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield torch.from_numpy(item[0]), torch.from_numpy(item[1])


def a_red(x):
    """uint8 (N, alto, ancho, 3) -> float (N, 3, alto, ancho) en [-1, 1]."""
    return x.permute(0, 3, 1, 2).float() / 127.5 - 1.0


@torch.no_grad()
def aumentar(x):
    """Aumento de datos, aplicado a todo el lote en la GPU. Cada imagen recibe cambios
    distintos al azar, para que la red no dependa del encuadre, la luz ni la nitidez:
      - recorte y zoom, giro de hasta 8 grados y espejo
      - brillo, contraste, saturacion, tono de la luz y a veces blanco y negro
      - baja resolucion y desenfoque (rostro lejos de la camara)
      - un rectangulo tapado con ruido (lentes, mano, barbijo)"""
    n, t, d = x.shape[0], cfg.TAM_RED, x.device
    x = x.permute(0, 3, 1, 2).float() / 255.0

    def azar(a, b, *forma):
        return torch.empty(*(forma or (n,)), device=d).uniform_(a, b)

    # --- geometria: una sola transformacion afin por imagen
    area, aspecto = azar(0.75, 1.0), torch.exp(azar(math.log(0.9), math.log(1.1)))
    sx, sy = (area * aspecto).sqrt().clamp(max=1.0), (area / aspecto).sqrt().clamp(max=1.0)
    tx, ty = azar(-1, 1) * (1 - sx), azar(-1, 1) * (1 - sy)
    ang = azar(-8, 8) * math.pi / 180
    espejo = torch.where(azar(0, 1) < 0.5, -1.0, 1.0)
    cos, sen = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([cos * sx * espejo, -sen * sy, tx], 1),
                         torch.stack([sen * sx * espejo, cos * sy, ty], 1)], 1)
    rejilla = F.affine_grid(theta, (n, 3, t, t), align_corners=False)
    x = F.grid_sample(x, rejilla, mode="bilinear", padding_mode="border", align_corners=False)

    # --- color
    x = x * azar(0.6, 1.4, n, 1, 1, 1)                                   # brillo
    media = x.mean((1, 2, 3), keepdim=True)
    x = (x - media) * azar(0.6, 1.4, n, 1, 1, 1) + media                  # contraste
    gris = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    sat = azar(0.7, 1.3, n, 1, 1, 1)
    sat = torch.where(azar(0, 1, n, 1, 1, 1) < 0.1, torch.zeros_like(sat), sat)   # 10 % en gris
    x = (x - gris) * sat + gris                                           # saturacion
    x = (x * azar(0.94, 1.06, n, 3, 1, 1)).clamp(0, 1)                    # tono de la luz

    # --- baja resolucion (30 %) y desenfoque (15 %)
    r = azar(0, 1)
    for k, f in enumerate((0.3, 0.45, 0.6)):
        sel = (r >= 0.1 * k) & (r < 0.1 * (k + 1))
        if sel.any():
            chico = F.interpolate(x[sel], size=int(t * f), mode="bilinear", antialias=True)
            x[sel] = F.interpolate(chico, size=t, mode="bilinear")
    sel = azar(0, 1) < 0.15
    if sel.any():
        nucleo = torch.tensor([1.0, 2.0, 1.0], device=d)
        nucleo = (nucleo[:, None] * nucleo[None, :] / 16).expand(3, 1, 3, 3)
        x[sel] = F.conv2d(F.pad(x[sel], (1, 1, 1, 1), mode="replicate"), nucleo, groups=3)

    # --- a [-1, 1] y rectangulo tapado con ruido (20 %)
    x = x * 2 - 1
    area_b, asp_b = azar(0.02, 0.15) * t * t, torch.exp(azar(math.log(0.5), math.log(2.0)))
    alto, ancho = (area_b * asp_b).sqrt().clamp(4, t), (area_b / asp_b).sqrt().clamp(4, t)
    y0, x0 = azar(0, 1) * (t - alto), azar(0, 1) * (t - ancho)
    yy = torch.arange(t, device=d).view(1, t, 1)
    xx = torch.arange(t, device=d).view(1, 1, t)
    tapa = ((yy >= y0.view(n, 1, 1)) & (yy < (y0 + alto).view(n, 1, 1)) &
            (xx >= x0.view(n, 1, 1)) & (xx < (x0 + ancho).view(n, 1, 1)) &
            (azar(0, 1) < 0.2).view(n, 1, 1)).unsqueeze(1)
    return torch.where(tapa, torch.randn_like(x).clamp(-1, 1), x)


# ==================== Validacion ====================
@torch.no_grad()
def vectores(red, muestras, dispositivo, lote, hilos):
    red.eval()
    vs, es = [], []
    for x, e in Cargador(muestras, lote, False, hilos):
        x = a_red(x.to(dispositivo))
        with torch.autocast(dispositivo, enabled=dispositivo == "cuda"):
            v = red(x) + red(torch.flip(x, dims=[3]))      # original + espejo
        vs.append(F.normalize(v.float()).cpu())
        es.append(e)
    return torch.cat(vs), torch.cat(es)


def metricas_verificacion(v, e, pares=100_000, semilla=0):
    """Pares 'misma persona' y 'personas distintas' -> AUC, EER, exactitud, TAR a FAR fija."""
    g = torch.Generator().manual_seed(semilla)
    n = len(e)
    a, b = torch.randint(0, n, (pares * 3,), generator=g), torch.randint(0, n, (pares * 3,), generator=g)
    distinta = e[a] != e[b]
    neg = (v[a[distinta]] * v[b[distinta]]).sum(1)[:pares]
    # pares de la misma persona: se sortean dentro de cada identidad
    orden = torch.argsort(e)
    eo = e[orden]
    _, cuenta = torch.unique_consecutive(eo, return_counts=True)
    inicio = torch.cumsum(cuenta, 0) - cuenta
    ident = torch.randint(0, len(cuenta), (pares,), generator=g)
    i = inicio[ident] + (torch.rand(pares, generator=g) * cuenta[ident]).long()
    j = inicio[ident] + (torch.rand(pares, generator=g) * cuenta[ident]).long()
    ok = i != j
    pos = (v[orden[i[ok]]] * v[orden[j[ok]]]).sum(1)

    pos, neg = pos.numpy(), neg.numpy()
    umbrales = np.linspace(-1, 1, 2001)
    tar = np.array([(pos >= u).mean() for u in umbrales])       # aceptados correctos
    far = np.array([(neg >= u).mean() for u in umbrales])       # aceptados incorrectos
    auc = float(np.sum((far[:-1] - far[1:]) * (tar[:-1] + tar[1:]) / 2))
    k = int(np.argmin(np.abs((1 - tar) - far)))
    exact = (tar + (1 - far)) / 2
    m = int(np.argmax(exact))

    def tar_a(far_obj):
        validos = np.where(far <= far_obj)[0]
        return float(tar[validos[0]]) if len(validos) else 0.0

    return {"auc": auc, "eer": float(((1 - tar[k]) + far[k]) / 2), "exactitud": float(exact[m]),
            "umbral": float(umbrales[m]), "tar_far1": tar_a(1e-2), "tar_far01": tar_a(1e-3),
            "cos_misma": float(pos.mean()), "cos_distinta": float(neg.mean())}


# ==================== Exportar ====================
def exportar_onnx(red, ruta):
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    red = red.cpu().eval()
    ejemplo = torch.zeros(1, 3, cfg.TAM_RED, cfg.TAM_RED)
    args = dict(input_names=["rostro"], output_names=["vector"], opset_version=13,
                dynamic_axes={"rostro": {0: "n"}, "vector": {0: "n"}})
    try:
        torch.onnx.export(red, ejemplo, ruta, dynamo=False, **args)
    except TypeError:                       # versiones de PyTorch sin el argumento 'dynamo'
        torch.onnx.export(red, ejemplo, ruta, **args)
    print(f"Modelo exportado: {ruta}")


# ==================== Entrenamiento ====================
def main():
    ap = argparse.ArgumentParser(description="Entrena RostroNet desde cero.")
    ap.add_argument("--datos", default="datos/digiface")
    ap.add_argument("--reales", default=None, help="carpeta de personas reales (datos/rostros)")
    ap.add_argument("--epocas", type=int, default=24)
    ap.add_argument("--lote", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--ids-val", type=int, default=400, help="identidades apartadas para validar")
    ap.add_argument("--max-ids", type=int, default=0, help="usar solo N identidades (pruebas rapidas)")
    ap.add_argument("--hilos", type=int, default=min(8, os.cpu_count() or 2))
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--continuar", default=None, help="carpeta de una ejecucion anterior")
    a = ap.parse_args()

    random.seed(a.semilla); np.random.seed(a.semilla); torch.manual_seed(a.semilla)
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {dispositivo}" + (f" ({torch.cuda.get_device_name(0)})" if dispositivo == "cuda" else
                                           "  (sin GPU: solo sirve para pruebas pequenas)"))

    # ---- identidades: se apartan completas para validar
    digi = listar_digiface(a.datos)
    if not digi:
        raise SystemExit(f"ERROR: no hay datos en '{a.datos}'. Corre antes preparar_digiface.py")
    nombres = sorted(digi)
    random.Random(a.semilla).shuffle(nombres)
    if a.max_ids:
        nombres = nombres[:a.max_ids]
    n_val = min(a.ids_val, len(nombres) // 5)
    ids_val, ids_ent = nombres[:n_val], nombres[n_val:]
    reales = listar_reales(a.reales) if a.reales else {}
    todas = {**{k: digi[k] for k in ids_ent}, **reales}
    etiqueta = {k: i for i, k in enumerate(sorted(todas))}
    m_ent = [(r, etiqueta[k]) for k in todas for r in todas[k]]
    m_val = [(r, i) for i, k in enumerate(ids_val) for r in digi[k][:24]]
    print(f"Entrenamiento: {len(etiqueta)} identidades ({len(reales)} reales), {len(m_ent)} imagenes")
    print(f"Validacion:    {len(ids_val)} identidades nunca vistas, {len(m_val)} imagenes")

    carga = Cargador(m_ent, a.lote, True, a.hilos, descartar_resto=True)
    torch.backends.cudnn.benchmark = True
    red = RostroNet(cfg.DIM_VECTOR).to(dispositivo)
    cabeza = CabezaMargen(cfg.DIM_VECTOR, len(etiqueta)).to(dispositivo)
    print(f"RostroNet: {contar_parametros(red):,} parametros")

    # BN, PReLU y sesgos sin decaimiento de pesos
    con, sin = [], []
    for n_, p in red.named_parameters():
        (sin if p.ndim <= 1 else con).append(p)
    opt = torch.optim.SGD([{"params": con, "weight_decay": 5e-4},
                           {"params": sin, "weight_decay": 0.0},
                           {"params": cabeza.parameters(), "weight_decay": 5e-4}],
                          lr=a.lr, momentum=0.9, nesterov=True)
    pasos_epoca = len(carga)
    if pasos_epoca == 0:
        raise SystemExit("ERROR: hay menos imagenes que el tamano del lote. Baja --lote.")
    total, calent = a.epocas * pasos_epoca, pasos_epoca       # 1 epoca de calentamiento

    def lr_en(paso):
        if paso < calent:
            return a.lr * (paso + 1) / calent
        return a.lr * 0.5 * (1 + math.cos(math.pi * (paso - calent) / max(1, total - calent)))

    amp = dispositivo == "cuda"
    escala = torch.amp.GradScaler("cuda", enabled=amp)

    # ---- carpeta de la ejecucion
    epoca0, mejor = 0, -1.0
    if a.continuar:
        carpeta = a.continuar
        est = torch.load(os.path.join(carpeta, "ultimo.pt"), map_location=dispositivo)
        red.load_state_dict(est["red"]); cabeza.load_state_dict(est["cabeza"])
        opt.load_state_dict(est["opt"]); escala.load_state_dict(est["escala"])
        epoca0, mejor = est["epoca"], est["mejor"]
        print(f"Continuando desde la epoca {epoca0}")
    else:
        carpeta = os.path.join("resultados", "entrenamiento", datetime.now().strftime("%Y%m%d_%H%M"))
        os.makedirs(carpeta, exist_ok=True)
        with open(os.path.join(carpeta, "parametros.json"), "w", encoding="utf-8") as f:
            json.dump({**vars(a), "identidades": len(etiqueta), "imagenes": len(m_ent),
                       "ids_validacion": len(ids_val), "parametros_red": contar_parametros(red),
                       "dispositivo": dispositivo, "torch": torch.__version__,
                       "margen_s": cabeza.s, "margen_m": cabeza.m}, f, indent=2)
    registro = os.path.join(carpeta, "registro.csv")
    campos = ["epoca", "perdida", "exactitud_ent", "lr", "minutos", "auc", "eer", "exactitud",
              "umbral", "tar_far1", "tar_far01", "cos_misma", "cos_distinta"]
    if not os.path.exists(registro):
        with open(registro, "w", newline="") as f:
            csv.writer(f).writerow(campos)

    for epoca in range(epoca0, a.epocas):
        red.train(); cabeza.train()
        t0, suma, aciertos, vistos = time.time(), 0.0, 0, 0
        t_ref, v_ref = t0, 0            # la velocidad se mide sin los primeros pasos (arranque)
        espera, lector = 0.0, iter(carga)       # espera = tiempo aguardando imagenes del disco
        for i in range(pasos_epoca):
            t_d = time.time()
            x, y = next(lector)
            espera += time.time() - t_d
            paso = epoca * pasos_epoca + i
            for g in opt.param_groups:
                g["lr"] = lr_en(paso)
            x, y = aumentar(x.to(dispositivo)), y.to(dispositivo)
            with torch.autocast(dispositivo, enabled=amp):
                v = red(x)
            salida = cabeza(v, y)
            perdida = F.cross_entropy(salida, y)
            if not torch.isfinite(perdida):
                raise SystemExit("ERROR: la perdida se volvio infinita. Prueba con --lr mas bajo.")
            opt.zero_grad(set_to_none=True)
            escala.scale(perdida).backward()
            escala.unscale_(opt)
            nn.utils.clip_grad_norm_(red.parameters(), 5.0)
            escala.step(opt); escala.update()
            suma += perdida.item() * len(y); vistos += len(y)
            aciertos += (salida.argmax(1) == y).sum().item()
            if i == 4:
                t_ref, v_ref, espera = time.time(), vistos, 0.0
                if amp and epoca == epoca0:
                    usada = torch.cuda.max_memory_reserved()
                    total_gpu = torch.cuda.get_device_properties(0).total_memory
                    if usada > 0.9 * total_gpu:
                        print(f"\n  AVISO: el lote no cabe en la tarjeta ({usada / 2 ** 30:.1f} de "
                              f"{total_gpu / 2 ** 30:.0f} GB). Windows usa la memoria normal y el entrenamiento "
                              f"se vuelve muy lento. Deten con Ctrl+C y usa un --lote mas chico.")
            if i % 10 == 0 and i >= 10:
                dt = time.time() - t_ref
                vram = (f"  VRAM {torch.cuda.max_memory_reserved() / 2 ** 30:.1f}/"
                        f"{torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.0f} GB") if amp else ""
                print(f"\r  epoca {epoca + 1}/{a.epocas}  paso {i + 1}/{pasos_epoca}  perdida {suma / vistos:.3f}  "
                      f"{(vistos - v_ref) / dt:.0f} img/s  (lectura {espera / dt:.0%}){vram}   ", end="", flush=True)
        dt = max(time.time() - t_ref, 1e-3)
        ritmo = f"{(vistos - v_ref) / dt:.0f} img/s, lectura {espera / dt:.0%}"
        if amp:
            ritmo += (f", VRAM {torch.cuda.max_memory_reserved() / 2 ** 30:.1f}/"
                      f"{torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.0f} GB")
        v, e = vectores(red, m_val, dispositivo, a.lote, a.hilos)
        m = metricas_verificacion(v, e)
        fila = {"epoca": epoca + 1, "perdida": suma / vistos, "exactitud_ent": aciertos / vistos,
                "lr": lr_en((epoca + 1) * pasos_epoca - 1), "minutos": (time.time() - t0) / 60, **m}
        with open(registro, "a", newline="") as f:
            csv.writer(f).writerow([round(fila[c], 5) if isinstance(fila[c], float) else fila[c] for c in campos])
        print(f"\r  epoca {epoca + 1}/{a.epocas}  perdida {fila['perdida']:.3f}  "
              f"validacion: exactitud {m['exactitud']:.2%}  AUC {m['auc']:.4f}  EER {m['eer']:.2%}  "
              f"({fila['minutos']:.1f} min; {ritmo})          ")
        if m["auc"] > mejor:
            mejor = m["auc"]
            torch.save({"red": red.state_dict(), "epoca": epoca + 1, "metricas": m},
                       os.path.join(carpeta, "mejor.pt"))
        torch.save({"red": red.state_dict(), "cabeza": cabeza.state_dict(), "opt": opt.state_dict(),
                    "escala": escala.state_dict(), "epoca": epoca + 1, "mejor": mejor},
                   os.path.join(carpeta, "ultimo.pt"))

    red.load_state_dict(torch.load(os.path.join(carpeta, "mejor.pt"), map_location="cpu")["red"])
    exportar_onnx(red, cfg.ARCHIVO_RED)
    print(f"\nListo. Resultados en: {carpeta}")


if __name__ == "__main__":
    main()
