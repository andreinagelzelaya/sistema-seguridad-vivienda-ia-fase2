"""
============================================================
PASO 4 - EVALUAR LA RED CON ROSTROS REALES
============================================================
Mide si la red entrenada reconoce al dueno con las fotos reales de
datos/rostros/ (las que guarda capturar_rostros.py).

Como se mide:
  - DUENO: para cada sesion suya, se arma su "plantilla" (el promedio de
    sus vectores) usando SOLO las otras sesiones, y se comparan contra ella
    las fotos de la sesion apartada. Asi cada foto se prueba contra una
    plantilla que no la incluye (otra ropa, otra luz, con o sin lentes).
  - OTRAS PERSONAS: todas sus fotos se comparan contra la plantilla del
    dueno hecha con todas sus sesiones (menos las 'prueba*', igual que el
    sistema). Pueden ser personas de datos/rostros/ o grupos externos con
    --otros (por ejemplo LFW, preparado con preparar_lfw.py).

Las sesiones 'prueba*' del dueno nunca entran en ninguna plantilla: son el
examen con condiciones que el sistema no vio.

El parecido es el coseno entre vectores: 1 = identicos, 0 = nada que ver.
Si supera el umbral, el sistema dice "es el dueno".

  aceptacion correcta = fotos del dueno aceptadas (mas alto es mejor)
  falsa aceptacion    = fotos de otros aceptadas como el dueno (mas bajo es mejor)

Uso:
    python evaluar.py
    python evaluar.py --modelo modelos/rostronet.onnx --datos datos/rostros
    python evaluar.py --otros datos/otros/lfw

Guarda el informe y los puntajes en resultados/evaluacion/evaluacion_<fecha>.*
============================================================
"""

import os
import csv
import argparse
from datetime import datetime

import cv2
import numpy as np

import config as cfg
from comun import RedRostros, recorte_de_captura

EXT = (".jpg", ".jpeg", ".png")
CARPETA = os.path.join("resultados", "evaluacion")


def cargar(carpeta):
    """{persona: {sesion: [imagenes de TAM_RED]}}"""
    datos = {}
    for persona in sorted(os.listdir(carpeta)):
        rp = os.path.join(carpeta, persona)
        if not os.path.isdir(rp):
            continue
        for sesion in sorted(os.listdir(rp)):
            rs = os.path.join(rp, sesion)
            if not os.path.isdir(rs):
                continue
            imgs = []
            for f in sorted(os.listdir(rs)):
                if f.lower().endswith(EXT):
                    img = cv2.imread(os.path.join(rs, f))
                    if img is not None:
                        imgs.append(recorte_de_captura(img))
            if imgs:
                datos.setdefault(persona, {})[sesion] = imgs
    return datos


def es_prueba(sesion):
    return sesion.lower().startswith("prueba")


def vectores_grupo(red, carpeta, modelo):
    """Vectores de todas las fotos de un grupo externo (carpeta/<persona>/*.jpg).
    Se guardan en carpeta/_vectores.npz y se reutilizan mientras no cambie el modelo."""
    cache = os.path.join(carpeta, "_vectores.npz")
    sello = f"{os.path.getmtime(modelo)}|{os.path.getsize(modelo)}"
    if os.path.exists(cache):
        z = np.load(cache)
        if str(z["sello"]) == sello:
            return list(z["personas"]), z["vectores"]
    personas, rutas = [], []
    for persona in sorted(os.listdir(carpeta)):
        rp = os.path.join(carpeta, persona)
        if os.path.isdir(rp):
            for raiz, _d, archivos in os.walk(rp):
                for f in sorted(archivos):
                    if f.lower().endswith(EXT):
                        personas.append(persona)
                        rutas.append(os.path.join(raiz, f))
    print(f"Calculando vectores de {len(rutas)} fotos de '{os.path.basename(carpeta)}' "
          f"(solo la primera vez, unos minutos)...")
    vec = []
    for i in range(0, len(rutas), 256):
        imgs = [recorte_de_captura(cv2.imread(r)) for r in rutas[i:i + 256]]
        vec.append(red.vectores(imgs))
        print(f"  {min(i + 256, len(rutas))}/{len(rutas)}", end="\r")
    vec = np.concatenate(vec)
    np.savez(cache, sello=sello, personas=np.array(personas), vectores=vec)
    print()
    return personas, vec


def plantilla(vectores):
    m = np.mean(vectores, axis=0)
    return m / np.linalg.norm(m)


def curva(pos, neg):
    """Para cada umbral: fraccion del dueno aceptada (tar) y de otros aceptada (far)."""
    umbrales = np.linspace(-1, 1, 2001)
    tar = np.array([(pos >= u).mean() for u in umbrales])
    far = np.array([(neg >= u).mean() for u in umbrales])
    return umbrales, tar, far


def main():
    ap = argparse.ArgumentParser(description="Evalua la red con rostros reales.")
    ap.add_argument("--datos", default=cfg.CARPETA_DATOS)
    ap.add_argument("--modelo", default=cfg.ARCHIVO_RED)
    ap.add_argument("--otros", action="append", default=[],
                    help="carpeta con rostros de otras personas (<persona>/*.jpg); se puede repetir")
    a = ap.parse_args()

    if not os.path.isdir(a.datos):
        raise SystemExit(f"ERROR: no existe '{a.datos}'. Captura fotos con capturar_rostros.py")
    datos = cargar(a.datos)
    dueno = cfg.DUENO.lower()
    if dueno not in datos:
        raise SystemExit(f"ERROR: no hay fotos de '{dueno}' en {a.datos} (personas: {sorted(datos)})")
    if len([s for s in datos[dueno] if not es_prueba(s)]) < 2:
        raise SystemExit("ERROR: hacen falta al menos 2 sesiones del dueno (sin contar 'prueba*').")

    red = RedRostros(a.modelo)
    print("Calculando vectores...")
    vec = {p: {s: red.vectores(imgs) for s, imgs in ses.items()} for p, ses in datos.items()}

    L = []
    p = L.append
    sello = datetime.now().strftime("%Y%m%d_%H%M")
    p(f"EVALUACION CON ROSTROS REALES - {sello}")
    p(f"Modelo: {a.modelo}   Dueno: {dueno}")
    p("Las sesiones 'prueba*' no entran en ninguna plantilla ni se usan al entrenar: son el examen.")

    filas = []          # puntajes individuales para el CSV
    # ---- dueno: cada sesion contra la plantilla de las otras
    pos_por_sesion = {}
    for s in vec[dueno]:
        otras = np.concatenate([v for s2, v in vec[dueno].items() if s2 != s and not es_prueba(s2)])
        pos_por_sesion[s] = vec[dueno][s] @ plantilla(otras)
        filas += [(dueno, s, "dueno", round(float(x), 5)) for x in pos_por_sesion[s]]
    pos = np.concatenate(list(pos_por_sesion.values()))

    # ---- otras personas contra la plantilla completa del dueno
    plant = plantilla(np.concatenate([v for s, v in vec[dueno].items() if not es_prueba(s)]))
    neg_por_persona = {}
    for persona in vec:
        if persona != dueno:
            neg_por_persona[persona] = np.concatenate(list(vec[persona].values())) @ plant
            for s, v in vec[persona].items():
                filas += [(persona, s, "otro", round(float(x), 5)) for x in v @ plant]
    peores = {}             # por grupo externo: las personas que mas se parecen al dueno
    for carpeta in a.otros:
        grupo = os.path.basename(os.path.normpath(carpeta))
        nombres, v = vectores_grupo(red, carpeta, a.modelo)
        punt = v @ plant
        neg_por_persona[grupo] = punt
        filas += [(n, grupo, "otro", round(float(x), 5)) for n, x in zip(nombres, punt)]
        maximo = {}
        for n, x in zip(nombres, punt):
            maximo[n] = max(maximo.get(n, -1.0), float(x))
        peores[grupo] = (sorted(maximo.items(), key=lambda t: -t[1])[:5], len(maximo))
    hay_otros = bool(neg_por_persona)
    neg = np.concatenate(list(neg_por_persona.values())) if hay_otros else np.array([])

    # ---- umbral
    p(f"\nFotos del dueno: {len(pos)} en {len(pos_por_sesion)} sesiones.   "
      f"Fotos de otras personas: {len(neg)} de {len(neg_por_persona)} personas.")
    if hay_otros:
        umbrales, tar, far = curva(pos, neg)
        auc = float(np.sum((far[:-1] - far[1:]) * (tar[:-1] + tar[1:]) / 2))
        k = int(np.argmin(np.abs((1 - tar) - far)))
        p(f"\nAUC: {auc:.4f}")
        p(f"Punto de error igual (EER): {((1 - tar[k]) + far[k]) / 2:.2%} con umbral {umbrales[k]:.3f}")
        p("\nUmbral | aceptacion correcta (dueno) | falsa aceptacion (otros)")
        for objetivo in (0.05, 0.01, 0.001, 0.0):
            validos = np.where(far <= objetivo)[0]
            i = validos[0]
            p(f" {umbrales[i]:.3f} | {tar[i]:>8.2%} | {far[i]:>8.2%}   (primer umbral con falsa aceptacion <= {objetivo:.1%})")
        umbral = float(umbrales[np.where(far <= 0.01)[0][0]])
        p(f"\nUmbral sugerido (falsa aceptacion <= 1 %): {umbral:.3f}")
        p(f"  -> pon en config.py:  UMBRAL_PARECIDO = {umbral:.2f}")
    else:
        umbral = float(np.percentile(pos, 2))
        p("\nNo hay fotos de otras personas: no se puede medir la falsa aceptacion.")
        p(f"Umbral provisional (acepta al 98 % del dueno): {umbral:.3f}")
        p(f"  -> pon en config.py:  UMBRAL_PARECIDO = {umbral:.2f}  (mejor medirlo con otra persona)")

    p(f"\nDUENO por sesion (parecido con la plantilla de las OTRAS sesiones; umbral {umbral:.3f}):")
    p("sesion | fotos | parecido medio | minimo | aceptadas")
    for s, v in pos_por_sesion.items():
        p(f"{s:>24} | {len(v):>4} | {v.mean():.3f} | {v.min():.3f} | {(v >= umbral).mean():>7.1%}")
    p(f"{'TOTAL':>24} | {len(pos):>4} | {pos.mean():.3f} | {pos.min():.3f} | {(pos >= umbral).mean():>7.1%}")

    if hay_otros:
        p("\nOTRAS PERSONAS (parecido con la plantilla del dueno):")
        p("persona | fotos | parecido medio | maximo | aceptadas por error")
        for persona, v in neg_por_persona.items():
            p(f"{persona:>24} | {len(v):>4} | {v.mean():.3f} | {v.max():.3f} | {(v >= umbral).mean():>7.1%}")
        p(f"{'TOTAL':>24} | {len(neg):>4} | {neg.mean():.3f} | {neg.max():.3f} | {(neg >= umbral).mean():>7.1%}")
        for grupo, (top, n_personas) in peores.items():
            p(f"\n{grupo}: {n_personas} personas. Las 5 que mas se parecen al dueno (mejor foto):")
            for n, x in top:
                p(f"   {n:<32} {x:.3f}{'   <- ACEPTADA' if x >= umbral else ''}")

    pr = [s for s in pos_por_sesion if es_prueba(s)]
    if pr:
        v = np.concatenate([pos_por_sesion[s] for s in pr])
        p(f"\nEXAMEN (sesiones {', '.join(pr)}): {len(v)} fotos, parecido medio {v.mean():.3f}, "
          f"aceptadas {(v >= umbral).mean():.1%} con umbral {umbral:.3f}")

    informe = "\n".join(L)
    os.makedirs(CARPETA, exist_ok=True)
    with open(os.path.join(CARPETA, f"evaluacion_{sello}.txt"), "w", encoding="utf-8") as f:
        f.write(informe)
    with open(os.path.join(CARPETA, f"evaluacion_{sello}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["persona", "sesion", "tipo", "parecido"])
        w.writerows(filas)
    print("\n" + informe)
    print(f"\nGuardado en {CARPETA}/evaluacion_{sello}.txt y .csv")


if __name__ == "__main__":
    main()
