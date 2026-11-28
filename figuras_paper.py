"""
============================================================
FIGURAS PARA EL ARTICULO Y LA PRESENTACION
============================================================
Genera en resultados/figuras/:

  1. mapas_de_calor.png   Que zonas del rostro usa RostroNet para
                          reconocer al dueno (mapa de oclusion):
                          ejemplos y el promedio de muchas fotos.
  2. mapa_de_vectores.png Los vectores de 512 numeros llevados a 2D
                          (t-SNE): las fotos del dueno forman un grupo
                          y las 5749 personas de LFW quedan lejos.
  3. parecidos.png        Cuantas fotos hay con cada parecido: el dueno
                          (sesion de prueba) contra LFW, con el umbral.

Necesita las fotos de datos/rostros/ y haber corrido antes
preparar_lfw.py y evaluar.py --otros datos/otros/lfw (que deja los
vectores de LFW guardados).

Uso:
    python figuras_paper.py
Librerias extra (solo para este programa): matplotlib, scikit-learn
============================================================
"""

import os
import glob

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

import config as cfg
from comun import RedRostros, recorte_de_captura, mapa_oclusion, pintar_mapa
from reconocedor import cargar_plantillas

SALIDA = os.path.join("resultados", "figuras")
LFW = os.path.join("datos", "otros", "lfw", "_vectores.npz")

# Colores (paleta categorica validada; texto siempre en tinta, no en el color de la serie)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
GRIS = "#b8b7b2"
TINTA, TINTA2, REJILLA = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": TINTA2,
    "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": TINTA, "axes.titlelocation": "left",
    "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 200,
})


def fotos_dueno():
    """{sesion: [rutas]} del dueno."""
    base = os.path.join(cfg.CARPETA_DATOS, cfg.DUENO.lower())
    return {s: sorted(glob.glob(os.path.join(base, s, "*.jpg")))
            for s in sorted(os.listdir(base)) if os.path.isdir(os.path.join(base, s))}


def leer(rutas):
    return [recorte_de_captura(cv2.imread(r)) for r in rutas]


def figura_mapas(red_mapas, plantilla, sesiones, por_sesion=2, titulo=True, nombre="mapas_de_calor.png"):
    """Ejemplos de cada sesion + el mapa promedio sobre la cara promedio.
    por_sesion=1 y titulo=False da la version angosta para el articulo (el titulo va en el pie)."""
    ejemplos = []
    for s, rutas in sesiones.items():
        for r in rutas[10::60][:por_sesion]:
            ejemplos.append((s, recorte_de_captura(cv2.imread(r))))
    ejemplos = ejemplos[:8]
    # promedio: 15 fotos por sesion, todas de frente o casi (las primeras de cada sesion)
    caras, mapas = [], []
    for s, rutas in sesiones.items():
        for r in rutas[:30:2]:
            c = recorte_de_captura(cv2.imread(r))
            caras.append(c.astype(np.float32))
            mapas.append(mapa_oclusion(red_mapas, c, plantilla))
    cara_media = np.mean(caras, axis=0).astype(np.uint8)
    mapa_medio = np.mean(mapas, axis=0)
    mapa_medio /= mapa_medio.max()

    n = len(ejemplos)
    fig, ejes = plt.subplots(2, n + 1, figsize=(1.6 * (n + 1), 3.6))
    for i, (s, c) in enumerate(ejemplos):
        m = mapa_oclusion(red_mapas, c, plantilla)
        ejes[0, i].imshow(c[:, :, ::-1])
        ejes[1, i].imshow(pintar_mapa(c, m)[:, :, ::-1])
        ejes[0, i].set_title(s.replace("entrada_", "").replace("_", " "), fontsize=8, loc="center",
                             fontweight="normal", color=TINTA2)
    ejes[0, n].imshow(cara_media[:, :, ::-1])
    ejes[0, n].set_title(f"promedio ({len(caras)})", fontsize=8, loc="center", fontweight="bold")
    ejes[1, n].imshow(pintar_mapa(cara_media, mapa_medio)[:, :, ::-1])
    for e in ejes.ravel():
        e.axis("off")
    if titulo:
        fig.suptitle("Qué zonas del rostro usa RostroNet para reconocer al dueño", x=0.01, ha="left",
                     fontweight="bold", color=TINTA)
        fig.text(0.01, 0.01, "Mapa de oclusión: se tapa cada zona con un cuadro gris y se mide cuánto baja el "
                 "parecido con la plantilla. Rojo = la zona pesa mucho; azul = casi nada.",
                 fontsize=8, color=TINTA2)
        fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    else:
        fig.tight_layout()
    ruta = os.path.join(SALIDA, nombre)
    fig.savefig(ruta)
    plt.close(fig)
    return ruta


def figura_vectores(vec_dueno, vec_lfw, n_lfw=2000):
    rng = np.random.default_rng(0)
    lfw = vec_lfw[rng.choice(len(vec_lfw), min(n_lfw, len(vec_lfw)), replace=False)]
    sesiones = list(vec_dueno)
    todos = np.concatenate([lfw] + [vec_dueno[s] for s in sesiones])
    xy = TSNE(n_components=2, metric="cosine", perplexity=30, init="pca", random_state=0).fit_transform(todos)

    fig, e = plt.subplots(figsize=(7, 5.6))
    e.scatter(xy[:len(lfw), 0], xy[:len(lfw), 1], s=8, c=GRIS, alpha=0.6, linewidths=0,
              label=f"LFW: {len(lfw)} fotos de otras personas")
    i = len(lfw)
    for k, s in enumerate(sesiones):
        n = len(vec_dueno[s])
        e.scatter(xy[i:i + n, 0], xy[i:i + n, 1], s=14, c=SERIES[k % len(SERIES)], linewidths=0.4,
                  edgecolors="white", label=f"Dueño · {s.replace('_', ' ')} ({n})")
        i += n
    e.set_xticks([]); e.set_yticks([])
    e.spines["left"].set_visible(False); e.spines["bottom"].set_visible(False)
    e.set_title("Los vectores de RostroNet llevados a 2 dimensiones (t-SNE)")
    e.legend(loc="best", fontsize=8, frameon=False)
    fig.text(0.01, 0.01, "Cada punto es una foto; puntos cercanos = vectores parecidos.\n"
             "Todas las sesiones del dueño (con o sin lentes, hoodie, prueba) quedan lejos de las otras personas.",
             fontsize=8, color=TINTA2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    ruta = os.path.join(SALIDA, "mapa_de_vectores.png")
    fig.savefig(ruta)
    plt.close(fig)
    return ruta


def figura_parecidos(par_dueno, par_lfw):
    fig, e = plt.subplots(figsize=(7, 3.8))
    bins = np.linspace(-0.2, 1.0, 61)
    e.hist(par_lfw, bins=bins, density=True, color=SERIES[1], alpha=0.85, edgecolor="white", linewidth=1,
           label=f"Otras personas (LFW, {len(par_lfw)} fotos)")
    e.hist(par_dueno, bins=bins, density=True, color=SERIES[0], alpha=0.85, edgecolor="white", linewidth=1,
           label=f"Dueño, sesión de prueba ({len(par_dueno)} fotos)")
    u = cfg.UMBRAL_PARECIDO
    e.axvline(u, color=TINTA, lw=1.5, ls=(0, (4, 3)))
    e.annotate(f"umbral {u:.2f}", (u, e.get_ylim()[1]), xytext=(4, -12), textcoords="offset points",
               fontsize=9, color=TINTA)
    e.set_xlabel("Parecido con la plantilla del dueño (coseno)")
    e.set_ylabel("Proporción de fotos")
    e.set_yticks([])
    e.grid(axis="x", color=REJILLA, lw=0.6)
    acept = (par_dueno >= u).mean() * 100
    falsa = (par_lfw >= u).mean() * 100
    e.set_title(f"Dueño aceptado: {acept:.1f} %   ·   Otras personas aceptadas por error: {falsa:.1f} %")
    e.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    ruta = os.path.join(SALIDA, "parecidos.png")
    fig.savefig(ruta)
    plt.close(fig)
    return ruta


def main():
    if not os.path.exists(LFW):
        raise SystemExit("ERROR: faltan los vectores de LFW. Corre antes:\n"
                         "  python preparar_lfw.py\n  python evaluar.py --otros datos/otros/lfw")
    os.makedirs(SALIDA, exist_ok=True)
    sesiones = fotos_dueno()
    red = RedRostros()
    red_mapas = RedRostros()          # otra copia: el mapa de calor usa lotes de tamano fijo
    plantilla = cargar_plantillas(red, personas=[cfg.DUENO])[cfg.DUENO.lower()]

    print("Vectores del dueño...")
    vec = {s: red.vectores(leer(r)) for s, r in sesiones.items()}
    vec_lfw = np.load(LFW)["vectores"]

    print("1/3 Mapas de calor (tarda un par de minutos)...")
    print("   ", figura_mapas(red_mapas, plantilla, sesiones))
    print("   ", figura_mapas(red_mapas, plantilla, sesiones, por_sesion=1, titulo=False,
                              nombre="mapas_de_calor_articulo.png"))
    print("2/3 Mapa de vectores (t-SNE)...")
    print("   ", figura_vectores(vec, vec_lfw))
    print("3/3 Histograma de parecidos...")
    prueba = np.concatenate([v for s, v in vec.items() if s.lower().startswith("prueba")] or list(vec.values()))
    print("   ", figura_parecidos(prueba @ plantilla, vec_lfw @ plantilla))
    print(f"\nListo: figuras en {SALIDA}/")


if __name__ == "__main__":
    main()
