"""
============================================================
PREPARAR LFW - ROSTROS DE OTRAS PERSONAS PARA EVALUAR
============================================================
Para medir la falsa aceptacion (cuantas personas confundiria el sistema
con el dueno) hacen falta caras de muchas otras personas. Se usa la base
publica Labeled Faces in the Wild (Huang et al., 2007): 13 233 fotos de
5749 personas reales. NO se usa para entrenar, solo para evaluar.

Este programa:
  1. Descarga lfw.tgz (180 MB) y comprueba su huella SHA-256, la misma
     que usa scikit-learn para la base oficial.
  2. Encuentra el rostro de cada foto con el mismo detector del sistema
     (YuNet) y lo recorta igual que capturar_rostros.py (256 x 256).
  3. Guarda los recortes en datos/otros/lfw/<persona>/<n>.jpg

Uso:
    python preparar_lfw.py
Despues:
    python evaluar.py --otros datos/otros/lfw
============================================================
"""

import os
import sys
import hashlib
import tarfile
import argparse
import urllib.request

import cv2

import config as cfg
from comun import DetectorRostros, recortar_rostro

# El servidor oficial (vis-www.cs.umass.edu/lfw) y la copia de scikit-learn en figshare
# no siempre responden; esta copia es identica (se verifica con la huella).
URL = "https://huggingface.co/datasets/DerrickUnleashed/LFW/resolve/main/lfw.tgz"
SHA256 = "055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0"


def huella(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 20), b""):
            h.update(trozo)
    return h.hexdigest()


def descargar(ruta):
    if os.path.exists(ruta) and huella(ruta) == SHA256:
        print(f"Ya descargado: {ruta}")
        return
    print(f"Descargando LFW (180 MB) desde {URL} ...")
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    urllib.request.urlretrieve(URL, ruta)
    if huella(ruta) != SHA256:
        os.remove(ruta)
        sys.exit("ERROR: el archivo descargado no coincide con la base oficial (huella SHA-256).")
    print("Descarga verificada.")


def main():
    ap = argparse.ArgumentParser(description="Prepara los rostros de LFW para evaluar.")
    ap.add_argument("--carpeta", default="datos/lfw", help="donde se descarga y descomprime")
    ap.add_argument("--salida", default="datos/otros/lfw", help="donde quedan los recortes")
    a = ap.parse_args()

    archivo = os.path.join(a.carpeta, "lfw.tgz")
    descargar(archivo)
    origen = os.path.join(a.carpeta, "lfw")
    if not os.path.isdir(origen):
        print("Descomprimiendo...")
        with tarfile.open(archivo) as t:
            t.extractall(a.carpeta, filter="data")

    detector = DetectorRostros(conf_min=0.6)
    personas = sorted(d for d in os.listdir(origen) if os.path.isdir(os.path.join(origen, d)))
    total = guardadas = 0
    sin_rostro = []
    for i, persona in enumerate(personas, 1):
        destino = os.path.join(a.salida, persona.lower())
        for f in sorted(os.listdir(os.path.join(origen, persona))):
            if not f.lower().endswith(".jpg"):
                continue
            total += 1
            img = cv2.imread(os.path.join(origen, persona, f))
            if img is None:
                continue
            # En LFW la persona etiquetada esta centrada: se elige el rostro mas cercano al centro
            h, w = img.shape[:2]
            rostros = detector.detectar(img)
            if not rostros:
                sin_rostro.append(f)
                continue
            r = min(rostros, key=lambda r: (r["x"] + r["w"] / 2 - w / 2) ** 2 + (r["y"] + r["h"] / 2 - h / 2) ** 2)
            os.makedirs(destino, exist_ok=True)
            cv2.imwrite(os.path.join(destino, f), recortar_rostro(img, r), [cv2.IMWRITE_JPEG_QUALITY, 95])
            guardadas += 1
        if i % 500 == 0 or i == len(personas):
            print(f"  {i}/{len(personas)} personas, {guardadas} rostros")

    print(f"\nListo: {guardadas} de {total} fotos con rostro detectado, de {len(personas)} personas.")
    print(f"Sin rostro detectado: {len(sin_rostro)}")
    print(f"Recortes en: {a.salida}")
    print(f"Siguiente:  python evaluar.py --otros {a.salida}")


if __name__ == "__main__":
    main()
