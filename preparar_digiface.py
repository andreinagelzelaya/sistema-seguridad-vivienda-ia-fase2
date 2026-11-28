"""
============================================================
PASO 2 - DESCARGAR LA BASE DE ROSTROS (DigiFace-1M)
============================================================
DigiFace-1M (Bae et al., WACV 2023, Microsoft) es una base publica de
rostros SINTETICOS: no son personas reales. Se usa la parte de 10 000
identidades con 72 imagenes cada una (112 x 112 px), dividida en 5
archivos de ~2,9 GB con 2000 identidades cada uno.

Licencia: solo investigacion no comercial (Research Use of Data
Agreement v1.0). https://github.com/microsoft/DigiFace1M

Uso (en la computadora donde se va a entrenar):
    python preparar_digiface.py              # partes 1 y 2 = 4000 identidades (~6 GB)
    python preparar_digiface.py --partes 1 2 3 4 5     # las 10 000 (~15 GB)

Queda en  datos/digiface/<identidad>/<n>.png
Si se corta, se vuelve a correr y continua donde quedo.
============================================================
"""

import os
import sys
import json
import time
import zipfile
import argparse
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import config  # noqa: F401  (trabaja desde la carpeta del proyecto, como los demas programas)

BASE = "https://facesyntheticspubwedata.z6.web.core.windows.net/wacv-2023/"
PARTES = {1: "subjects_0-1999_72_imgs.zip", 2: "subjects_2000-3999_72_imgs.zip",
          3: "subjects_4000-5999_72_imgs.zip", 4: "subjects_6000-7999_72_imgs.zip",
          5: "subjects_8000-9999_72_imgs.zip"}
DESTINO = os.path.join("datos", "digiface")
TEMPORAL = os.path.join("datos", "descargas")


def descargar(url, ruta, conexiones=8, trozo=32 << 20):
    """Descarga en paralelo (el servidor limita la velocidad de cada conexion) y
    reanudable: el archivo se divide en trozos y se anota cuales ya estan completos."""
    total = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD")).headers["Content-Length"])
    n = (total + trozo - 1) // trozo
    estado = ruta + ".estado"
    hechos = set()
    if os.path.exists(ruta):
        if os.path.exists(estado):
            with open(estado) as f:
                hechos = set(json.load(f))
        elif os.path.getsize(ruta) == total:
            print("  ya estaba descargado")
            return
        elif os.path.getsize(ruta) < total:       # descarga secuencial a medias (version anterior)
            hechos = set(range(os.path.getsize(ruta) // trozo))
    with open(ruta, "r+b" if os.path.exists(ruta) else "wb") as f:
        f.truncate(total)
    with open(estado, "w") as f:
        json.dump(sorted(hechos), f)
    cerrojo = threading.Lock()
    avance = {"bytes": 0, "t0": time.time(), "previo": sum(min(trozo, total - i * trozo) for i in hechos)}

    def bajar(i):
        ini, fin = i * trozo, min(total, (i + 1) * trozo) - 1
        for intento in range(5):
            datos = bytearray()
            try:
                pedido = urllib.request.Request(url, headers={"Range": f"bytes={ini}-{fin}"})
                with urllib.request.urlopen(pedido, timeout=60) as r:
                    while True:
                        bloque = r.read(1 << 18)
                        if not bloque:
                            break
                        datos += bloque
                        with cerrojo:
                            avance["bytes"] += len(bloque)
                if len(datos) != fin - ini + 1:
                    raise IOError("trozo incompleto")
                with cerrojo:
                    with open(ruta, "r+b") as f:
                        f.seek(ini)
                        f.write(datos)
                    hechos.add(i)
                    with open(estado, "w") as f:
                        json.dump(sorted(hechos), f)
                return
            except Exception:
                with cerrojo:
                    avance["bytes"] -= len(datos)
                time.sleep(2 + 2 * intento)
        raise IOError(f"no se pudo descargar el trozo {i}")

    pendientes = [i for i in range(n) if i not in hechos]
    with ThreadPoolExecutor(conexiones) as ex:
        tareas = [ex.submit(bajar, i) for i in pendientes]
        while not all(t.done() for t in tareas):
            time.sleep(0.5)
            b = avance["bytes"]
            vel = b / max(time.time() - avance["t0"], 1e-3) / 1e6
            print(f"\r  {(avance['previo'] + b) / 1e9:5.2f} / {total / 1e9:.2f} GB  ({vel:5.1f} MB/s)   ",
                  end="", flush=True)
    print()
    if any(t.exception() for t in tareas) or len(hechos) != n:
        sys.exit("ERROR: la descarga quedo incompleta. Vuelve a correr el programa: continua donde quedo.")
    os.remove(estado)


def main():
    ap = argparse.ArgumentParser(description="Descarga y extrae DigiFace-1M.")
    ap.add_argument("--partes", type=int, nargs="+", default=[1, 2], choices=sorted(PARTES))
    ap.add_argument("--conservar-zip", action="store_true", help="no borrar los .zip al terminar")
    a = ap.parse_args()
    os.makedirs(DESTINO, exist_ok=True)
    os.makedirs(TEMPORAL, exist_ok=True)

    for p in a.partes:
        nombre = PARTES[p]
        marca = os.path.join(DESTINO, f".parte{p}_lista")
        if os.path.exists(marca):
            print(f"Parte {p}: ya extraida.")
            continue
        ruta = os.path.join(TEMPORAL, nombre)
        print(f"Parte {p}: descargando {nombre}")
        descargar(BASE + nombre, ruta)
        print("  extrayendo...")
        with zipfile.ZipFile(ruta) as z:
            archivos = [n for n in z.namelist() if n.lower().endswith(".png")]
            for i, n in enumerate(archivos, 1):
                z.extract(n, DESTINO)
                if i % 5000 == 0 or i == len(archivos):
                    print(f"\r  {i}/{len(archivos)} imagenes", end="", flush=True)
        print()
        open(marca, "w").close()
        if not a.conservar_zip:
            os.remove(ruta)

    ids = [d for d in os.listdir(DESTINO) if os.path.isdir(os.path.join(DESTINO, d))]
    print(f"\nListo: {len(ids)} identidades en {DESTINO}")


if __name__ == "__main__":
    main()
