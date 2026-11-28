"""
Funciones compartidas por todos los programas de la v2:
abrir la camara, detectar rostros y recortarlos.

Asi la captura de datos, el entrenamiento, la evaluacion y el sistema
usan exactamente el mismo detector y el mismo recorte.
"""

import os
import sys
import time
import platform

import cv2
import numpy as np

import config as cfg

ES_WINDOWS = platform.system() == "Windows"

# La consola de Windows no siempre puede mostrar tildes o emojis: en vez de
# cerrarse con un error, que muestre un signo de pregunta.
for _flujo in (sys.stdout, sys.stderr):
    try:
        _flujo.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass


# ==================== Camara ====================
def abrir_camara(indice=None):
    """Prueba varios backends e indices hasta que alguno entregue imagen."""
    indice = cfg.CAMARA if indice is None else indice
    if ES_WINDOWS:
        backends = [(cv2.CAP_DSHOW, "DirectShow"), (cv2.CAP_MSMF, "Media Foundation"),
                    (cv2.CAP_ANY, "automatico")]
    else:
        backends = [(cv2.CAP_ANY, "automatico"), (cv2.CAP_V4L2, "V4L2")]
    for idx in [indice] + [i for i in range(4) if i != indice]:
        for be, nombre in backends:
            cap = cv2.VideoCapture(idx, be)
            if cap.isOpened():
                # MJPG permite resoluciones altas sin bajar los cuadros por segundo
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.CAMARA_ANCHO)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.CAMARA_ALTO)
                for _ in range(10):
                    ok, _f = cap.read()
                    if ok:
                        print(f"Camara abierta: indice {idx}, {nombre}, "
                              f"{_f.shape[1]}x{_f.shape[0]}")
                        return cap
                    time.sleep(0.1)
            cap.release()
    return None


# ==================== Detector de rostros ====================
class DetectorRostros:
    """Detector YuNet (incluido en OpenCV). Devuelve los rostros de mayor a menor tamano."""

    def __init__(self, conf_min=None):
        if not os.path.exists(cfg.ARCHIVO_DETECTOR):
            raise SystemExit(f"ERROR: falta el detector '{cfg.ARCHIVO_DETECTOR}'.")
        self.conf_min = cfg.CONF_DETECTOR if conf_min is None else conf_min
        self.det = cv2.FaceDetectorYN.create(cfg.ARCHIVO_DETECTOR, "", (320, 320),
                                             self.conf_min, 0.3, 50)
        self.tam = None

    def detectar(self, frame):
        """Lista de dicts {x, y, w, h, conf, puntos} (puntos = ojos, nariz, boca)."""
        h, w = frame.shape[:2]
        if self.tam != (w, h):
            self.det.setInputSize((w, h))
            self.tam = (w, h)
        _, caras = self.det.detect(frame)
        rostros = []
        if caras is not None:
            for c in caras:
                x, y, cw, ch = (float(v) for v in c[:4])
                if cw <= 0 or ch <= 0:
                    continue
                rostros.append({"x": x, "y": y, "w": cw, "h": ch, "conf": float(c[14]),
                                "puntos": np.array(c[4:14], np.float32).reshape(5, 2)})
        rostros.sort(key=lambda r: r["w"] * r["h"], reverse=True)
        return rostros


def recortar_rostro(frame, rostro, margen=None, tam=None, desp_y=0.0):
    """Recorte cuadrado centrado en el rostro. Lo que cae fuera de la imagen se rellena
    repitiendo el borde, para que el rostro quede siempre centrado y sin deformar.
    desp_y mueve el recorte en vertical (fraccion de su lado; negativo = hacia arriba)."""
    margen = cfg.MARGEN_RECORTE if margen is None else margen
    tam = cfg.TAM_RECORTE if tam is None else tam
    lado = int(round(max(rostro["w"], rostro["h"]) * margen))
    cx = rostro["x"] + rostro["w"] / 2
    cy = rostro["y"] + rostro["h"] / 2 + desp_y * lado
    x0, y0 = int(round(cx - lado / 2)), int(round(cy - lado / 2))
    x1, y1 = x0 + lado, y0 + lado
    h, w = frame.shape[:2]
    izq, arr = max(0, -x0), max(0, -y0)
    der, aba = max(0, x1 - w), max(0, y1 - h)
    if izq or arr or der or aba:
        frame = cv2.copyMakeBorder(frame, arr, aba, izq, der, cv2.BORDER_REPLICATE)
        x0, x1, y0, y1 = x0 + izq, x1 + izq, y0 + arr, y1 + arr
    recorte = frame[y0:y1, x0:x1]
    inter = cv2.INTER_AREA if lado > tam else cv2.INTER_LINEAR
    return cv2.resize(recorte, (tam, tam), interpolation=inter)


def recortar_para_red(frame, rostro):
    """Recorte de un rostro detectado en vivo, con el encuadre que espera la red."""
    return recortar_rostro(frame, rostro, cfg.MARGEN_RED, cfg.TAM_RED, cfg.DESP_Y_RED)


def caja_red_en_captura():
    """Zona (x0, y0, x1, y1) de una foto guardada por capturar_rostros.py que equivale
    al encuadre de la red. En esas fotos el rostro esta centrado y su alto mide
    TAM_RECORTE / MARGEN_RECORTE pixeles."""
    t = cfg.TAM_RECORTE
    lado = t / cfg.MARGEN_RECORTE * cfg.MARGEN_RED
    cx, cy = t / 2, t / 2 + cfg.DESP_Y_RED * lado
    return (int(round(cx - lado / 2)), int(round(cy - lado / 2)),
            int(round(cx + lado / 2)), int(round(cy + lado / 2)))


def recorte_de_captura(img):
    """Foto guardada por capturar_rostros.py (o cualquier rostro ya recortado) ->
    imagen BGR de TAM_RED x TAM_RED con el encuadre de la red."""
    if img.shape[0] == cfg.TAM_RECORTE and img.shape[1] == cfg.TAM_RECORTE:
        x0, y0, x1, y1 = caja_red_en_captura()
        img = img[y0:y1, x0:x1]
    if img.shape[:2] != (cfg.TAM_RED, cfg.TAM_RED):
        img = cv2.resize(img, (cfg.TAM_RED, cfg.TAM_RED), interpolation=cv2.INTER_AREA)
    return img


class RedRostros:
    """RostroNet exportada a ONNX, ejecutada con OpenCV (no necesita PyTorch ni GPU).
    Convierte rostros de TAM_RED x TAM_RED (BGR) en vectores de longitud 1."""

    def __init__(self, ruta=None):
        ruta = ruta or cfg.ARCHIVO_RED
        if not os.path.exists(ruta):
            raise SystemExit(f"ERROR: falta el modelo '{ruta}'. Se genera con entrenar.py.")
        self.net = cv2.dnn.readNet(ruta)

    def vectores(self, rostros, lote=32, espejo=True):
        """espejo=True suma el vector de la imagen y el de su reflejo (mas estable).
        Ojo (OpenCV 5.0): si una red ya corrio con lotes chicos (1-3 rostros) y despues
        recibe uno mucho mas grande (32 o mas), el programa se cierra. Por eso el sistema
        en vivo (hasta MAX_ROSTROS) y el mapa de calor usan cada uno su propia red."""
        salida = []
        for i in range(0, len(rostros), lote):
            x = np.stack(rostros[i:i + lote])[:, :, :, ::-1].astype(np.float32) / 127.5 - 1.0   # BGR -> RGB
            x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
            self.net.setInput(x)
            v = self.net.forward().copy()
            if espejo:
                self.net.setInput(np.ascontiguousarray(x[:, :, :, ::-1]))  # imagen en espejo
                v = v + self.net.forward()
            salida.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        return np.concatenate(salida) if salida else np.zeros((0, cfg.DIM_VECTOR), np.float32)

    def vector(self, rostro):
        return self.vectores([rostro])[0]


def mapa_oclusion(red, rostro, plantilla, parche=24, paso=8):
    """Que zonas del rostro usa la red para reconocerlo (mapa de oclusion, Zeiler y Fergus 2014).
    Se tapa un cuadrado gris en cada posicion y se mide cuanto BAJA el parecido con la
    plantilla: si al tapar los ojos el parecido cae mucho, los ojos pesan mucho.
    Devuelve un mapa de TAM_RED x TAM_RED entre 0 (no importa) y 1 (lo que mas pesa)."""
    t = rostro.shape[0]
    pos = list(range(0, t - parche + 1, paso))
    tapadas = [rostro]                         # la primera sin tapar: el parecido de base
    for y in pos:
        for x in pos:
            img = rostro.copy()
            img[y:y + parche, x:x + parche] = 128
            tapadas.append(img)
    # Lote de tamano fijo (32): OpenCV 5 falla si una misma red recibe lotes de distinto tamano
    while len(tapadas) % 32:
        tapadas.append(rostro)
    p = red.vectores(tapadas, lote=32, espejo=False) @ plantilla
    caida = p[0] - p[1:1 + len(pos) ** 2]
    suma, cuenta = np.zeros((t, t), np.float32), np.zeros((t, t), np.float32)
    for k, c in enumerate(caida):
        y, x = pos[k // len(pos)], pos[k % len(pos)]
        suma[y:y + parche, x:x + parche] += max(float(c), 0.0)
        cuenta[y:y + parche, x:x + parche] += 1
    m = suma / np.maximum(cuenta, 1)
    m = cv2.GaussianBlur(m, (0, 0), parche / 4)
    return m / m.max() if m.max() > 0 else m


def pintar_mapa(rostro, mapa, alfa=0.55):
    """Superpone el mapa de calor (azul = poco, rojo = mucho) sobre el rostro."""
    color = cv2.applyColorMap((mapa * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(rostro, 1 - alfa, color, alfa, 0)


def nitidez(img):
    """Varianza del Laplaciano: valores bajos = imagen movida o desenfocada."""
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
