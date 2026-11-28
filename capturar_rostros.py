"""
============================================================
PASO 1 - CAPTURAR ROSTROS PARA ENTRENAR
============================================================
Abre la camara, detecta el rostro, lo recorta y guarda las fotos en:

    datos/rostros/<persona>/<sesion>/0001.jpg ...

Una SESION es una condicion distinta: con lentes, sin lentes, otra
polera, gorra, de dia, de noche... Mientras mas sesiones variadas,
mejor aprende la red que eres tu aunque cambies de aspecto.

Uso:
    python capturar_rostros.py --persona andrei --sesion lentes_noche
    python capturar_rostros.py --persona andrei --sesion sin_lentes_dia --n 200
    python capturar_rostros.py --persona diego  --sesion gorra

Antes de guardar hay una cuenta regresiva de 10 s (--espera) para ponerse en su lugar.
Teclas:  ESPACIO = pausar/seguir (o empezar ya)   q = terminar

Solo se guardan fotos buenas: rostro bien detectado, grande, nitido
y distinto de la foto anterior (para no llenar de duplicados).
============================================================
"""

import os
import re
import sys
import time
import argparse

import cv2
import numpy as np

import config as cfg
from comun import abrir_camara, DetectorRostros, recortar_rostro, nitidez

VENTANA = "Captura de rostros (v2)"
GUIA = [
    "Mira de frente a la camara",
    "Gira la cabeza despacio a la IZQUIERDA",
    "Gira la cabeza despacio a la DERECHA",
    "Mira un poco hacia ARRIBA",
    "Mira un poco hacia ABAJO",
    "ACERCATE a la camara",
    "ALEJATE (como al entrar por la puerta)",
    "Muevete natural: habla, sonrie, serio",
]


def texto(img, t, y, escala=0.65, color=(255, 255, 255), grosor=2):
    cv2.putText(img, t, (16, y), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor + 3, cv2.LINE_AA)
    cv2.putText(img, t, (16, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def limpio(s):
    s = re.sub(r"[^a-z0-9_-]+", "_", s.strip().lower())
    return s.strip("_")


def main():
    ap = argparse.ArgumentParser(description="Captura rostros recortados para entrenar.")
    ap.add_argument("--persona", required=True, help="nombre de la persona (ej. andrei, diego)")
    ap.add_argument("--sesion", required=True, help="condicion de la toma (ej. lentes_noche)")
    ap.add_argument("--n", type=int, default=150, help="fotos a guardar en esta sesion (150)")
    ap.add_argument("--espera", type=int, default=10,
                    help="segundos de cuenta regresiva antes de empezar a guardar (10)")
    ap.add_argument("--min-px", type=int, default=cfg.CAPTURA_ROSTRO_MIN_PX,
                    help=f"ancho minimo del rostro en pixeles ({cfg.CAPTURA_ROSTRO_MIN_PX}); "
                         "mas bajo para una sesion de rostros lejanos")
    a = ap.parse_args()

    persona, sesion = limpio(a.persona), limpio(a.sesion)
    if not persona or not sesion:
        sys.exit("ERROR: --persona y --sesion deben tener letras o numeros.")
    carpeta = os.path.join(cfg.CARPETA_DATOS, persona, sesion)
    os.makedirs(carpeta, exist_ok=True)
    ya = [f for f in os.listdir(carpeta) if f.lower().endswith(".jpg")]
    inicio = max([int(m.group()) for f in ya if (m := re.match(r"\d+", f))], default=0)
    if ya:
        print(f"La sesion ya tenia {len(ya)} fotos: se agregan a continuacion.")

    detector = DetectorRostros()
    cap = abrir_camara()
    if cap is None:
        sys.exit("ERROR: no se pudo abrir la camara (cierra otros programas que la usen).")
    cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL)

    rol = "DUENO" if persona == cfg.DUENO.lower() else "otra persona"
    guardadas, pausa, ultimo_t, ultima_mini, motivo = 0, False, 0.0, None, ""
    empieza = time.time() + max(0, a.espera)      # cuenta regresiva para ponerse en su lugar
    while guardadas < a.n:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        vista = frame.copy()
        rostros = detector.detectar(frame)

        if len(rostros) == 0:
            motivo = "No veo ningun rostro"
        elif len(rostros) > 1 and rostros[1]["w"] > 0.6 * rostros[0]["w"]:
            motivo = "Hay mas de una persona: que quede solo una"
        else:
            r = rostros[0]
            x, y, w, h = (int(v) for v in (r["x"], r["y"], r["w"], r["h"]))
            bueno = False
            if r["conf"] < cfg.CAPTURA_CONF_MIN:
                motivo = f"Rostro poco claro ({r['conf']:.0%})"
            elif r["w"] < a.min_px:
                motivo = f"Muy lejos ({int(r['w'])} px, minimo {a.min_px}): acercate un poco"
            else:
                recorte = recortar_rostro(frame, r)
                mini = cv2.resize(cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32)
                if nitidez(recorte) < cfg.CAPTURA_NITIDEZ_MIN:
                    motivo = "Imagen movida: mas despacio"
                elif ultima_mini is not None and np.abs(mini - ultima_mini).mean() < cfg.CAPTURA_CAMBIO_MIN:
                    motivo = "Igual a la anterior: muevete un poco"
                else:
                    bueno, motivo = True, ""
                    if (not pausa and time.time() >= empieza
                            and time.time() - ultimo_t >= cfg.CAPTURA_INTERVALO_S):
                        guardadas += 1
                        cv2.imwrite(os.path.join(carpeta, f"{inicio + guardadas:04d}.jpg"), recorte,
                                    [cv2.IMWRITE_JPEG_QUALITY, 95])
                        ultimo_t, ultima_mini = time.time(), mini
            cv2.rectangle(vista, (x, y), (x + w, y + h), (80, 200, 80) if bueno else (60, 160, 255), 2)

        paso = GUIA[min(len(GUIA) - 1, guardadas * len(GUIA) // max(a.n, 1))]
        texto(vista, f"{persona} ({rol})  -  sesion: {sesion}", 28, 0.6, (0, 220, 255))
        texto(vista, f"Guardadas: {guardadas}/{a.n}", 58, 0.8)
        texto(vista, paso, 90, 0.7, (120, 255, 120))
        falta = empieza - time.time()
        if falta > 0:
            texto(vista, f"Ponte en tu lugar: empieza en {int(falta) + 1} s (ESPACIO = ya)", 122, 0.8, (0, 200, 255))
        elif pausa:
            texto(vista, "EN PAUSA (ESPACIO para seguir)", 122, 0.7, (0, 200, 255))
        elif motivo:
            texto(vista, motivo, 122, 0.6, (80, 160, 255))
        ancho = vista.shape[1] - 32
        cv2.rectangle(vista, (16, vista.shape[0] - 24), (16 + ancho, vista.shape[0] - 12), (60, 60, 60), -1)
        cv2.rectangle(vista, (16, vista.shape[0] - 24),
                      (16 + int(ancho * guardadas / max(a.n, 1)), vista.shape[0] - 12), (80, 200, 80), -1)
        cv2.imshow(VENTANA, vista)

        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord(" "):
            if time.time() < empieza:
                empieza = time.time()          # ESPACIO durante la cuenta: empezar ya
            else:
                pausa = not pausa
        try:
            if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

    cap.release()
    cv2.destroyAllWindows()
    total = len([f for f in os.listdir(carpeta) if f.lower().endswith(".jpg")])
    print(f"\nListo: {guardadas} fotos nuevas. La sesion '{sesion}' de '{persona}' tiene {total}.")
    print(f"Carpeta: {carpeta}")


if __name__ == "__main__":
    main()
