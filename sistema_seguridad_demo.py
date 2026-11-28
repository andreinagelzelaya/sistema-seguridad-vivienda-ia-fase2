"""
============================================================
SISTEMA DE SEGURIDAD CON IA (v2) - VERSION DEMO CON TABLERO
============================================================
Es el MISMO sistema (usa nucleo.py: reconocimiento, verificacion y
Telegram), pero con un tablero en pantalla para presentar y grabar
el video:

  - Camara en vivo con cada rostro: nombre y parecido.
  - "Lo que ve la red": el recorte de 112 x 112 que entra a RostroNet,
    el MAPA DE CALOR de las zonas del rostro que mas pesan para
    reconocerlo, el vector de 512 numeros que sale (dibujado como una
    grilla de colores) y la barra de parecido contra el umbral.
  - Capa de verificacion: "Verificando 6/10" y cuantas rachas
    sueltas descarto el filtro.
  - Tiempos: detector, red y fotogramas por segundo.
  - Reloj con segundos (se compara con la hora de Telegram en el
    video: demuestra que es en vivo) y registro de eventos con lo
    que tardo cada envio a Telegram.

Usa 20 s de espera entre avisos (el sistema real usa 90) para que el
video no sea largo, y guarda la evidencia en evidencia_demo/.

IMPORTANTE: cierra sistema_seguridad.py antes (comparten el bot).
Teclas:  q salir | a armar/desarmar | r reiniciar | f pantalla completa | p guardar captura
La primera vez que reconoce al dueno con el mapa de calor listo, guarda sola una
captura del tablero en resultados/capturas/ (para el articulo y la presentacion).
============================================================
"""

import os
import time
import platform
import threading
from collections import deque
from datetime import datetime

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config as cfg
from comun import abrir_camara, RedRostros, mapa_oclusion, pintar_mapa
from nucleo import Sistema, mostrar
from reconocedor import partes

COOLDOWN_DEMO_S = 20
CARPETA_CAPTURAS = os.path.join("resultados", "capturas")
VENTANA = f"Sistema de Seguridad con IA v2 - {cfg.NOMBRE_DUENO}"
W, H = 1280, 720


# ==================== Colores (RGB) ====================
FONDO = (20, 23, 31)
TARJETA = (29, 33, 43)
BORDE = (45, 50, 62)
TEXTO = (232, 230, 227)
MUTE = (150, 156, 168)
VERDE = (63, 179, 127)
ROJO = (224, 82, 74)
AMBAR = (240, 163, 58)
AZUL = (91, 141, 239)
COLOR_TIPO = {"conocido": VERDE, "desconocido": ROJO, "dudoso": AMBAR, "vacio": MUTE, "aviso": AMBAR}


def bgr(c):
    return (c[2], c[1], c[0])


# ==================== Fuentes ====================
_FUENTES = {}
_CAND = {
    "normal": ["calibri.ttf", "segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"],
    "negrita": ["calibrib.ttf", "segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"],
}
_DIRS = [os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts"),
         "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/TTF", ""]


def fuente(estilo, tam):
    clave = (estilo, tam)
    if clave not in _FUENTES:
        f = None
        for nombre in _CAND[estilo]:
            for d in _DIRS:
                try:
                    f = ImageFont.truetype(os.path.join(d, nombre), tam)
                    break
                except OSError:
                    continue
            if f:
                break
        _FUENTES[clave] = f or ImageFont.load_default()
    return _FUENTES[clave]


# ==================== Mapa de calor ("que mira la red") ====================
class MapaCalor(threading.Thread):
    """Calcula en segundo plano el mapa de oclusion del rostro principal: tapa cada zona
    y mide cuanto baja el parecido con su plantilla (comun.mapa_oclusion). Tarda ~2 s,
    por eso corre en otro hilo con su propia copia de la red y no frena la camara."""

    def __init__(self, sistema):
        super().__init__(daemon=True)
        self.s = sistema
        self.red = RedRostros()
        self.imagen = None
        self.t_ultimo = 0.0

    def run(self):
        while True:
            res = self.s.ultimo_resultado
            if res and res["rostros"]:
                r = res["rostros"][0]
                plantilla = self.s.rec.plantillas.get(r["nombre"])
                if plantilla is not None:
                    try:
                        m = mapa_oclusion(self.red, r["recorte"], plantilla)
                        self.imagen, self.t_ultimo = pintar_mapa(r["recorte"], m), time.time()
                    except Exception as e:
                        print(f"Mapa de calor: {e}")
            elif time.time() - self.t_ultimo > 3:
                self.imagen = None
            time.sleep(0.3)


# ==================== Tablero ====================
class Tablero:
    CAM = (24, 84, 800, 440)          # zona de la camara
    RED = (24, 538, 800, 150)         # "lo que ve la red"
    RX, RW = 840, 416                 # columna derecha

    def __init__(self, sistema, mapa=None):
        self.s = sistema
        self.mapa = mapa
        self.eventos = deque(maxlen=9)
        self.fps = deque(maxlen=30)
        self.textos = []

    def evento(self, texto, tipo):
        self.eventos.appendleft((datetime.now().strftime("%H:%M:%S"), texto, COLOR_TIPO.get(tipo, TEXTO)))

    def envio(self, tipo, seg, ok):
        self.evento(f"Telegram {tipo}: {seg:.2f} s" + ("" if ok else " (FALLO)"), "conocido" if ok else "desconocido")

    # ---- primitivas (las figuras con OpenCV, el texto con Pillow para tener tildes)
    def t(self, x, y, s, tam=18, color=TEXTO, estilo="normal", ancla="la"):
        self.textos.append((x, y, s, tam, color, estilo, ancla))

    @staticmethod
    def caja(img, x, y, w, h, color=TARJETA, borde=BORDE, r=10):
        """Rectangulo con esquinas redondeadas y un borde de 1 px."""
        def lleno(x, y, w, h, r, c):
            cv2.rectangle(img, (x + r, y), (x + w - r, y + h), c, -1)
            cv2.rectangle(img, (x, y + r), (x + w, y + h - r), c, -1)
            for cx, cy in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)):
                cv2.circle(img, (cx, cy), r, c, -1, cv2.LINE_AA)
        if borde:
            lleno(x, y, w, h, r, bgr(borde))
            lleno(x + 1, y + 1, w - 2, h - 2, r - 1, bgr(color))
        else:
            lleno(x, y, w, h, r, bgr(color))

    def barra(self, img, x, y, w, h, frac, color, fondo=BORDE):
        cv2.rectangle(img, (x, y), (x + w, y + h), bgr(fondo), -1)
        if frac > 0:
            cv2.rectangle(img, (x, y), (x + int(w * min(frac, 1.0)), y + h), bgr(color), -1)

    # ---- dibujo
    def dibujar(self, frame, res, fps):
        img = np.full((H, W, 3), bgr(FONDO), np.uint8)
        self.textos = []
        s = self.s

        # Cabecera
        self.t(24, 18, "Sistema de seguridad con IA · v2", 28, TEXTO, "negrita")
        self.t(24, 52, "YuNet encuentra la cara  →  RostroNet (red propia, entrenada desde cero) la convierte "
                       "en un vector  →  se compara con la plantilla", 15, MUTE)
        ahora = datetime.now()
        self.t(W - 24, 14, ahora.strftime("%H:%M:%S"), 34, TEXTO, "negrita", "ra")
        self.t(W - 24, 54, ahora.strftime("%d/%m/%Y"), 15, MUTE, "normal", "ra")

        self._camara(img, frame, res)
        self._red(img, res)
        self._columna(img, res, fps)
        self.t(W - 24, H - 8, "q salir · a armar/desarmar · r reiniciar · f pantalla completa · p captura", 13, MUTE, "normal", "rs")

        # Texto con Pillow
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for x, y, txt, tam, color, estilo, ancla in self.textos:
            d.text((x, y), txt, font=fuente(estilo, tam), fill=color, anchor=ancla)
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

    def _camara(self, img, frame, res):
        x, y, w, h = self.CAM
        self.caja(img, x - 6, y - 6, w + 12, h + 12, (12, 14, 19))
        fh, fw = frame.shape[:2]
        esc = min(w / fw, h / fh)
        nw, nh = int(fw * esc), int(fh * esc)
        ox, oy = x + (w - nw) // 2, y + (h - nh) // 2
        img[oy:oy + nh, ox:ox + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        for r in res["rostros"]:
            color = COLOR_TIPO[r["tipo"]]
            x0, y0 = int(ox + r["x"] * esc), int(oy + r["y"] * esc)
            x1, y1 = int(ox + (r["x"] + r["w"]) * esc), int(oy + (r["y"] + r["h"]) * esc)
            cv2.rectangle(img, (x0, y0), (x1, y1), bgr(color), 3, cv2.LINE_AA)
            nombre = {"conocido": mostrar(r["nombre"]), "dudoso": "¿Dudoso?"}.get(r["tipo"], "Desconocido")
            etiqueta = f"{nombre}  {r['parecido']:.2f}"
            ancho = int(fuente("negrita", 18).getlength(etiqueta)) + 14
            yb = max(y0 - 30, oy)
            cv2.rectangle(img, (x0, yb), (x0 + ancho, yb + 28), bgr(color), -1)
            self.t(x0 + 7, yb + 4, etiqueta, 18, (255, 255, 255), "negrita")
        if not self.s.avisos_activos():
            self.t(x + 14, y + 12, "Avisos en pausa: registra pero no avisa", 18, AMBAR, "negrita")

    def _red(self, img, res):
        x, y, w, h = self.RED
        self.caja(img, x, y, w, h)
        self.t(x + 16, y + 10, "Lo que ve la red", 17, TEXTO, "negrita")
        if not res["rostros"]:
            self.t(x + 16, y + 60, "Sin rostro en la imagen: no se ejecuta la red.", 16, MUTE)
            return
        r = res["rostros"][0]
        # 1. recorte de entrada (112 x 112 x 3 = matriz de 37 632 numeros)
        rec = cv2.resize(r["recorte"], (100, 100), interpolation=cv2.INTER_AREA)
        img[y + 36:y + 136, x + 16:x + 116] = rec
        self.t(x + 16, y + 137, "entrada 112×112×3", 12, MUTE)
        # 2. mapa de calor: que zonas pesan mas para reconocerlo (se calcula en otro hilo)
        mapa = self.mapa.imagen if self.mapa else None
        if mapa is not None:
            img[y + 36:y + 136, x + 124:x + 224] = cv2.resize(mapa, (100, 100), interpolation=cv2.INTER_AREA)
            self.t(x + 124, y + 137, "qué mira la red", 12, MUTE)
        else:
            cv2.rectangle(img, (x + 124, y + 36), (x + 224, y + 136), bgr(BORDE), 1)
            self.t(x + 174, y + 80, "calculando…", 12, MUTE, "normal", "ma")
        self.t(x + 230, y + 70, "→", 24, MUTE)
        # 2. vector de 512 como grilla de 16 x 32
        v = r["vector"]
        z = np.clip(v / (3 * (v.std() + 1e-8)), -1, 1).reshape(16, 32)
        rojo, azul, blanco = np.array(bgr(ROJO), float), np.array(bgr(AZUL), float), np.array((40, 36, 32), float)
        col = np.where(z[..., None] > 0, blanco + z[..., None] * (rojo - blanco),
                       blanco - z[..., None] * (azul - blanco)).astype(np.uint8)
        gx, gy = x + 256, y + 36
        img[gy:gy + 96, gx:gx + 288] = cv2.resize(col, (288, 96), interpolation=cv2.INTER_NEAREST)
        self.t(gx, y + 136, "salida: vector de 512 números", 14, MUTE)
        # 3. parecido contra el umbral
        px, pw = x + 568, 216
        nombre = mostrar(r["nombre"])
        self.t(px, y + 36, f"Parecido con {nombre}", 15, MUTE)
        self.t(px, y + 54, f"{r['parecido']:.2f}", 34, COLOR_TIPO[r["tipo"]], "negrita")
        by = y + 102
        u, m = cfg.UMBRAL_PARECIDO, cfg.MARGEN_DUDA
        self.barra(img, px, by, pw, 14, 0, BORDE)
        cv2.rectangle(img, (px + int(pw * max(u - m, 0)), by), (px + int(pw * u), by + 14), bgr((70, 60, 40)), -1)
        self.barra(img, px, by + 4, pw, 6, max(r["parecido"], 0), COLOR_TIPO[r["tipo"]], BORDE)
        ux = px + int(pw * u)
        cv2.line(img, (ux, by - 6), (ux, by + 20), bgr(TEXTO), 2)
        self.t(ux, by + 22, f"umbral {u:.2f}", 13, MUTE, "normal", "ma")

    def _columna(self, img, res, fps):
        s = self.s
        x, w = self.RX, self.RW
        # Estado
        y = 84
        self.caja(img, x, y, w, 74)
        if not s.armado:
            est, col = "DESARMADO", AMBAR
        elif not s.avisos_activos():
            est, col = f"SILENCIO hasta {datetime.fromtimestamp(s.silencio_hasta):%H:%M}", AMBAR
        else:
            est, col = "ARMADO", VERDE
        cv2.circle(img, (x + 24, y + 26), 7, bgr(col), -1, cv2.LINE_AA)
        self.t(x + 40, y + 14, est, 20, col, "negrita")
        tg = "Telegram conectado" if s.bot.activo else "Telegram desactivado (falta secretos.py)"
        self.t(x + 16, y + 46, tg, 15, MUTE)

        # Decision y verificacion
        y = 172
        self.caja(img, x, y, w, 176)
        self.t(x + 16, y + 10, "Decisión del fotograma", 15, MUTE)
        tipo = res["tipo"]
        grande = {"conocido": mostrar((res["nombre"] or "")), "desconocido": "DESCONOCIDO",
                  "dudoso": "Dudoso", "vacio": "Entrada vacía"}[tipo]
        self.t(x + 16, y + 30, grande, 32, COLOR_TIPO[tipo], "negrita")
        if tipo != "vacio":
            self.t(x + w - 16, y + 40, f"{res['parecido']:.2f}", 22, COLOR_TIPO[tipo], "negrita", "ra")
        n, total = min(res["contador"], cfg.FRAMES_CONFIRMA), cfg.FRAMES_CONFIRMA
        tipo_prev, _ = partes(res["previa"])
        self.t(x + 16, y + 80, f"Verificando {n}/{total} fotogramas seguidos", 15, TEXTO)
        paso = (w - 32) / total
        for i in range(total):
            c = COLOR_TIPO.get(tipo_prev, MUTE) if i < n else BORDE
            cv2.rectangle(img, (int(x + 16 + i * paso), y + 104), (int(x + 16 + (i + 1) * paso) - 4, y + 118),
                          bgr(c), -1)
        ct, cn = partes(res["confirmada"])
        conf = {"conocido": mostrar((cn or "")), "desconocido": "Desconocido",
                "vacio": "Entrada vacía", None: "—"}.get(ct, "—")
        self.t(x + 16, y + 128, f"Confirmado: {conf}", 15, COLOR_TIPO.get(ct, MUTE), "negrita")
        self.t(x + 16, y + 150, f"Rachas sueltas descartadas por el filtro: {res['descartados']}", 14, MUTE)

        # Rendimiento
        y = 362
        self.caja(img, x, y, w, 62)
        cols = [("Detector", f"{res['ms_detector']:.0f} ms"), ("RostroNet", f"{res['ms_red']:.0f} ms"),
                ("Velocidad", f"{fps:.1f} FPS")]
        for i, (a, b) in enumerate(cols):
            cx = x + 16 + i * (w - 32) // 3
            self.t(cx, y + 10, a, 14, MUTE)
            self.t(cx, y + 28, b, 20, TEXTO, "negrita")

        # Eventos
        y = 438
        self.caja(img, x, y, w, 250)
        self.t(x + 16, y + 10, "Eventos", 15, MUTE)
        for i, (hora, txt, col) in enumerate(self.eventos):
            yy = y + 36 + i * 24
            self.t(x + 16, yy, hora, 15, MUTE)
            self.t(x + 90, yy, txt[:44], 15, col)


def main():
    tablero = None
    sistema = Sistema(carpeta="evidencia_demo", cooldown=COOLDOWN_DEMO_S,
                      al_evento=lambda t, tipo: tablero and tablero.evento(t, tipo),
                      al_enviar=lambda tipo, seg, ok: tablero and tablero.envio(tipo, seg, ok))
    mapa = MapaCalor(sistema)
    mapa.start()
    tablero = Tablero(sistema, mapa)
    cap = abrir_camara()
    if cap is None:
        raise SystemExit("ERROR: no se pudo abrir la camara (¿sistema_seguridad.py sigue abierto?).")
    sistema.iniciar("✅ Demo del sistema v2 iniciada. Usa los botones o /ayuda.")
    tablero.evento("Sistema iniciado", "conocido")

    cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(VENTANA, W, H)
    completa = False
    auto_guardada = False
    t_prev = time.perf_counter()

    def guardar(img, nombre):
        os.makedirs(CARPETA_CAPTURAS, exist_ok=True)
        ruta = os.path.join(CARPETA_CAPTURAS, f"{nombre}_{datetime.now():%Y%m%d_%H%M%S}.png")
        cv2.imwrite(ruta, img)
        tablero.evento(f"Captura guardada: {os.path.basename(ruta)}", "aviso")
        print(f"Captura guardada en {ruta}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                sistema.sin_imagen()
                time.sleep(0.05)
                continue
            res = sistema.procesar(frame)
            t = time.perf_counter()
            tablero.fps.append(1.0 / max(t - t_prev, 1e-6))
            t_prev = t
            vista = tablero.dibujar(frame, res, float(np.mean(tablero.fps)))
            cv2.imshow(VENTANA, vista)
            if (not auto_guardada and res["tipo"] == "conocido" and mapa.imagen is not None
                    and str(res["confirmada"]).startswith("conocido")):
                guardar(vista, "tablero_auto")
                auto_guardada = True

            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("f"):
                completa = not completa
                cv2.setWindowProperty(VENTANA, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if completa else cv2.WINDOW_NORMAL)
            elif k == ord("a"):
                sistema.armado = not sistema.armado
                sistema.silencio_hasta = 0.0
                tablero.evento("Sistema ARMADO" if sistema.armado else "Sistema DESARMADO", "aviso")
                sistema.bot.texto("🔔 Sistema ARMADO." if sistema.armado else "🔕 Sistema DESARMADO.")
            elif k == ord("p"):
                guardar(vista, "tablero")
            elif k == ord("r"):
                sistema.verif.reiniciar()
                sistema.ultima_alerta.clear()
                tablero.evento("Verificación reiniciada", "aviso")
            if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        sistema.log("sistema", "demo detenida")
    print("Demo detenida.")


if __name__ == "__main__":
    main()
