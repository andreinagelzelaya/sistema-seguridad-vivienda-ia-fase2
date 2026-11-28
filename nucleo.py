"""
============================================================
NUCLEO DEL SISTEMA (v2): Telegram, avisos, historial y comandos
============================================================
Lo comparten sistema_seguridad.py (corre en la casa, sin ventana)
y sistema_seguridad_demo.py (con tablero, para presentar). Asi los
dos se comportan exactamente igual.

Que hace con cada fotograma (Sistema.procesar):
  - Reconoce los rostros (reconocedor.py) y pasa la etiqueta por la
    capa de verificacion (FRAMES_CONFIRMA fotogramas seguidos).
  - Conocido confirmado   -> "Bienvenido <nombre>" por Telegram.
  - Desconocido confirmado -> foto con botones "Es conocido" /
    "Desconocido" y un clip guardado con los segundos de ANTES y
    DESPUES de la deteccion. Si se pulsa "Desconocido" se manda ese
    clip y ademas un video en vivo de SEGUNDOS_VIDEO_EVIDENCIA.
  - Si se pulsa "Es conocido", el bot pregunta el nombre. Con las caras
    de esa persona que aparecen en el clip se arma su plantilla y desde
    ese momento se la saluda por su nombre, SIN reentrenar la red
    (/conocidos para ver la lista, /olvidar <nombre> para borrarla).
  - Avisa si la camara queda tapada o deja de mandar imagen.
  - Todo queda en historial.csv (registro de visitas).

La v2 NO tiene monitor de red WiFi (se quito a pedido del ingeniero).
Telegram se mantiene completo.
============================================================
"""

import os
import re
import json
import time
import queue
import shutil
import threading
import unicodedata
from collections import deque
from datetime import datetime, date, timedelta

import cv2
import numpy as np
import requests

import config as cfg
from comun import recortar_rostro, nitidez
from reconocedor import Reconocedor, Verificador, partes, leer_registrados, guardar_registrados

ARCHIVO_HISTORIAL = "historial.csv"
FPS_VIDEO = 10


# ==================== Telegram ====================
class Telegram:
    """Envia por una cola en otro hilo: la camara nunca se frena esperando a Telegram."""

    def __init__(self, avisar=print, al_enviar=None):
        self.avisar = avisar
        self.al_enviar = al_enviar          # funcion(tipo, segundos, ok) para el tablero del demo
        try:
            import secretos
            self.token, self.chat = str(secretos.TOKEN), str(secretos.CHAT_ID)
        except ImportError:
            self.token = self.chat = ""
        self.activo = bool(self.token) and "PON_AQUI" not in self.token
        if not self.activo:
            avisar("AVISO: falta secretos.py (copia secretos_ejemplo.py). Telegram DESACTIVADO.")
        self.api = f"https://api.telegram.org/bot{self.token}"
        self.sesion = requests.Session()
        self.cola = queue.Queue()
        threading.Thread(target=self._trabajar, daemon=True).start()

    # ---- envio
    def _trabajar(self):
        while True:
            tipo, metodo, datos, archivo, campo, extra = self.cola.get()
            t = time.perf_counter()
            ok = False
            try:
                if archivo:
                    with open(archivo, "rb") as f:
                        r = self.sesion.post(f"{self.api}/{metodo}", data=datos,
                                             files={campo: f}, timeout=120)
                else:
                    r = self.sesion.post(f"{self.api}/{metodo}", json=datos, timeout=20)
                ok = r.status_code == 200 and r.json().get("ok", False)
                if not ok:
                    self.avisar(f"Telegram rechazo {metodo}: {r.text[:200]}")
            except Exception as e:
                self.avisar(f"Error Telegram ({metodo}): {e}")
            seg = time.perf_counter() - t
            if self.al_enviar:
                self.al_enviar(tipo, seg, ok)
            if extra:
                extra(ok)

    def _poner(self, tipo, metodo, datos, archivo=None, campo=None, despues=None):
        if self.activo:
            self.cola.put((tipo, metodo, datos, archivo, campo, despues))

    def texto(self, t, teclado=None):
        datos = {"chat_id": self.chat, "text": t}
        if teclado:
            datos["reply_markup"] = teclado
        self._poner("texto", "sendMessage", datos)

    def foto(self, ruta, caption="", botones=None):
        datos = {"chat_id": self.chat, "caption": caption}
        if botones:
            datos["reply_markup"] = json.dumps({"inline_keyboard": [botones]})
        self._poner("foto", "sendPhoto", datos, ruta, "photo")

    def video(self, ruta, caption=""):
        self._poner("video", "sendVideo", {"chat_id": self.chat, "caption": caption}, ruta, "video")

    def documento(self, ruta, caption=""):
        self._poner("documento", "sendDocument", {"chat_id": self.chat, "caption": caption},
                    ruta, "document")

    # ---- recepcion
    def escuchar(self, al_comando, al_boton):
        if self.activo:
            threading.Thread(target=self._escuchar, args=(al_comando, al_boton), daemon=True).start()

    def _escuchar(self, al_comando, al_boton):
        offset = None
        try:   # ignora lo que se mando mientras el sistema estaba apagado
            r = self.sesion.get(f"{self.api}/getUpdates", timeout=10).json()
            if r.get("result"):
                offset = r["result"][-1]["update_id"] + 1
        except Exception:
            pass
        avisado_409 = False
        while True:
            try:
                r = self.sesion.get(f"{self.api}/getUpdates",
                                    params={"offset": offset, "timeout": 20}, timeout=30)
                if r.status_code == 409:
                    if not avisado_409:
                        self.avisar("ERROR 409: otro programa esta usando el mismo bot. Cierralo.")
                        avisado_409 = True
                    time.sleep(5)
                    continue
                datos = r.json()
            except Exception:
                time.sleep(2)
                continue
            for upd in datos.get("result", []):
                offset = upd["update_id"] + 1
                cq = upd.get("callback_query")
                msg = cq["message"] if cq else upd.get("message", {})
                if str(msg.get("chat", {}).get("id")) != self.chat:
                    continue      # solo obedece al chat del dueno
                try:
                    if cq:
                        self.sesion.post(f"{self.api}/answerCallbackQuery",
                                         json={"callback_query_id": cq["id"]}, timeout=10)
                        al_boton(cq.get("data", ""))
                    elif msg.get("text"):
                        al_comando(msg["text"])
                except Exception as e:
                    self.avisar(f"Error atendiendo Telegram: {e}")


TECLADO = {"keyboard": [["📸 Foto", "🎥 Video"],
                        ["🗒️ Historial", "📅 Resumen"],
                        ["🔔 Armar", "🔇 Desarmar", "🔕 Silencio 1h"],
                        ["👥 Conocidos", "❓ Ayuda"]], "resize_keyboard": True}
BOTONES = {"📸 Foto": "/foto", "🎥 Video": "/video", "🗒️ Historial": "/historial",
           "📅 Resumen": "/resumen", "🔔 Armar": "/armar", "🔇 Desarmar": "/desarmar",
           "🔕 Silencio 1h": "/silencio 1h", "👥 Conocidos": "/conocidos", "❓ Ayuda": "/ayuda"}
AYUDA = ("🛡️ Comandos del sistema (v2)\n\n"
         "/foto — foto en vivo de la entrada\n"
         "/video — video en vivo de 5 s\n"
         "/historial — ultimos 10 eventos\n"
         "/resumen · /semana — resumen del dia o de 7 dias\n"
         "/exportar — historial completo en CSV\n"
         "/armar · /desarmar — activar o apagar los avisos\n"
         "/silencio 2h — silenciar por un tiempo (30m, 2h)\n"
         "/conocidos — personas que el sistema saluda\n"
         "/olvidar nombre — borrar a una persona registrada\n"
         "/ayuda — este menu\n\n"
         "Para registrar a alguien: cuando llegue el aviso de desconocido, "
         "aprieta «Es conocido» y escribe su nombre.")


def mostrar(nombre):
    """'jose_luis' -> 'Jose Luis' (para mostrar)."""
    return (nombre or "").replace("_", " ").title()


def nombre_limpio(texto):
    """'José Luis' -> 'jose_luis' (nombre de carpeta seguro)."""
    t = unicodedata.normalize("NFKD", texto.strip().lower()).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_")[:30]


def parse_tiempo(s):
    """'2h' -> 120, '30m' -> 30, '45' -> 45 (minutos)."""
    s = s.lower().strip()
    try:
        if s.endswith("h"):
            return int(float(s[:-1]) * 60)
        if s.endswith("m"):
            return int(s[:-1])
        return int(s)
    except ValueError:
        return 0


# ==================== Sistema ====================
class Sistema:
    def __init__(self, carpeta="evidencia", cooldown=None, avisar=print, al_evento=None,
                 al_enviar=None):
        self.avisar = avisar
        self.al_evento = al_evento or (lambda texto, tipo: None)   # tablero del demo
        self.carpeta = carpeta
        os.makedirs(carpeta, exist_ok=True)
        self.cooldown = cfg.COOLDOWN_CAM_S if cooldown is None else cooldown

        self.rec = Reconocedor(avisar=avisar)
        self.verif = Verificador()
        self.bot = Telegram(avisar=avisar, al_enviar=al_enviar)

        self.lock = threading.Lock()
        self.ultimo = None                     # ultimo fotograma (para /foto y /video)
        self.ultimo_resultado = None
        self.buffer = deque()                  # (t, fotograma) de los ultimos segundos
        self.armado = True
        self.silencio_hasta = 0.0
        self.ultima_alerta = {}                # clave -> hora del ultimo aviso (espera por persona)
        self.alertas = {}                      # id -> ruta del clip de esa deteccion
        self.caras = deque()                   # (t, recorte 256, vector) de rostros NO reconocidos
        self.t_cara = 0.0
        self.caras_alerta = {}                 # id -> caras del clip, para registrar a la persona
        self.pendiente = None                  # (id_alerta, hora) esperando el nombre por Telegram
        self.historial = self._leer_historial(dias=7)

        self.t_tapada = None
        self.aviso_tapada = False
        self.t_sin_imagen = None
        self.aviso_sin_imagen = False

    # ---- estado
    def avisos_activos(self):
        return self.armado and time.time() >= self.silencio_hasta

    def iniciar(self, mensaje="✅ Sistema de seguridad v2 iniciado. Usa los botones o /ayuda."):
        self.bot.escuchar(self.comando, self.boton)
        self.bot.texto(mensaje, TECLADO)
        threading.Thread(target=self._hilo_resumen, daemon=True).start()
        self.log("sistema", "inicio")

    # ---- historial
    def _leer_historial(self, dias):
        limite = datetime.now() - timedelta(days=dias)
        eventos = []
        try:
            with open(ARCHIVO_HISTORIAL, encoding="utf-8") as f:
                for linea in f:
                    p = linea.rstrip("\n").split(",", 2)
                    if len(p) == 3:
                        try:
                            t = datetime.strptime(p[0], "%Y-%m-%d %H:%M:%S")
                        except ValueError:
                            continue
                        if t >= limite:
                            eventos.append({"t": t, "tipo": p[1], "detalle": p[2]})
        except FileNotFoundError:
            pass
        return eventos

    def log(self, tipo, detalle):
        ahora = datetime.now()
        with self.lock:
            self.historial.append({"t": ahora, "tipo": tipo, "detalle": detalle})
        try:
            with open(ARCHIVO_HISTORIAL, "a", encoding="utf-8") as f:
                f.write(f"{ahora:%Y-%m-%d %H:%M:%S},{tipo},{detalle.replace(',', ' ')}\n")
        except OSError:
            pass

    def _resumen(self, eventos, titulo):
        llegadas = {}
        for e in eventos:
            if e["tipo"] == "camara" and e["detalle"] != "Desconocido":
                llegadas[e["detalle"]] = llegadas.get(e["detalle"], 0) + 1
        desc = sum(1 for e in eventos if e["tipo"] == "camara" and e["detalle"] == "Desconocido")
        conf = sum(1 for e in eventos if e["tipo"] == "respuesta" and e["detalle"] == "DESCONOCIDO")
        okc = sum(1 for e in eventos if e["tipo"] == "respuesta" and e["detalle"] == "conocido")
        cam = sum(1 for e in eventos if e["tipo"] == "camara_aviso")
        lineas = [titulo]
        lineas += [f"👤 Llegadas de {mostrar(n)}: {k}" for n, k in sorted(llegadas.items())] or \
                  ["👤 Llegadas de conocidos: 0"]
        lineas += [f"⚠️ Personas desconocidas detectadas: {desc}",
                   f"   ✅ marcadas como conocidas: {okc}",
                   f"   🚨 confirmadas como desconocidas: {conf}",
                   f"📷 Avisos de camara: {cam}",
                   f"Eventos totales: {len(eventos)}"]
        return "\n".join(lineas)

    def resumen_dia(self):
        with self.lock:
            hoy = [e for e in self.historial if e["t"].date() == date.today()]
        return self._resumen(hoy, f"📊 Resumen del dia ({date.today():%d/%m})")

    def resumen_semana(self):
        return self._resumen(self._leer_historial(dias=7), "📅 Resumen de los ultimos 7 dias")

    def _hilo_resumen(self):
        ultimo_dia = ultimo_sem = None
        while True:
            ahora = datetime.now()
            if ahora.hour == cfg.HORA_RESUMEN:
                if ultimo_dia != date.today():
                    self.bot.texto(self.resumen_dia())
                    ultimo_dia = date.today()
                if ahora.weekday() == 6 and ultimo_sem != date.today():
                    self.bot.texto(self.resumen_semana())
                    ultimo_sem = date.today()
            time.sleep(30)

    # ---- imagenes y videos
    def fotograma(self):
        with self.lock:
            return None if self.ultimo is None else self.ultimo.copy()

    def _ruta(self, ext, sufijo=""):
        return os.path.join(self.carpeta, f"{datetime.now():%Y%m%d_%H%M%S}{sufijo}.{ext}")

    def marcar(self, frame, resultado=None, nota=""):
        """Fotograma con la hora, los rostros y una nota (para fotos de Telegram)."""
        f = frame.copy()
        for r in (resultado or {}).get("rostros", []):
            color = {"conocido": (80, 170, 60), "dudoso": (0, 200, 255)}.get(r["tipo"], (40, 40, 220))
            x, y, w, h = (int(v) for v in (r["x"], r["y"], r["w"], r["h"]))
            cv2.rectangle(f, (x, y), (x + w, y + h), color, 2)
            nombre = mostrar(r["nombre"]) if r["tipo"] == "conocido" else "?"
            cv2.putText(f, f"{nombre} {r['parecido']:.2f}", (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        for i, t in enumerate([f"{datetime.now():%Y-%m-%d %H:%M:%S}", nota]):
            if t:
                cv2.putText(f, t, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(f, t, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 255) if i == 0 else (60, 60, 255), 2, cv2.LINE_AA)
        return f

    def guardar_foto(self, frame, resultado=None, nota=""):
        ruta = self._ruta("jpg")
        cv2.imwrite(ruta, self.marcar(frame, resultado, nota))
        return ruta

    @staticmethod
    def _escribir_video(ruta, cuadros):
        """cuadros = [(t, fotograma)] -> mp4 a FPS_VIDEO, muestreado por tiempo."""
        if not cuadros:
            return None
        h, w = cuadros[0][1].shape[:2]
        out = cv2.VideoWriter(ruta, cv2.VideoWriter_fourcc(*"mp4v"), FPS_VIDEO, (w, h))
        t, fin, i = cuadros[0][0], cuadros[-1][0], 0
        while t <= fin:
            while i + 1 < len(cuadros) and cuadros[i + 1][0] <= t:
                i += 1
            out.write(cuadros[i][1])
            t += 1.0 / FPS_VIDEO
        out.release()
        return ruta

    def grabar_video(self, segundos):
        """Video en vivo de los proximos `segundos` (bloquea: llamar desde un hilo)."""
        cuadros, fin = [], time.time() + segundos
        while time.time() < fin:
            f = self.fotograma()
            if f is not None:
                cuadros.append((time.time(), f))
            time.sleep(1.0 / FPS_VIDEO)
        return self._escribir_video(self._ruta("mp4"), cuadros)

    def _grabar_clip(self, id_alerta, antes):
        """Clip de la deteccion: los segundos previos (del buffer) + los siguientes."""
        inicio = time.time() - cfg.SEGUNDOS_CLIP_ANTES
        cuadros, fin = list(antes), time.time() + cfg.SEGUNDOS_CLIP_DESPUES
        while time.time() < fin:
            f = self.fotograma()
            if f is not None:
                cuadros.append((time.time(), f))
            time.sleep(1.0 / FPS_VIDEO)
        # caras de la persona no reconocida durante el clip (para registrarla si es conocida)
        with self.lock:
            caras = [c for c in self.caras if c[0] >= inicio]
        if len(caras) > cfg.REGISTRO_MAX_FOTOS:
            caras = [caras[int(i)] for i in np.linspace(0, len(caras) - 1, cfg.REGISTRO_MAX_FOTOS)]
        self.caras_alerta[id_alerta] = caras
        self.alertas[id_alerta] = self._escribir_video(self._ruta("mp4", "_deteccion"), cuadros)

    # ---- fotogramas
    def procesar(self, frame):
        """Llamar con cada fotograma de la camara. Devuelve el resultado del reconocedor
        con 'contador', 'confirmada' y 'descartados' (para el tablero del demo)."""
        ahora = time.time()
        with self.lock:
            self.ultimo = frame
            self.buffer.append((ahora, frame))
            while self.buffer and ahora - self.buffer[0][0] > cfg.SEGUNDOS_CLIP_ANTES:
                self.buffer.popleft()
        self._vigilar_imagen(frame)
        self.t_sin_imagen = None
        if self.aviso_sin_imagen:
            self.aviso_sin_imagen = False
            self._aviso_camara("📷 La camara volvio a mandar imagen.")

        res = self.rec.analizar(frame)
        self._guardar_cara(frame, res, ahora)
        clave = self.verif.actualizar(res["tipo"], res["nombre"])
        if clave:
            self._actuar(clave, frame, res)
        res.update(contador=self.verif.contador, previa=self.verif.previa,
                   confirmada=self.verif.confirmada, descartados=self.verif.descartados)
        self.ultimo_resultado = res
        return res

    def _guardar_cara(self, frame, res, ahora):
        """Guarda (cada 0,2 s) la cara mas grande que NO fue reconocida: si despues el dueno
        dice "Es conocido", con estas caras se arma la plantilla de esa persona."""
        if ahora - self.t_cara < 0.2:
            return
        otros = [r for r in res["rostros"] if r["tipo"] != "conocido" and r["conf"] >= 0.85]
        if otros:
            r = max(otros, key=lambda r: r["w"])
            rec = recortar_rostro(frame, r)
            if nitidez(rec) >= cfg.CAPTURA_NITIDEZ_MIN * 0.5:
                self.t_cara = ahora
                with self.lock:
                    self.caras.append((ahora, rec, r["vector"]))
        with self.lock:
            while self.caras and ahora - self.caras[0][0] > 15:
                self.caras.popleft()

    def _actuar(self, clave, frame, res):
        tipo, nombre = partes(clave)
        if tipo == "vacio":
            self.al_evento("Entrada vacia", "vacio")
            return
        if time.time() - self.ultima_alerta.get(clave, 0) < self.cooldown:
            self.verif.rechazar()        # se vuelve a intentar cuando pase la espera
            return
        self.ultima_alerta[clave] = time.time()
        activo = self.avisos_activos()

        if tipo == "conocido":
            self.log("camara", nombre)
            texto = (f"👋 ¡Bienvenido {cfg.NOMBRE_DUENO}!" if nombre == cfg.DUENO.lower()
                     else f"👋 Llegó {mostrar(nombre)}")
            self.al_evento(f"{mostrar(nombre)} reconocido ({res['parecido']:.2f})", "conocido")
            if activo:
                self.bot.texto(f"{texto}\nParecido: {res['parecido']:.2f} · {datetime.now():%H:%M:%S}")
        else:
            self.log("camara", "Desconocido")
            self.al_evento(f"Desconocido ({res['parecido']:.2f})", "desconocido")
            id_alerta = datetime.now().strftime("%Y%m%d%H%M%S")
            with self.lock:
                antes = list(self.buffer)
            threading.Thread(target=self._grabar_clip, args=(id_alerta, antes), daemon=True).start()
            if activo:
                ruta = self.guardar_foto(frame, res, "Persona desconocida")
                self.bot.foto(ruta, f"⚠️ Persona DESCONOCIDA en la entrada.\n"
                                    f"Parecido con conocidos: {res['parecido']:.2f} "
                                    f"(umbral {cfg.UMBRAL_PARECIDO:.2f})\n¿La reconoces?",
                              [{"text": "✅ Es conocido", "callback_data": f"ok:{id_alerta}"},
                               {"text": "🚨 Desconocido", "callback_data": f"no:{id_alerta}"}])

    # ---- vigilancia de la camara
    def _aviso_camara(self, texto):
        self.log("camara_aviso", texto)
        self.al_evento(texto, "aviso")
        if cfg.AVISO_CAMARA and self.avisos_activos():
            self.bot.texto(texto)

    def _vigilar_imagen(self, frame):
        chica = cv2.cvtColor(cv2.resize(frame, (64, 48)), cv2.COLOR_BGR2GRAY)
        if float(chica.std()) < cfg.CAMARA_TAPADA_DE:
            self.t_tapada = self.t_tapada or time.time()
            if not self.aviso_tapada and time.time() - self.t_tapada > cfg.CAMARA_TAPADA_S:
                self.aviso_tapada = True
                self._aviso_camara("📷 La camara parece TAPADA o sin luz.")
        else:
            self.t_tapada = None
            if self.aviso_tapada:
                self.aviso_tapada = False
                self._aviso_camara("📷 La camara vuelve a ver con normalidad.")

    def sin_imagen(self):
        """Llamar cuando la camara no entrega fotogramas."""
        self.t_sin_imagen = self.t_sin_imagen or time.time()
        if not self.aviso_sin_imagen and time.time() - self.t_sin_imagen > 10:
            self.aviso_sin_imagen = True
            self._aviso_camara("📷 La camara dejo de mandar imagen (¿desconectada?).")

    # ---- Telegram: comandos y botones
    def comando(self, texto):
        texto = BOTONES.get(texto.strip(), texto.strip())
        if self.pendiente and not texto.startswith("/"):
            id_alerta, t = self.pendiente
            self.pendiente = None
            if time.time() - t <= cfg.REGISTRO_ESPERA_MIN * 60:
                threading.Thread(target=self._registrar, args=(id_alerta, texto), daemon=True).start()
                return
        if not texto.startswith("/"):
            return
        p = texto.split()
        cmd, args = p[0].lower().split("@")[0], p[1:]

        if cmd in ("/ayuda", "/start", "/help", "/menu"):
            self.bot.texto(AYUDA, TECLADO)
        elif cmd == "/armar":
            self.armado, self.silencio_hasta = True, 0.0
            self.bot.texto("🔔 Sistema ARMADO.")
            self.log("sistema", "armado")
        elif cmd == "/desarmar":
            self.armado = False
            self.bot.texto("🔕 Sistema DESARMADO (sigue registrando, pero no avisa).")
            self.log("sistema", "desarmado")
        elif cmd == "/foto":
            f = self.fotograma()
            if f is None:
                self.bot.texto("No hay imagen de la camara.")
            else:
                self.bot.foto(self.guardar_foto(f, self.ultimo_resultado, "Foto por comando"), "📸 Foto en vivo")
        elif cmd == "/video":
            self.bot.texto("🎥 Grabando 5 segundos...")
            threading.Thread(target=self._enviar_video_vivo, args=(5, "🎥 Video en vivo"), daemon=True).start()
        elif cmd == "/historial":
            with self.lock:
                ultimos = self.historial[-10:]
            if not ultimos:
                self.bot.texto("Sin eventos aun.")
            else:
                self.bot.texto("🗒️ Ultimos eventos:\n" + "\n".join(
                    f"• {e['t']:%d/%m %H:%M} {e['tipo']}: {e['detalle']}" for e in ultimos))
        elif cmd == "/resumen":
            self.bot.texto(self.resumen_dia())
        elif cmd == "/semana":
            self.bot.texto(self.resumen_semana())
        elif cmd == "/exportar":
            if os.path.exists(ARCHIVO_HISTORIAL):
                self.bot.documento(ARCHIVO_HISTORIAL, "🗂️ Historial completo")
            else:
                self.bot.texto("Aun no hay historial.")
        elif cmd == "/silencio":
            m = parse_tiempo(args[0]) if args else 0
            if m > 0:
                self.silencio_hasta = time.time() + m * 60
                hasta = datetime.fromtimestamp(self.silencio_hasta)
                self.bot.texto(f"🔕 Silenciado {m} min (hasta las {hasta:%H:%M}).")
                self.log("sistema", f"silencio {m} min")
            else:
                self.bot.texto("Uso: /silencio 2h  o  /silencio 30m")
        elif cmd == "/conocidos":
            lineas = [f"• {mostrar(n)}: {k} fotos" + (" (dueño)" if n == cfg.DUENO.lower() else "")
                      for n, k in self.rec.cuentas.items()]
            self.bot.texto("👥 Personas que el sistema reconoce:\n" + "\n".join(lineas) +
                           "\n\nPara borrar a alguien: /olvidar nombre")
        elif cmd == "/olvidar":
            self._olvidar(nombre_limpio(" ".join(args)) if args else "")
        elif cmd in ("/no", "/cancelar"):
            if self.pendiente:
                self.pendiente = None
                self.bot.texto("Listo, no guardo a nadie.")
        else:
            self.bot.texto("No conozco ese comando. Usa /ayuda")

    def _enviar_video_vivo(self, segundos, caption):
        ruta = self.grabar_video(segundos)
        if ruta:
            self.bot.video(ruta, caption)
        else:
            self.bot.texto("No pude grabar el video (¿camara activa?).")

    def boton(self, datos):
        accion, _, id_alerta = datos.partition(":")
        if accion == "ok":
            self.log("respuesta", "conocido")
            self.al_evento("Respuesta: es conocido", "conocido")
            self.pendiente = (id_alerta, time.time())
            self.bot.texto("✅ Marcado como conocido. Sin alarma.\n\n"
                           "👤 ¿Cómo se llama? Escríbeme su nombre y la próxima vez lo saludo.\n"
                           "(Si no quieres guardarlo: /no)")
        elif accion == "no":
            self.bot.texto("🚨 DESCONOCIDO confirmado. Enviando evidencia...")
            self.log("respuesta", "DESCONOCIDO")
            self.al_evento("Respuesta: DESCONOCIDO", "desconocido")
            threading.Thread(target=self._evidencia, args=(id_alerta,), daemon=True).start()

    # ---- registrar y olvidar personas
    def _registrar(self, id_alerta, texto):
        nombre = nombre_limpio(texto)
        if not nombre:
            self.bot.texto("Ese nombre no me sirve. Usa letras, por ejemplo: Diego")
            return
        for _ in range(cfg.SEGUNDOS_CLIP_DESPUES + 5):     # el clip puede estar terminando
            if id_alerta in self.caras_alerta:
                break
            time.sleep(1)
        caras = self.caras_alerta.get(id_alerta)
        if caras is None:
            self.bot.texto("Ya no tengo las caras de ese aviso (¿se reinició el sistema?).")
            return
        if len(caras) < cfg.REGISTRO_MIN_FOTOS:
            self.bot.texto(f"Solo vi {len(caras)} caras claras de esa persona y necesito "
                           f"{cfg.REGISTRO_MIN_FOTOS}. La próxima vez que venga, vuelve a apretar "
                           "«Es conocido» cuando se vea bien su cara.")
            return

        carpeta = os.path.join(cfg.CARPETA_DATOS, nombre, f"telegram_{id_alerta}")
        os.makedirs(carpeta, exist_ok=True)
        for i, (_t, rec, _v) in enumerate(caras, 1):
            cv2.imwrite(os.path.join(carpeta, f"{i:04d}.jpg"), rec, [cv2.IMWRITE_JPEG_QUALITY, 95])
        nuevo = nombre not in self.rec.plantillas
        if nombre != cfg.DUENO.lower():
            guardar_registrados(leer_registrados() + [nombre])
        self.rec.agregar(nombre, np.stack([v for _t, _r, v in caras]))
        self.verif.reiniciar()                  # que se reconozca enseguida si sigue en la entrada
        self.log("registro", f"{nombre} ({len(caras)} fotos)")
        self.al_evento(f"Registrado: {mostrar(nombre)}", "conocido")

        # mosaico con las caras guardadas, para que el dueno vea a quien registro
        muestra = [cv2.resize(rec, (128, 128)) for _t, rec, _v in caras[::max(1, len(caras) // 8)][:8]]
        while len(muestra) < 8:
            muestra.append(np.zeros((128, 128, 3), np.uint8))
        ruta = self._ruta("jpg", f"_registro_{nombre}")
        cv2.imwrite(ruta, np.vstack([np.hstack(muestra[:4]), np.hstack(muestra[4:])]))
        if nuevo:
            txt = (f"👤 Listo: registré a {mostrar(nombre)} con {len(caras)} fotos.\n"
                   "La próxima vez que entre lo voy a saludar. Sin reentrenar la red: "
                   "solo guardé su plantilla.")
        else:
            txt = (f"👤 Agregué {len(caras)} fotos más a {mostrar(nombre)} "
                   f"(ahora tiene {self.rec.cuentas[nombre]}). Lo voy a reconocer mejor.")
        self.bot.foto(ruta, txt + "\nSi me equivoqué de persona: /olvidar " + nombre)

    def _olvidar(self, nombre):
        if not nombre:
            self.bot.texto("Uso: /olvidar nombre   (ver la lista con /conocidos)")
        elif nombre == cfg.DUENO.lower():
            self.bot.texto("Al dueño no lo puedo olvidar 🙂")
        elif nombre not in leer_registrados():
            self.bot.texto(f"No tengo registrado a '{nombre}'. Mira la lista con /conocidos")
        else:
            guardar_registrados([n for n in leer_registrados() if n != nombre])
            self.rec.quitar(nombre)
            shutil.rmtree(os.path.join(cfg.CARPETA_DATOS, nombre), ignore_errors=True)
            self.log("registro", f"olvidado {nombre}")
            self.bot.texto(f"🗑️ Olvidé a {mostrar(nombre)}: borré sus fotos y su plantilla.")

    def _evidencia(self, id_alerta):
        for _ in range(cfg.SEGUNDOS_CLIP_DESPUES + 5):     # el clip puede estar terminando de grabarse
            if self.alertas.get(id_alerta):
                break
            time.sleep(1)
        clip = self.alertas.get(id_alerta)
        if clip:
            self.bot.video(clip, "📹 Momento de la deteccion (segundos antes y despues)")
        self._enviar_video_vivo(cfg.SEGUNDOS_VIDEO_EVIDENCIA,
                                f"📹 Evidencia en vivo ({cfg.SEGUNDOS_VIDEO_EVIDENCIA} s)")
