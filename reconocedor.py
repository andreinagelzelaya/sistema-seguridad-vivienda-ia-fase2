"""
============================================================
RECONOCEDOR: de un fotograma de la camara a "quien esta"
============================================================
Lo usan sistema_seguridad.py, sistema_seguridad_demo.py y
prueba_camara.py, asi los tres deciden exactamente igual.

Para cada fotograma:
  1. YuNet encuentra los rostros (solo dice DONDE hay una cara).
  2. Cada rostro se recorta con el encuadre de la red (112 x 112).
  3. RostroNet lo convierte en un vector de 512 numeros.
  4. Ese vector se compara (coseno) con la PLANTILLA de cada conocido:
     el promedio de los vectores de sus fotos de datos/rostros/.
     Conocidos = el dueno + CONOCIDOS de config.py + las personas
     registradas desde Telegram (datos/registrados.txt). Agregar a
     alguien NO reentrena la red: solo se calcula su plantilla.
  5. Cada rostro queda como:
        conocido     parecido >= UMBRAL_PARECIDO
        dudoso       parecido entre UMBRAL - MARGEN_DUDA y UMBRAL
        desconocido  parecido <  UMBRAL - MARGEN_DUDA
  6. El fotograma entero toma la etiqueta mas importante:
        desconocido > dudoso > conocido > vacio (sin rostros)

La capa de verificacion (Verificador) solo confirma una etiqueta
cuando se repite FRAMES_CONFIRMA fotogramas seguidos. Un fotograma
dudoso reinicia la cuenta, igual que uno de baja confianza en la v1.

    python reconocedor.py      -> rehace las plantillas y las muestra
============================================================
"""

import os
import time
import hashlib
import threading

import cv2
import numpy as np

import config as cfg
from comun import DetectorRostros, RedRostros, recortar_para_red, recorte_de_captura

EXT = (".jpg", ".jpeg", ".png")
PRIORIDAD = {"desconocido": 3, "dudoso": 2, "conocido": 1, "vacio": 0}


# ==================== Plantillas ====================
def _fotos_de(persona, carpeta):
    rp = os.path.join(carpeta, persona)
    fotos = []
    if os.path.isdir(rp):
        for raiz, dirs, archivos in os.walk(rp):
            # las sesiones 'prueba*' son el examen: no entran en la plantilla
            dirs[:] = [d for d in dirs if not d.lower().startswith("prueba")]
            fotos += [os.path.join(raiz, f) for f in sorted(archivos) if f.lower().endswith(EXT)]
    return sorted(fotos)


def _firma(fotos, ruta_red):
    """Cambia si cambian las fotos de esa persona o el modelo: asi se sabe cuando rehacer su plantilla."""
    h = hashlib.sha1()
    h.update(str(os.path.getmtime(ruta_red)).encode())
    for f in fotos:
        h.update(f"{f}|{os.path.getsize(f)}".encode())
    return h.hexdigest()


# Personas agregadas desde Telegram ("Es conocido" -> nombre). Una por linea.
def leer_registrados():
    try:
        with open(cfg.ARCHIVO_REGISTRADOS, encoding="utf-8") as f:
            return [l.strip().lower() for l in f if l.strip()]
    except FileNotFoundError:
        return []


def guardar_registrados(nombres):
    os.makedirs(os.path.dirname(cfg.ARCHIVO_REGISTRADOS) or ".", exist_ok=True)
    with open(cfg.ARCHIVO_REGISTRADOS, "w", encoding="utf-8") as f:
        f.write("".join(f"{n}\n" for n in dict.fromkeys(nombres)))


def personas_conocidas():
    """Dueno + CONOCIDOS de config.py + los registrados desde Telegram."""
    return list(dict.fromkeys(p.lower() for p in [cfg.DUENO] + list(cfg.CONOCIDOS) + leer_registrados()))


def cargar_plantillas(red, carpeta=None, personas=None, rehacer=False, avisar=print, cuentas=None):
    """{nombre: vector unitario de 512}. Se guardan en ARCHIVO_PLANTILLAS y solo se recalcula
    la de una persona si cambian sus fotos o el modelo. Si se pasa `cuentas` (dict), ahi
    queda cuantas fotos tiene cada plantilla."""
    carpeta = carpeta or cfg.CARPETA_DATOS
    personas = [p.lower() for p in (personas or personas_conocidas())]
    fotos = {p: _fotos_de(p, carpeta) for p in personas}
    faltan = [p for p in personas if not fotos[p]]
    if cfg.DUENO.lower() in faltan:
        raise SystemExit(f"ERROR: no hay fotos de '{cfg.DUENO}' en {carpeta}/.\n"
                         f"Primero: python capturar_rostros.py --persona {cfg.DUENO} --sesion lentes")
    for p in faltan:
        avisar(f"Aviso: '{p}' esta en la lista de conocidos pero no tiene fotos en {carpeta}/. Se ignora.")
    personas = [p for p in personas if fotos[p]]

    guardadas = {}
    if not rehacer and os.path.exists(cfg.ARCHIVO_PLANTILLAS):
        try:
            z = np.load(cfg.ARCHIVO_PLANTILLAS)
            if "firmas" in z:
                guardadas = {str(n): (str(f), v) for n, f, v in zip(z["nombres"], z["firmas"], z["vectores"])}
        except Exception:
            pass

    plantillas, firmas, cambio = {}, {}, False
    for p in personas:
        firmas[p] = _firma(fotos[p], cfg.ARCHIVO_RED)
        if p in guardadas and guardadas[p][0] == firmas[p]:
            plantillas[p] = guardadas[p][1]
        else:
            if not cambio:
                avisar("Calculando plantillas (solo pasa cuando cambian las fotos o el modelo)...")
            cambio = True
            imgs = [recorte_de_captura(im) for im in (cv2.imread(f) for f in fotos[p]) if im is not None]
            v = red.vectores(imgs).mean(axis=0)
            plantillas[p] = v / np.linalg.norm(v)
            avisar(f"  {p}: {len(imgs)} fotos")
        if cuentas is not None:
            cuentas[p] = len(fotos[p])
    if cambio or set(guardadas) != set(plantillas):
        os.makedirs(os.path.dirname(cfg.ARCHIVO_PLANTILLAS) or ".", exist_ok=True)
        np.savez(cfg.ARCHIVO_PLANTILLAS, nombres=np.array(list(plantillas)),
                 firmas=np.array([firmas[p] for p in plantillas]),
                 vectores=np.stack(list(plantillas.values())))
    return plantillas


# ==================== Decision ====================
def tipo_de_parecido(parecido, umbral=None, margen=None):
    umbral = cfg.UMBRAL_PARECIDO if umbral is None else umbral
    margen = cfg.MARGEN_DUDA if margen is None else margen
    if parecido >= umbral:
        return "conocido"
    if parecido >= umbral - margen:
        return "dudoso"
    return "desconocido"


def etiqueta_fotograma(rostros):
    """(tipo, nombre, parecido) del fotograma a partir de sus rostros ya clasificados."""
    if not rostros:
        return "vacio", None, 0.0
    peor = max(rostros, key=lambda r: (PRIORIDAD[r["tipo"]], r["w"] * r["h"]))
    return peor["tipo"], (peor["nombre"] if peor["tipo"] == "conocido" else None), peor["parecido"]


class Reconocedor:
    def __init__(self, avisar=print):
        avisar("Cargando detector YuNet y RostroNet...")
        self.detector = DetectorRostros()
        self.red = RedRostros()
        self.cuentas = {}                              # fotos que forman cada plantilla
        self.plantillas = cargar_plantillas(self.red, avisar=avisar, cuentas=self.cuentas)
        self.lock = threading.Lock()
        self._armar_tabla()
        avisar(f"Conocidos: {', '.join(self.nombres)} | umbral {cfg.UMBRAL_PARECIDO:.2f}")

    def _armar_tabla(self):
        with self.lock:
            self.nombres = list(self.plantillas)
            self.matriz = np.stack([self.plantillas[n] for n in self.nombres])     # conocidos x 512

    # ---- conocidos que se agregan o quitan con el sistema andando (Telegram)
    def agregar(self, nombre, vectores):
        """Suma fotos nuevas a la plantilla de `nombre` (la crea si no existe), sin reentrenar:
        la plantilla es el promedio de los vectores de todas sus fotos."""
        n_viejo = self.cuentas.get(nombre, 0) if nombre in self.plantillas else 0
        suma = vectores.sum(axis=0)
        if n_viejo:
            suma = suma + self.plantillas[nombre] * n_viejo
        self.plantillas[nombre] = suma / np.linalg.norm(suma)
        self.cuentas[nombre] = n_viejo + len(vectores)
        self._armar_tabla()

    def quitar(self, nombre):
        if nombre in self.plantillas and nombre != cfg.DUENO.lower():
            del self.plantillas[nombre]
            self.cuentas.pop(nombre, None)
            self._armar_tabla()

    def analizar(self, frame):
        """Devuelve un dict con la etiqueta del fotograma y el detalle de cada rostro."""
        t0 = time.perf_counter()
        detectados = [r for r in self.detector.detectar(frame) if r["w"] >= cfg.ROSTRO_MIN_PX]
        detectados = detectados[:cfg.MAX_ROSTROS]
        t1 = time.perf_counter()
        if detectados:
            with self.lock:
                nombres, matriz = self.nombres, self.matriz
            recortes = [recortar_para_red(frame, r) for r in detectados]
            vectores = self.red.vectores(recortes)
            parecidos = vectores @ matriz.T                                    # rostros x conocidos
            for r, rec, v, fila in zip(detectados, recortes, vectores, parecidos):
                k = int(np.argmax(fila))
                r.update(recorte=rec, vector=v, nombre=nombres[k],
                         parecido=float(fila[k]), tipo=tipo_de_parecido(float(fila[k])))
        t2 = time.perf_counter()
        tipo, nombre, parecido = etiqueta_fotograma(detectados)
        return {"tipo": tipo, "nombre": nombre, "parecido": parecido, "rostros": detectados,
                "ms_detector": (t1 - t0) * 1000, "ms_red": (t2 - t1) * 1000}


# ==================== Capa de verificacion ====================
class Verificador:
    """Confirma una etiqueta solo si se repite `frames` fotogramas seguidos.
    'dudoso' reinicia la cuenta. Devuelve la etiqueta confirmada SOLO en el
    fotograma en que cambia (asi se avisa una vez por llegada).

    'vacio' ademas necesita SEGUNDOS_VACIO seguidos sin ningun rostro: si el
    detector pierde la cara un instante (al girar la cabeza), la persona no se
    da por ida y no se la vuelve a saludar."""

    def __init__(self, frames=None, segundos_vacio=None):
        self.frames = cfg.FRAMES_CONFIRMA if frames is None else frames
        self.segundos_vacio = cfg.SEGUNDOS_VACIO if segundos_vacio is None else segundos_vacio
        self.reiniciar()

    def reiniciar(self):
        self.contador = 0
        self.previa = None
        self.inicio = None         # hora del primer fotograma de la racha actual
        self.confirmada = None
        self._anterior = None
        self.descartados = 0       # rachas que se cortaron antes de confirmar

    def actualizar(self, tipo, nombre=None, t=None):
        """t = hora del fotograma en segundos (por defecto, ahora)."""
        t = time.time() if t is None else t
        clave = f"conocido:{nombre}" if tipo == "conocido" else tipo
        if tipo == "dudoso" or clave != self.previa:
            if self.contador and self.previa != self.confirmada:
                self.descartados += 1
            if tipo == "dudoso":
                self.contador, self.previa = 0, None
                return None
            self.contador, self.previa, self.inicio = 1, clave, t
        else:
            self.contador += 1
        listo = self.contador >= self.frames
        if clave == "vacio":
            listo = listo and t - self.inicio >= self.segundos_vacio
        if listo and clave != self.confirmada:
            self._anterior = self.confirmada
            self.confirmada = clave
            return clave
        return None

    def rechazar(self):
        """El sistema no pudo avisar (espera entre alertas): se vuelve a intentar
        en el proximo fotograma mientras la persona siga ahi."""
        self.confirmada = self._anterior


def partes(clave):
    """'conocido:andrei' -> ('conocido', 'andrei')"""
    if clave and clave.startswith("conocido:"):
        return "conocido", clave.split(":", 1)[1]
    return clave, None


if __name__ == "__main__":
    red = RedRostros()
    pl = cargar_plantillas(red, rehacer=True)
    nombres = list(pl)
    print(f"\nPlantillas guardadas en {cfg.ARCHIVO_PLANTILLAS}: {', '.join(nombres)}")
    if len(nombres) > 1:
        m = np.stack([pl[n] for n in nombres])
        print("Parecido entre plantillas (debe ser bajo):")
        for i, a in enumerate(nombres):
            for j in range(i + 1, len(nombres)):
                print(f"  {a} - {nombres[j]}: {m[i] @ m[j]:.3f}")
