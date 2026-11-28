"""
============================================================
CONFIGURACION DEL SISTEMA (v2)
============================================================
La v2 mantiene Telegram (avisos y comandos) y quita el monitor
de red WiFi. Este archivo NO tiene credenciales y si se sube a
GitHub: el TOKEN y el CHAT_ID van aparte, en secretos.py, que
esta en .gitignore.
============================================================
"""

import os

# Todas las rutas de este archivo (modelos/, datos/, resultados/) son relativas a la
# carpeta del proyecto: al importar config se trabaja desde ahi, asi los programas
# funcionan sin importar desde que carpeta se ejecuten (por ejemplo con el boton de VS Code).
RAIZ = os.path.dirname(os.path.abspath(__file__))
os.chdir(RAIZ)

# ==================== IDENTIDAD ====================
# Nombre de la carpeta con TUS fotos dentro de datos/rostros/.
# Cualquier otra carpeta de persona cuenta como "otros".
DUENO = "andrei"
NOMBRE_DUENO = "Andrei"       # como se muestra en pantalla

# ==================== CAMARA ====================
CAMARA = 0                    # 0 = webcam por defecto (prueba 1 si no anda)
CAMARA_ANCHO = 1280           # resolucion pedida a la camara. La puerta queda lejos: con 1280x720
CAMARA_ALTO = 720             # la cara sale el doble de grande que con 640x480 (detector ~28 ms en
                              # la PC de casa; 1920x1080 tarda ~72 ms). Si la camara no la da, usa la suya.

# ==================== DETECTOR DE ROSTROS (YuNet) ====================
ARCHIVO_DETECTOR = "modelos/face_detection_yunet_2023mar.onnx"
CONF_DETECTOR = 0.80          # confianza minima para aceptar que hay un rostro
ROSTRO_MIN_PX = 60            # ancho minimo del rostro para analizarlo

# ==================== RECORTE DEL ROSTRO ====================
MARGEN_RECORTE = 1.5          # 1.0 = justo el rostro; 1.5 = con frente, menton y orejas
TAM_RECORTE = 256             # lado (px) de las imagenes guardadas para entrenar

# ==================== ENTRADA DE LA RED ====================
# La red se entrena con la base DigiFace-1M, cuyas imagenes son de 112x112 con
# el rostro muy cerrado. Medido con YuNet sobre esa base: el alto del rostro
# ocupa ~0.89 de la imagen y su centro queda ~0.06 por debajo del centro.
# Las fotos reales se recortan con el mismo encuadre para que se parezcan.
TAM_RED = 112                 # lado (px) de la imagen que entra a la red
MARGEN_RED = 1.125            # lado del recorte = 1.125 x alto del rostro
DESP_Y_RED = -0.06            # el recorte sube 6 % de su lado respecto al rostro
DIM_VECTOR = 512              # tamano del vector que describe cada rostro
ARCHIVO_RED = "modelos/rostronet.onnx"

# ==================== CAPTURA DE DATOS ====================
CARPETA_DATOS = "datos/rostros"
CAPTURA_CONF_MIN = 0.90       # solo se guardan rostros bien detectados
CAPTURA_ROSTRO_MIN_PX = 90    # y suficientemente grandes
CAPTURA_NITIDEZ_MIN = 35.0    # varianza del Laplaciano (descarta fotos movidas)
CAPTURA_INTERVALO_S = 0.25    # tiempo minimo entre dos fotos guardadas
CAPTURA_CAMBIO_MIN = 4.0      # diferencia minima con la foto anterior (evita duplicados)

# ==================== RECONOCIMIENTO (sistema) ====================
# Personas que el sistema saluda por su nombre (carpetas de datos/rostros/).
# El dueno siempre cuenta. Cualquier otra persona es "desconocido".
CONOCIDOS = [DUENO]
ARCHIVO_PLANTILLAS = "datos/plantillas.npz"   # vectores promedio de cada conocido
# Personas agregadas desde Telegram: aviso de desconocido -> "Es conocido" -> su nombre.
# Sus fotos quedan en datos/rostros/<nombre>/telegram_<fecha>/ y se las saluda desde ese momento.
ARCHIVO_REGISTRADOS = "datos/registrados.txt"
REGISTRO_MIN_FOTOS = 5        # caras minimas del clip para poder registrar a alguien
REGISTRO_MAX_FOTOS = 40       # caras maximas que se guardan por aviso
REGISTRO_ESPERA_MIN = 15      # minutos que el bot espera el nombre despues de "Es conocido"

# Parecido (coseno) minimo para decir "es un conocido".
# Medido con evaluar.py (2026-11-22): 600 fotos del dueno con la camara de la entrada
# contra 13 233 rostros de LFW. Con 0.51 se acepta por error 1 % de las fotos de otros y
# con 0.58, el 0.1 %. En la prueba de camara (2026-11-27) con 0.51 una visita real fue
# confundida con el dueno; con 0.58, ninguna, y el dueno se confirma igual en ~1 s.
UMBRAL_PARECIDO = 0.58
# Zona de duda: entre (UMBRAL - MARGEN_DUDA) y UMBRAL el fotograma no cuenta
# para nadie y reinicia la verificacion (igual que un fotograma dudoso en la v1).
MARGEN_DUDA = 0.10
MAX_ROSTROS = 3               # rostros analizados por fotograma (los mas grandes)

# ==================== VERIFICACION Y AVISOS ====================
FRAMES_CONFIRMA = 10          # fotogramas seguidos para confirmar (igual que la v1)
SEGUNDOS_VACIO = 3.0          # segundos seguidos sin rostro para dar la entrada por vacia
                              # (si la cara se pierde un instante, no se vuelve a saludar)
COOLDOWN_CAM_S = 90           # segundos minimos entre alertas de camara
SEGUNDOS_VIDEO_EVIDENCIA = 8  # video en vivo al pulsar "Desconocido"
SEGUNDOS_CLIP_ANTES = 3       # el clip de la deteccion incluye los segundos previos
SEGUNDOS_CLIP_DESPUES = 5     # y los siguientes
HORA_RESUMEN = 21             # hora (0-23) del resumen diario por Telegram

# Aviso si la camara deja de mandar imagen o queda tapada (imagen casi uniforme).
AVISO_CAMARA = True
CAMARA_TAPADA_S = 15          # segundos seguidos tapada antes de avisar
CAMARA_TAPADA_DE = 6.0        # desviacion estandar de la imagen por debajo de la cual se considera tapada
