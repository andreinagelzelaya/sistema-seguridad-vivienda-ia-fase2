# Sistema de seguridad de vivienda con IA — Fase 2

Proyecto final de ISW-221 Inteligencia Artificial.
Andrei Nagel Zelaya · Ingeniería Mecatrónica · UCB "San Pablo", Santa Cruz.

La primera fase está en [sistema-seguridad-vivienda-ia](https://github.com/andreinagelzelaya/sistema-seguridad-vivienda-ia).

## Entregables

- 📄 **Artículo científico:** [DOCUMENTS/Articulo_Seguridad_Vivienda_IA_v2.pdf](DOCUMENTS/Articulo_Seguridad_Vivienda_IA_v2.pdf) ([.docx](DOCUMENTS/Articulo_Seguridad_Vivienda_IA_v2.docx))
- 📊 **Presentación:** [DOCUMENTS/Presentacion_Seguridad_IA_v2.pdf](DOCUMENTS/Presentacion_Seguridad_IA_v2.pdf) ([.pptx](DOCUMENTS/Presentacion_Seguridad_IA_v2.pptx))
- 🎥 **Video de demostración:** [DOCUMENTS/demo_sistema_v2.mp4](DOCUMENTS/demo_sistema_v2.mp4)
- 💻 **Código:** los archivos de este repositorio (instrucciones abajo).

---

El sistema combina:

- **Detector de rostros (YuNet):** encuentra dónde hay una cara en cada imagen de la cámara.
- **RostroNet, una red neuronal propia entrenada desde cero:** convierte la cara en un vector de 512 números y lo compara con la plantilla de cada persona conocida.
- **Capa de verificación:** solo confirma si ve a la misma persona en 10 fotogramas seguidos.
- **Telegram:** saludo a los conocidos; ante un desconocido, foto con los botones **Es conocido** y **Desconocido**. Con *Es conocido* + su nombre, el sistema lo registra **sin reentrenar la red**.

Respecto de la fase 1: el modelo ya no mira la escena completa sino solo el rostro, la red es propia y se quitó el monitor de la red WiFi.

## Resultados

| | Valor |
|---|---|
| Validación con 400 personas que la red nunca vio (AUC / EER) | 0,9983 / 1,11 % |
| Fotos reales del dueño reconocidas, sesión con ropa nueva (umbral 0,51 / 0,58) | 97,3 % / 93,3 % |
| Otras personas (13 233 fotos de LFW) confundidas con el dueño (umbral 0,51 / 0,58) | 1,0 % / 0,08 % |
| Falsas alarmas en la prueba con la cámara, sin → con verificación (umbral 0,51 / 0,58) | 51 → 1 / 21 → 0 |
| Tiempo por imagen, sin tarjeta gráfica | 55 ms |

| Parecidos: dueño vs. otras personas | Vectores en 2D (t-SNE) |
|---|---|
| ![Parecidos](resultados/figuras/parecidos.png) | ![t-SNE](resultados/figuras/mapa_de_vectores.png) |

---

## Archivos

| Archivo | Qué es |
|---|---|
| `sistema_seguridad.py` | El sistema que queda corriendo en la casa (sin ventana). |
| `sistema_seguridad_demo.py` | El mismo sistema con un tablero en pantalla, para presentar. |
| `capturar_rostros.py` | Saca las fotos de cada persona con la cámara. |
| `red.py` | **RostroNet**, la red neuronal, definida capa por capa. |
| `entrenar.py` | Entrena RostroNet desde cero (necesita una GPU NVIDIA). |
| `evaluar.py` | Mide el reconocimiento con fotos reales. |
| `prueba_camara.py` | Prueba con la cámara y Telegram (datos del artículo). |
| `figuras_paper.py` | Figuras del artículo (mapas de calor, t-SNE, histograma). |
| `reconocedor.py` | Detector + red + plantillas + verificación temporal. |
| `nucleo.py` | Telegram, avisos, videos, historial y comandos. |
| `comun.py` | Cámara, detector, recorte del rostro y ejecución de la red. |
| `config.py` | Todos los parámetros (sin credenciales). |
| `secretos_ejemplo.py` | Plantilla para el TOKEN y el CHAT_ID de Telegram. |
| `preparar_digiface.py`, `preparar_lfw.py` | Descargan las bases de entrenamiento y de evaluación. |
| `modelos/` | `rostronet.onnx` (la red entrenada) y el detector YuNet. |
| `datos/` | Las bases de datos (ver abajo). |
| `resultados/` | Entrenamiento, evaluación, pruebas con la cámara y con Telegram, y figuras. |
| `DOCUMENTS/` | Artículo, presentación y video. |

Lo único que no se sube es `secretos.py` (el TOKEN y el CHAT_ID del bot).

## Bases de datos (`datos/`)

| Carpeta | Qué es | Para qué se usó |
|---|---|---|
| `datos/rostros/andrei/` | 600 fotos del dueño en 4 sesiones (con lentes, sin lentes, hoodie y `prueba_entrada`). | Plantilla del dueño y examen (la sesión `prueba_entrada` no entra en la plantilla). |
| `datos/rostros/german/`, `ezequiel/`, `pichon/` | Fotos de las 3 personas registradas desde Telegram. | Reconocer a los conocidos sin reentrenar. |
| `datos/plantillas.npz` · `datos/registrados.txt` | El vector promedio de cada conocido y la lista de registrados. | Lo que el sistema compara en vivo. |
| `datos/otros/lfw/` | 13 233 rostros de 5 749 personas de LFW, ya recortados. | Medir cuántas veces confunde a otra persona con el dueño. |
| `datos/digiface_muestra/` | Muestra de DigiFace-1M: 40 personas × 72 imágenes. | Ver cómo es la base con la que se entrenó la red. |

**Base de entrenamiento completa:** RostroNet se entrenó con 4 000 personas × 72 imágenes de DigiFace-1M (288 000 imágenes, unos 6 GB). Pesa demasiado para GitHub, así que aquí va la muestra; la base completa se baja con `python preparar_digiface.py`. Son rostros sintéticos generados por computadora (Microsoft, licencia de uso no comercial para investigación), por eso no hay fotos de personas reales en el entrenamiento.

## Pruebas (`resultados/`)

| Carpeta | Qué hay |
|---|---|
| `resultados/entrenamiento/20261111_2325/` | Pérdida y exactitud de cada época (`registro.csv`) y los parámetros del entrenamiento. |
| `resultados/evaluacion/` | Resultado de cada foto del examen (dueño y LFW) y el resumen con el umbral. |
| `resultados/prueba_camara/` | Prueba con la cámara de la casa: cada fotograma, el resumen, los avisos de Telegram y una imagen de cada caso (dueño, otra persona, entrada vacía). |
| `resultados/evidencia_telegram/` | Fotos y videos que el sistema mandó por Telegram durante las pruebas. |
| `resultados/capturas/` | Capturas del tablero de la demo. |
| `resultados/figuras/` | Figuras del artículo: parecidos, mapa de vectores (t-SNE) y mapas de calor. |

---

## 1. Requisitos

- Windows 10/11.
- Python 3.12 o superior.
- Una webcam.
- Una cuenta de Telegram.
- No hace falta tarjeta gráfica: la red ya entrenada corre en el procesador.

## 2. Instalar las librerías

Abre la carpeta del proyecto en VS Code y, en la terminal (`Ctrl+ñ`):

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

VS Code usa ese `venv` solo (si no, `Ctrl+Shift+P` → **Python: Select Interpreter** → el de `venv`).

## 3. Crear el bot de Telegram

1. En Telegram busca **@BotFather**, manda `/newbot` y sigue los pasos: te da un **TOKEN**.
2. Abre tu bot y pulsa **Start**.
3. Busca **@userinfobot** y mándale `/start`: te da tu **CHAT_ID**.
4. Copia `secretos_ejemplo.py` como `secretos.py` y pon ahí el TOKEN y el CHAT_ID.

## 4. Sacar las fotos del dueño

Con la cámara en su lugar, una sesión por cada condición distinta (150 fotos, unos 2 minutos cada una):

    python capturar_rostros.py --persona andrei --sesion lentes
    python capturar_rostros.py --persona andrei --sesion sin_lentes
    python capturar_rostros.py --persona andrei --sesion hoodie

La ventana guía: girar, mirar arriba y abajo, acercarse y alejarse. Las sesiones que empiezan con `prueba` no se usan en la plantilla (sirven de examen en `evaluar.py`).

## 5. Correr

En VS Code abre el archivo y aprieta el **▶** (arriba a la derecha):

- **`sistema_seguridad_demo.py`**: con tablero en pantalla, para presentar. Teclas: `q` salir · `f` pantalla completa · `a` armar/desarmar · `p` guardar captura.
- **`sistema_seguridad.py`**: el sistema de la casa, sin ventana (se detiene con `Ctrl+C`).

No corras los dos a la vez: comparten la cámara y el bot.

### Registrar a otra persona (sin reentrenar)

1. La persona entra y llega el aviso de desconocido.
2. Aprieta **✅ Es conocido** y escribe su nombre.
3. Desde ese momento la saluda por su nombre. `/conocidos` muestra la lista y `/olvidar nombre` la borra.

## 6. Comandos de Telegram

- `/foto` · `/video` — foto o video en vivo de la entrada
- `/historial` — últimos 10 eventos
- `/resumen` · `/semana` — resumen del día o de 7 días
- `/exportar` — historial completo en CSV
- `/armar` · `/desarmar` — activar o apagar los avisos
- `/silencio 2h` — silenciar por un tiempo (30m, 2h)
- `/conocidos` · `/olvidar nombre` — personas registradas
- `/ayuda` — menú

## 7. Evaluar y entrenar (opcional)

    python preparar_lfw.py                   # descarga LFW y recorta los rostros
    python evaluar.py --otros datos/otros/lfw
    python figuras_paper.py

La red ya viene entrenada en `modelos/rostronet.onnx`. Para entrenarla de nuevo hace falta una GPU NVIDIA con PyTorch (ver [pytorch.org](https://pytorch.org/get-started/locally/)) y `pip install onnx`:

    python preparar_digiface.py              # 4000 identidades sintéticas, ~6 GB
    python entrenar.py                       # 24 épocas, ~3 h 45 min en una RTX 4060

**RostroNet:** rostro de 112 × 112 → convolución inicial → 4 etapas de 2 bloques residuales (64, 128, 256 y 512 filtros) → vector de 512. 11 468 800 pesos, todos al azar al inicio; pérdida CosFace (s = 32, m = 0,35). Estructura completa: `python red.py`.

## 8. Solución de problemas

- **`No module named 'cv2'`** → no activaste el `venv` (paso 2).
- **Telegram desactivado** → falta `secretos.py` (paso 3).
- **Error 409 de Telegram** → el sistema está abierto dos veces con el mismo bot.
- **La cámara no abre** → cierra la app Cámara, Zoom u OBS, o cambia `CAMARA` en `config.py`.
- **No hay fotos del dueño** → primero el paso 4.
- **No te reconoce bien** → saca otra sesión de fotos con la luz del lugar (paso 4).
- **`WinError 206` al instalar** → la carpeta está en una ruta muy larga: muévela a una más corta, por ejemplo `C:\proyectos\`.

---

Créditos: YuNet (Wu et al., 2023; OpenCV Zoo, licencia MIT) · DigiFace-1M (Bae et al., 2023; Microsoft, uso no comercial) · LFW (Huang et al., 2007).
