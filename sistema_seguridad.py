"""
============================================================
SISTEMA DE SEGURIDAD CON IA (v2) - el que corre en la casa
============================================================
Camara de la entrada -> YuNet (encuentra la cara) -> RostroNet
(la convierte en un vector de 512) -> comparacion con las plantillas
de los conocidos -> capa de verificacion (10 fotogramas seguidos)
-> Telegram.

  Conocido    -> "Bienvenido <nombre>"
  Desconocido -> foto con botones "Es conocido" / "Desconocido"
                 (Desconocido = clip de la deteccion + video en vivo)

Comandos de Telegram: /foto /video /historial /resumen /semana
/exportar /armar /desarmar /silencio /ayuda

Corre sin ventana. Para detener: Ctrl+C.
Necesita secretos.py (TOKEN y CHAT_ID) y las fotos del dueno en
datos/rostros/ (capturar_rostros.py).
============================================================
"""

import time

import config as cfg
from comun import abrir_camara
from nucleo import Sistema


def main():
    print("Iniciando sistema de seguridad v2...")
    sistema = Sistema()
    print(f"Verificacion: {cfg.FRAMES_CONFIRMA} fotogramas · umbral {cfg.UMBRAL_PARECIDO:.2f} · "
          f"{cfg.COOLDOWN_CAM_S} s entre avisos por persona")

    cap = abrir_camara()
    if cap is None:
        raise SystemExit("ERROR: no se pudo abrir la camara (¿otro programa la esta usando?).")
    sistema.iniciar()
    print("Sistema corriendo en segundo plano. Ctrl+C para detener.")

    fallos = 0
    ultimo_aviso = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                fallos += 1
                sistema.sin_imagen()
                time.sleep(0.1)
                if fallos % 100 == 0:          # ~10 s sin imagen: reabrir la camara
                    cap.release()
                    cap = abrir_camara() or cap
                continue
            fallos = 0
            res = sistema.procesar(frame)
            confirmada = res["confirmada"]
            if confirmada != ultimo_aviso:
                print(f"{time.strftime('%H:%M:%S')}  CAMARA: {confirmada}")
                ultimo_aviso = confirmada
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        sistema.log("sistema", "detenido")
        time.sleep(0.5)
    print("Sistema detenido.")


if __name__ == "__main__":
    main()
