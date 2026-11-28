"""
============================================================
PRUEBA DE CAMARA + RED + TELEGRAM (datos para el paper, v2)
============================================================
Las mismas mediciones que la prueba de la v1, para poder comparar:
  1. Matriz de confusion por fotograma: vacio / dueno / externo
     (mas la columna "dudoso": fotogramas en la zona de duda).
  2. Precision, sensibilidad y F1 por clase.
  3. Parecido (coseno) medio, minimo y maximo por clase real.
  4. Tiempo del detector, de la red y fotogramas por segundo.
  5. Efecto de la capa de verificacion: avisos con y sin filtro.
  6. Tiempo hasta confirmar.
  7. Latencia de Telegram (texto, foto, video).

Como se usa:
  - Pon la camara en su lugar de siempre (la entrada).
  - Cierra el sistema de seguridad (la camara solo la usa un programa).
  - python prueba_camara.py
  - python prueba_camara.py --ensayos 6 --duracion 15 --condicion "luz de dia"
  - En la ventana: ESPACIO = empezar ensayo, s = saltar, q = terminar y guardar.

Para "externo" hace falta OTRA persona (ideal: una distinta en cada
ensayo). Sus fotos NO deben estar en datos/rostros/<conocido>.

Todo se guarda en resultados/prueba_camara/ con la fecha.
============================================================
"""

import os
import csv
import time
import argparse
from datetime import datetime

import cv2
import numpy as np
import requests

import config as cfg
from comun import abrir_camara
from reconocedor import Reconocedor, Verificador, tipo_de_parecido

ORDEN = ["vacio", "dueno", "externo"]
COLUMNAS = ORDEN + ["dudoso"]
INSTRUCCION = {
    "vacio": "Deja la entrada VACIA (sal del cuadro durante la cuenta atras)",
    "dueno": f"{cfg.NOMBRE_DUENO} en la entrada: entra, quedate, gira, muevete natural",
    "externo": "OTRA persona en la entrada (si puedes, una distinta en cada ensayo)",
}
CARPETA = os.path.join("resultados", "prueba_camara")
SELLO = datetime.now().strftime("%Y%m%d_%H%M")
VENTANA = "Prueba de camara v2 (paper)"
CUENTA_ATRAS_S = 10           # tiempo para ponerse en su lugar despues de apretar ESPACIO


def texto(img, t, y, escala=0.8, color=(255, 255, 255), grosor=2):
    cv2.putText(img, t, (20, y), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor + 3, cv2.LINE_AA)
    cv2.putText(img, t, (20, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def leer(cap):
    for _ in range(20):
        ok, frame = cap.read()
        if ok:
            return frame
        time.sleep(0.05)
    raise RuntimeError("La camara no manda imagen.")


def clase_pred(tipo):
    return {"vacio": "vacio", "conocido": "dueno", "desconocido": "externo"}.get(tipo, "dudoso")


# ==================== Ensayos ====================
def correr_ensayos(cap, rec, n_ensayos, duracion, condicion):
    filas = []
    plan = [(t, i) for t in ORDEN for i in range(n_ensayos)]
    muestras = set()
    n = 0
    while n < len(plan):
        tipo, _i = plan[n]
        ensayo_id = n + 1

        while True:                                   # espera ESPACIO
            v = leer(cap).copy()
            texto(v, f"Ensayo {ensayo_id}/{len(plan)}  -  clase real: {tipo.upper()}", 40, 0.9, (0, 220, 255))
            texto(v, INSTRUCCION[tipo], 80, 0.6)
            texto(v, f"Condicion: {condicion}", 110, 0.6)
            texto(v, "ESPACIO = empezar   s = saltar   q = terminar y guardar", 150, 0.6, (180, 180, 180), 1)
            cv2.imshow(VENTANA, v)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord(" "), ord("s")):
                break
            if k in (ord("q"), 27):
                return filas
        if k == ord("s"):
            print(f"Ensayo {ensayo_id} saltado.")
            n += 1
            continue

        fin = time.time() + CUENTA_ATRAS_S            # cuenta atras
        while time.time() < fin:
            v = leer(cap).copy()
            texto(v, f"Empieza en {fin - time.time():.0f} s", 60, 1.4, (0, 220, 255), 3)
            texto(v, INSTRUCCION[tipo], 110, 0.6)
            cv2.imshow(VENTANA, v)
            cv2.waitKey(1)

        t0 = time.perf_counter()                      # grabacion
        while True:
            frame = leer(cap)
            t_rel = time.perf_counter() - t0
            if t_rel > duracion:
                break
            res = rec.analizar(frame)
            pars = [r["parecido"] for r in res["rostros"]]
            filas.append({
                "ensayo": ensayo_id, "clase_real": tipo, "condicion": condicion,
                "t_s": round(t_rel, 4), "tipo": res["tipo"], "pred": clase_pred(res["tipo"]),
                "n_rostros": len(pars),
                "parecido": round(res["parecido"], 5) if pars else "",
                "parecido_min": round(min(pars), 5) if pars else "",
                "detector_ms": round(res["ms_detector"], 2), "red_ms": round(res["ms_red"], 2),
            })
            if tipo not in muestras and t_rel > duracion / 2:
                cv2.imwrite(os.path.join(CARPETA, f"muestra_{tipo}_{SELLO}.jpg"), frame)
                muestras.add(tipo)
            v = frame.copy()
            for r in res["rostros"]:
                c = {"conocido": (60, 170, 80), "dudoso": (0, 200, 255)}.get(r["tipo"], (40, 40, 220))
                cv2.rectangle(v, (int(r["x"]), int(r["y"])), (int(r["x"] + r["w"]), int(r["y"] + r["h"])), c, 2)
            texto(v, f"REC ensayo {ensayo_id}  {duracion - t_rel:.0f} s", 40, 0.9, (0, 0, 255))
            texto(v, f"Red: {clase_pred(res['tipo']).upper()}  parecido {res['parecido']:.2f}", 80, 0.8)
            cv2.imshow(VENTANA, v)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                return filas
        print(f"Ensayo {ensayo_id} ({tipo}, {condicion}) listo.")
        n += 1
    return filas


# ==================== Telegram ====================
def prueba_telegram(cap):
    try:
        import secretos
    except ImportError:
        print("Falta secretos.py: se salta la prueba de Telegram.")
        return []
    api = f"https://api.telegram.org/bot{secretos.TOKEN}"
    chat = str(secretos.CHAT_ID)
    filas = []

    def medir(tipo, i, func, extra=None):
        t = time.perf_counter()
        try:
            r = func()
            ok = r.status_code == 200 and r.json().get("ok", False)
        except Exception:
            ok = False
        filas.append({"tipo": tipo, "n": i, "segundos": round(time.perf_counter() - t, 3), "ok": ok, **(extra or {})})
        print(f"  {tipo} {i}: {filas[-1]['segundos']} s  ok={ok}")
        time.sleep(1.5)              # respetar los limites de Telegram

    foto = os.path.join(CARPETA, "tmp_foto.jpg")
    cv2.imwrite(foto, leer(cap))
    for i in range(1, 11):
        medir("texto", i, lambda: requests.post(f"{api}/sendMessage", timeout=30,
              data={"chat_id": chat, "text": f"🧪 Prueba de latencia {i}/10"}))
    for i in range(1, 6):
        def enviar():
            with open(foto, "rb") as f:
                return requests.post(f"{api}/sendPhoto", data={"chat_id": chat, "caption": f"🧪 Prueba foto {i}/5"},
                                     files={"photo": f}, timeout=60)
        medir("foto", i, enviar)
    video = os.path.join(CARPETA, "tmp_video.mp4")
    for i in range(1, 4):
        frame = leer(cap)
        h, w = frame.shape[:2]
        out = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
        fin = time.time() + cfg.SEGUNDOS_VIDEO_EVIDENCIA
        while time.time() < fin:
            out.write(leer(cap))
            time.sleep(0.1)
        out.release()

        def enviar_v():
            with open(video, "rb") as f:
                return requests.post(f"{api}/sendVideo", data={"chat_id": chat, "caption": f"🧪 Prueba video {i}/3"},
                                     files={"video": f}, timeout=120)
        medir("video", i, enviar_v, {"tam_kb": round(os.path.getsize(video) / 1024, 1)})
    for tmp in (foto, video):
        try:
            os.remove(tmp)
        except OSError:
            pass
    return filas


# ==================== Analisis ====================
def a_clase(clave):
    if clave == "vacio":
        return "vacio"
    return "dueno" if clave.startswith("conocido") else "externo"


def simular(fe, con_filtro):
    """Misma logica del sistema. Con filtro: zona de duda + FRAMES_CONFIRMA seguidos.
    Sin filtro: sin zona de duda y se avisa con 1 fotograma."""
    ver = Verificador(cfg.FRAMES_CONFIRMA, cfg.SEGUNDOS_VACIO) if con_filtro else Verificador(1, 0.0)
    avisos = []
    for i, f in enumerate(fe):
        if con_filtro:
            tipo = f["tipo"]
        elif f["n_rostros"] == 0:
            tipo = "vacio"
        else:
            tipo = tipo_de_parecido(float(f["parecido_min"]), margen=0.0)
        c = ver.actualizar(tipo, cfg.DUENO.lower(), f["t_s"])
        if c:
            avisos.append((i, a_clase(c)))
    return avisos


def analizar(filas, tg, args):
    L = []
    p = L.append
    p(f"RESUMEN PRUEBA DE CAMARA v2 - {SELLO}")
    p(f"Parametros: umbral={cfg.UMBRAL_PARECIDO}, margen_duda={cfg.MARGEN_DUDA}, frames={cfg.FRAMES_CONFIRMA}, "
      f"ensayos/clase={args.ensayos}, duracion={args.duracion}s, condicion={args.condicion}")
    if not filas:
        p("Sin datos.")
        return "\n".join(L)

    m = {r: {c: 0 for c in COLUMNAS} for r in ORDEN}
    for f in filas:
        m[f["clase_real"]][f["pred"]] += 1
    total = len(filas)
    correctos = sum(m[c][c] for c in ORDEN)
    dudosos = sum(m[r]["dudoso"] for r in ORDEN)
    p(f"\nFotogramas analizados: {total}")
    p(f"Exactitud global: {correctos / total:.2%} ({correctos}/{total})")
    if total - dudosos:
        p(f"Exactitud sin contar los dudosos: {correctos / (total - dudosos):.2%} "
          f"({dudosos} fotogramas dudosos = {dudosos / total:.1%})")
    p("\nMatriz de confusion (filas = real, columnas = predicho):")
    p("            " + "".join(f"{c:>10}" for c in COLUMNAS))
    for r in ORDEN:
        p(f"{r:>10}  " + "".join(f"{m[r][c]:>10}" for c in COLUMNAS))

    p("\nPor clase: precision | sensibilidad | F1")
    f1s = []
    for c in ORDEN:
        tp = m[c][c]
        fp = sum(m[r][c] for r in ORDEN if r != c)
        fn = sum(m[c][x] for x in COLUMNAS if x != c)
        pr = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0
        f1s.append(f1)
        p(f"{c:>10}: {pr:.2%} | {rc:.2%} | {f1:.3f}")
    p(f"F1 macro: {np.mean(f1s):.3f}")

    p("\nParecido con la plantilla del dueno (fotogramas con rostro): media | min | max | n")
    for c in ORDEN:
        v = [float(f["parecido"]) for f in filas if f["clase_real"] == c and f["n_rostros"]]
        if v:
            p(f"{c:>10}: {np.mean(v):.3f} | {min(v):.3f} | {max(v):.3f} | {len(v)}")

    det = np.array([f["detector_ms"] for f in filas])
    red = np.array([f["red_ms"] for f in filas if f["n_rostros"]])
    p(f"\nDetector YuNet: media {det.mean():.1f} ms, DE {det.std():.1f}, p95 {np.percentile(det, 95):.1f} ms")
    if len(red):
        p(f"RostroNet (con espejo): media {red.mean():.1f} ms, DE {red.std():.1f}, p95 {np.percentile(red, 95):.1f} ms")
    fps = []
    for e in sorted({f["ensayo"] for f in filas}):
        ts = [f["t_s"] for f in filas if f["ensayo"] == e]
        if len(ts) > 1:
            fps.append((len(ts) - 1) / (ts[-1] - ts[0]))
    if fps:
        p(f"FPS de procesamiento: media {np.mean(fps):.1f} (min {min(fps):.1f}, max {max(fps):.1f})")

    p("\nCapa de verificacion por ensayo (avisos = dueno/externo confirmados):")
    p("ensayo | real | t_confirmacion | avisos_correctos | avisos_incorrectos | "
      "cambios_sin_filtro | avisos_incorrectos_sin_filtro")
    tot = {"ok": 0, "mal": 0, "sf_cambios": 0, "sf_mal": 0}
    tconf = []
    for e in sorted({f["ensayo"] for f in filas}):
        fe = [f for f in filas if f["ensayo"] == e]
        real = fe[0]["clase_real"]
        con, sin = simular(fe, True), simular(fe, False)
        primero = next((i for i, c in con if c == real), None)
        t_c = fe[primero]["t_s"] if primero is not None else None
        if t_c is not None and real != "vacio":
            tconf.append(t_c)
        ok = sum(1 for _, c in con if c == real and c != "vacio")
        mal = sum(1 for _, c in con if c != real and c != "vacio")
        sf_mal = sum(1 for _, c in sin if c != real and c != "vacio")
        cambios = max(len(sin) - 1, 0)
        tot["ok"] += ok; tot["mal"] += mal; tot["sf_cambios"] += cambios; tot["sf_mal"] += sf_mal
        p(f"{e:>6} | {real:>7} | {('%.2f s' % t_c) if t_c is not None else 'no confirmo':>12} | "
          f"{ok:>3} | {mal:>3} | {cambios:>4} | {sf_mal:>4}")
    p(f"TOTAL avisos correctos con filtro: {tot['ok']}")
    p(f"TOTAL avisos incorrectos: con filtro {tot['mal']}  vs  sin filtro {tot['sf_mal']}")
    p(f"TOTAL cambios de clase sin filtro: {tot['sf_cambios']}")
    if tconf:
        p(f"Tiempo hasta confirmar (dueno/externo): media {np.mean(tconf):.2f} s, "
          f"min {min(tconf):.2f}, max {max(tconf):.2f}")

    if tg:
        p("\nLatencia Telegram (s): tipo | n | media | min | max | exitos")
        for tipo in ("texto", "foto", "video"):
            v = [r["segundos"] for r in tg if r["tipo"] == tipo]
            okn = sum(1 for r in tg if r["tipo"] == tipo and r["ok"])
            if v:
                p(f"{tipo:>6} | {len(v)} | {np.mean(v):.2f} | {min(v):.2f} | {max(v):.2f} | {okn}/{len(v)}")
        kb = [r["tam_kb"] for r in tg if r.get("tam_kb")]
        if kb:
            p(f"Tamano video {cfg.SEGUNDOS_VIDEO_EVIDENCIA} s: media {np.mean(kb):.0f} KB")
    return "\n".join(L)


def guardar_csv(nombre, filas):
    if not filas:
        return
    campos = list(dict.fromkeys(k for f in filas for k in f))
    with open(os.path.join(CARPETA, nombre), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)


def main():
    ap = argparse.ArgumentParser(description="Prueba de camara + red + Telegram (datos del paper).")
    ap.add_argument("--ensayos", type=int, default=6, help="ensayos por clase")
    ap.add_argument("--duracion", type=float, default=15, help="segundos grabando por ensayo")
    ap.add_argument("--condicion", default="luz artificial (foco)")
    args = ap.parse_args()

    os.makedirs(CARPETA, exist_ok=True)
    rec = Reconocedor()
    d = cfg.DUENO.lower()
    rec.nombres, rec.matriz = [d], rec.plantillas[d][None]     # solo la plantilla del dueno
    cap = abrir_camara()
    if cap is None:
        raise SystemExit("ERROR: no se pudo abrir la camara (¿el sistema sigue corriendo?).")
    cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL)

    filas = correr_ensayos(cap, rec, args.ensayos, args.duracion, args.condicion)
    cv2.destroyAllWindows()
    guardar_csv(f"camara_frames_{SELLO}.csv", filas)

    tg = []
    try:
        medir_tg = input("\n¿Medir latencia de Telegram? Manda 18 mensajes de prueba (s/n): ").strip().lower() == "s"
    except EOFError:                  # sin teclado (p. ej. lanzado desde otro programa): si se mide
        medir_tg = True
    if medir_tg:
        tg = prueba_telegram(cap)
        guardar_csv(f"telegram_{SELLO}.csv", tg)
    cap.release()

    resumen = analizar(filas, tg, args)
    with open(os.path.join(CARPETA, f"camara_resumen_{SELLO}.txt"), "w", encoding="utf-8") as f:
        f.write(resumen)
    print("\n" + resumen)
    print(f"\nListo. Archivos en la carpeta '{CARPETA}'.")


if __name__ == "__main__":
    main()
