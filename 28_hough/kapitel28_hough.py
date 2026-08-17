"""
Kapitel 28 - Hough-Transformation
===================================
Kantenpixel allein sagen noch nicht, ob und welche geometrischen
Formen (z. B. Geraden) im Bild stecken - vor allem, wenn Kanten
unterbrochen oder verrauscht sind. Die Hough-Transformation loest das,
indem jeder Kantenpixel "abstimmt", durch welche moeglichen Geraden er
verlaufen koennte - Geraden, fuer die viele Pixel gemeinsam stimmen,
werden als echte Linien im Bild erkannt.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))


def kanten_finden(bild: np.ndarray, schwelle: float = 0.2) -> np.ndarray:
    """Einfacher Sobel-Betrag als Kantenbild (vgl. Kapitel 10/25),
    anschliessend per Schwellwert binarisiert -- die Eingabe fuer die
    Hough-Transformation."""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    sobel_y = sobel_x.T
    gepolstert = np.pad(bild, 1, mode="edge")
    Z, S = bild.shape
    gx = np.zeros_like(bild)
    gy = np.zeros_like(bild)
    for z in range(Z):
        for s in range(S):
            fenster = gepolstert[z:z + 3, s:s + 3]
            gx[z, s] = np.sum(fenster * sobel_x)
            gy[z, s] = np.sum(fenster * sobel_y)
    betrag = np.sqrt(gx ** 2 + gy ** 2)
    betrag /= (betrag.max() + 1e-12)
    return (betrag > schwelle).astype(np.uint8)


def hough_transformation(kantenbild: np.ndarray, anzahl_winkel: int = 180):
    """Hough-Transformation fuer Geraden in der (rho, theta)-
    Parametrisierung: rho = x*cos(theta) + y*sin(theta). Fuer jeden
    Kantenpixel wird fuer jeden diskreten Winkel theta das passende rho
    berechnet und im Akkumulator-Array um 1 erhoeht ("Abstimmung"). Ein
    lokales Maximum im Akkumulator entspricht einer Geraden, auf der
    viele Kantenpixel liegen."""
    Z, S = kantenbild.shape
    diagonale = int(np.ceil(np.sqrt(Z ** 2 + S ** 2)))
    thetas = np.linspace(-np.pi / 2, np.pi / 2, anzahl_winkel, endpoint=False)
    rhos = np.arange(-diagonale, diagonale + 1)
    akkumulator = np.zeros((len(rhos), len(thetas)), dtype=int)

    ys, xs = np.nonzero(kantenbild)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    for x, y in zip(xs, ys):
        rho_werte = x * cos_t + y * sin_t
        rho_indizes = np.round(rho_werte).astype(int) + diagonale
        for i, r in enumerate(rho_indizes):
            akkumulator[r, i] += 1

    return akkumulator, rhos, thetas


def staerkste_geraden(akkumulator: np.ndarray, rhos, thetas, anzahl: int = 4,
                      sperrradius_rho: int = 10, sperrradius_theta: int = 10):
    """Liest die `anzahl` staerksten Maxima (meiste Stimmen) aus dem
    Akkumulator aus. Nach jedem Treffer wird eine kleine Umgebung um
    dessen (rho, theta)-Position im Akkumulator auf 0 gesetzt
    (Nicht-Maximum-Unterdrueckung) - sonst wuerden mehrere benachbarte
    Zellen derselben physikalischen Geraden als eigene Treffer
    gezaehlt."""
    arbeitskopie = akkumulator.copy()
    ergebnisse = []
    for _ in range(anzahl):
        idx = np.argmax(arbeitskopie)
        r, t = np.unravel_index(idx, arbeitskopie.shape)
        staerke = arbeitskopie[r, t]
        if staerke <= 0:
            break
        ergebnisse.append((rhos[r], thetas[t], int(staerke)))

        r0, r1 = max(0, r - sperrradius_rho), min(arbeitskopie.shape[0], r + sperrradius_rho + 1)
        t0, t1 = max(0, t - sperrradius_theta), min(arbeitskopie.shape[1], t + sperrradius_theta + 1)
        arbeitskopie[r0:r1, t0:t1] = 0

    return ergebnisse


def gerade_zeichnen(achse, rho: float, theta: float, groesse: int):
    """Zeichnet die durch (rho, theta) beschriebene Gerade als Linie
    ueber das Bild."""
    if abs(np.sin(theta)) > 1e-6:
        x_werte = np.array([0, groesse - 1])
        y_werte = (rho - x_werte * np.cos(theta)) / np.sin(theta)
    else:
        y_werte = np.array([0, groesse - 1])
        x_werte = np.full_like(y_werte, rho / np.cos(theta))
    achse.plot(x_werte, y_werte, "r-", linewidth=1.5)


def hough_kreise(kantenbild: np.ndarray, radius_bereich) -> tuple:
    """Hough-Transformation fuer Kreise: statt einem 2D-Akkumulator
    (rho, theta) fuer Geraden braucht ein Kreis drei Parameter
    (Mittelpunkt a, b und Radius r) - der Akkumulator ist deshalb
    3-dimensional. Fuer jeden Kantenpixel und jeden Kandidatenradius r
    werden alle Mittelpunkte abgestimmt, die im Abstand r von diesem
    Pixel liegen (ein ganzer Kreis von Kandidaten je Pixel/Radius-Paar)."""
    Z, S = kantenbild.shape
    akkumulator = np.zeros((Z, S, len(radius_bereich)), dtype=int)
    ys, xs = np.nonzero(kantenbild)

    winkel = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    cos_w, sin_w = np.cos(winkel), np.sin(winkel)

    for ri, r in enumerate(radius_bereich):
        for x, y in zip(xs, ys):
            a_kandidaten = np.round(x - r * cos_w).astype(int)
            b_kandidaten = np.round(y - r * sin_w).astype(int)
            gueltig = (a_kandidaten >= 0) & (a_kandidaten < S) & \
                      (b_kandidaten >= 0) & (b_kandidaten < Z)
            for a, b in zip(a_kandidaten[gueltig], b_kandidaten[gueltig]):
                akkumulator[b, a, ri] += 1
    return akkumulator, radius_bereich


def staerkste_kreise(akkumulator: np.ndarray, radius_bereich, anzahl: int = 1):
    """Liest die `anzahl` staerksten Kreis-Kandidaten (a, b, r, Stimmen)
    aus dem 3D-Akkumulator aus."""
    flach = akkumulator.copy()
    ergebnisse = []
    for _ in range(anzahl):
        idx = np.unravel_index(np.argmax(flach), flach.shape)
        b, a, ri = idx
        stimmen = flach[idx]
        if stimmen == 0:
            break
        ergebnisse.append((a, b, radius_bereich[ri], stimmen))
        # Umgebung sperren, damit derselbe Kreis nicht mehrfach gefunden wird
        b0, b1 = max(0, b - 5), min(flach.shape[0], b + 6)
        a0, a1 = max(0, a - 5), min(flach.shape[1], a + 6)
        flach[b0:b1, a0:a1, :] = 0
    return ergebnisse


def hough_ellipsen_achsenparallel(kantenbild: np.ndarray, a_bereich, b_bereich) -> dict:
    """Vereinfachte Hough-Transformation fuer ACHSENPARALLELE Ellipsen
    (Mittelpunkt (cx,cy), Halbachsen a und b, kein Rotationswinkel).
    Eine allgemeine Ellipse haette 5 Freiheitsgrade (cx, cy, a, b,
    Rotationswinkel) - der Suchraum waechst dann so stark, dass ein
    direkter Voting-Akkumulator wie bei Kreisen nicht mehr praktikabel
    ist. Wir beschraenken uns deshalb auf den achsenparallelen
    Spezialfall mit 4 Freiheitsgraden und nutzen ein Dictionary statt
    eines dichten Arrays, da (cx, cy, a, b) einen sehr grossen,
    duenn besetzten Suchraum aufspannt."""
    Z, S = kantenbild.shape
    ys, xs = np.nonzero(kantenbild)
    stimmen = {}

    winkel = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    cos_w, sin_w = np.cos(winkel), np.sin(winkel)

    for a in a_bereich:
        for b in b_bereich:
            for x, y in zip(xs, ys):
                cx_kandidaten = np.round(x - a * cos_w).astype(int)
                cy_kandidaten = np.round(y - b * sin_w).astype(int)
                gueltig = (cx_kandidaten >= 0) & (cx_kandidaten < S) & \
                          (cy_kandidaten >= 0) & (cy_kandidaten < Z)
                for cx, cy in zip(cx_kandidaten[gueltig], cy_kandidaten[gueltig]):
                    schluessel = (cx, cy, a, b)
                    stimmen[schluessel] = stimmen.get(schluessel, 0) + 1
    return stimmen


def _testbild_linien(groesse: int = 128) -> np.ndarray:
    """Erzeugt ein einfaches Binärbild mit drei geraden Liniensegmenten
    unterschiedlicher Orientierung -- anschaulicher für die
    Hough-Transformation als ein Schachbrettmuster mit vielen
    gleichwertigen Kanten."""
    bild = np.zeros((groesse, groesse))
    y, x = np.mgrid[0:groesse, 0:groesse]

    waagerecht = (np.abs(y - 30) < 1) & (x > 10) & (x < groesse - 10)
    senkrecht = (np.abs(x - 90) < 1) & (y > 10) & (y < groesse - 10)
    diagonal = (np.abs((y - x) - 10) < 1) & (x > 10) & (x < groesse - 30)
    bild[waagerecht | senkrecht | diagonal] = 1.0
    return bild


def demo():
    bild = _testbild_linien(128)
    kanten = bild.astype(np.uint8)

    akkumulator, rhos, thetas = hough_transformation(kanten, anzahl_winkel=180)
    geraden = staerkste_geraden(akkumulator, rhos, thetas, anzahl=3)

    fig, achsen = plt.subplots(1, 3, figsize=(12, 4.2))
    achsen[0].imshow(bild, cmap="gray")
    achsen[0].set_title("Original")
    achsen[1].imshow(kanten, cmap="gray")
    achsen[1].set_title("Kantenbild")
    achsen[2].imshow(bild, cmap="gray")
    achsen[2].set_xlim(0, bild.shape[1] - 1)
    achsen[2].set_ylim(bild.shape[0] - 1, 0)
    for rho, theta, stimmen in geraden:
        gerade_zeichnen(achsen[2], rho, theta, bild.shape[0])
    achsen[2].set_title(f"{len(geraden)} stärkste\nHough-Geraden")

    for a in achsen:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel28_hough.png"), dpi=120)
    print("Kapitel 28 Demo abgeschlossen, Grafik gespeichert.")
    for rho, theta, stimmen in geraden:
        print(f"  rho={rho:.1f}, theta={np.degrees(theta):.1f}°, Stimmen={stimmen}")

    # --- Kreis-Hough auf einem synthetischen Kreisbild ---
    groesse = 80
    yy, xx = np.mgrid[0:groesse, 0:groesse]
    kreisbild = (np.abs(np.sqrt((xx - 40) ** 2 + (yy - 40) ** 2) - 22) < 1).astype(np.uint8)
    akk_kreis, radien = hough_kreise(kreisbild, range(15, 30))
    kreise = staerkste_kreise(akk_kreis, radien, anzahl=1)

    # --- Ellipsen-Hough auf einem kleinen synthetischen Ellipsenbild ---
    groesse_e = 56
    yy2, xx2 = np.mgrid[0:groesse_e, 0:groesse_e]
    ellipsenbild = (np.abs(((xx2 - 28) / 16) ** 2 + ((yy2 - 28) / 10) ** 2 - 1) < 0.06).astype(np.uint8)
    stimmen_ellipse = hough_ellipsen_achsenparallel(ellipsenbild, range(13, 19), range(8, 12))
    cx, cy, a_achse, b_achse = max(stimmen_ellipse.items(), key=lambda kv: kv[1])[0]

    fig2, achsen2 = plt.subplots(1, 2, figsize=(8, 4))
    achsen2[0].imshow(kreisbild, cmap="gray")
    for (a, b, r, _) in kreise:
        kreis_theta = np.linspace(0, 2 * np.pi, 100)
        achsen2[0].plot(a + r * np.cos(kreis_theta), b + r * np.sin(kreis_theta), "r-", linewidth=1.5)
    achsen2[0].set_title(f"Kreis-Hough\ngefunden: a={kreise[0][0]}, b={kreise[0][1]}, r={kreise[0][2]}", fontsize=9)

    achsen2[1].imshow(ellipsenbild, cmap="gray")
    ellipse_theta = np.linspace(0, 2 * np.pi, 100)
    achsen2[1].plot(cx + a_achse * np.cos(ellipse_theta), cy + b_achse * np.sin(ellipse_theta), "r-", linewidth=1.5)
    achsen2[1].set_title(f"Ellipsen-Hough\ngefunden: a={a_achse}, b={b_achse}", fontsize=9)

    for a in achsen2:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel28_kreis_ellipse.png"), dpi=120)
    print(f"Kreis-Hough: gefunden a={kreise[0][0]}, b={kreise[0][1]}, r={kreise[0][2]}")
    print(f"Ellipsen-Hough: gefunden cx={cx}, cy={cy}, a={a_achse}, b={b_achse}")


if __name__ == "__main__":
    demo()
