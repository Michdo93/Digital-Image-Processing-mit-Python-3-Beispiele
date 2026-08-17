"""
Kapitel 25 - Kantendetektion mit dem Canny-Verfahren
========================================================================
In Kapitel 10 haben wir mit dem Sobel-Operator bereits eine einfache
Kantenerkennung gebaut: Gradientenbetrag berechnen, fertig. Der
Sobel-Operator liefert aber ein "verwaschenes" Kantenbild -- mehrere
Pixel breit, und auch schwaches Rauschen wird schon als Kante erkannt.
John Canny hat 1986 drei Kriterien formuliert, die ein *gutes*
Kantenerkennungsverfahren erfuellen sollte:

1. Geringe Fehlerrate: moeglichst alle echten Kanten finden, keine
   falschen Kanten erzeugen.
2. Gute Lokalisierung: die gefundene Kante soll moeglichst genau auf
   der tatsaechlichen Kante liegen.
3. Eindeutige Antwort: pro echter Kante genau eine erkannte Kante,
   nicht mehrere parallele Linien.

Der nach ihm benannte Canny-Algorithmus setzt das in vier Schritten um,
die wir hier alle selbst aus Matrizen zusammenbauen.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


# ------------------------------------------------------------------
# Schritt 0: Faltung (wie in Kapitel 10) -- hier lokal, um das Kapitel
# eigenstaendig lauffaehig zu halten.
# ------------------------------------------------------------------

def falten(bild: np.ndarray, kern: np.ndarray) -> np.ndarray:
    kz, ks = kern.shape
    rz, rs = kz // 2, ks // 2
    gepolstert = np.pad(bild, ((rz, rz), (rs, rs)), mode="edge")
    ausgabe = np.zeros_like(bild, dtype=np.float64)
    for i in range(kz):
        for j in range(ks):
            ausgabe += kern[i, j] * gepolstert[i:i + bild.shape[0], j:j + bild.shape[1]]
    return ausgabe


def gauss_kern(groesse: int, sigma: float) -> np.ndarray:
    r = groesse // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    kern = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return kern / kern.sum()


# ------------------------------------------------------------------
# Schritt 1: Gaussche Glaettung (reduziert Rauschen vor der Ableitung)
# ------------------------------------------------------------------

def schritt1_glaetten(bild: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    return falten(bild, gauss_kern(5, sigma))


# ------------------------------------------------------------------
# Schritt 2: Gradientenbetrag und -richtung (Sobel-Ableitungen)
# ------------------------------------------------------------------

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)


def schritt2_gradient(bild_geglaettet: np.ndarray):
    gx = falten(bild_geglaettet, SOBEL_X)
    gy = falten(bild_geglaettet, SOBEL_Y)
    betrag = np.sqrt(gx ** 2 + gy ** 2)
    richtung = np.arctan2(gy, gx)  # Bogenmass, -pi..pi
    return betrag, richtung


# ------------------------------------------------------------------
# Schritt 3: Non-Maximum-Suppression -- macht aus breiten "Kantenwaellen"
# eine einzelne, ein Pixel breite Linie (Kriterium 3: Eindeutigkeit)
# ------------------------------------------------------------------

def schritt3_non_maximum_unterdrueckung(betrag: np.ndarray, richtung: np.ndarray) -> np.ndarray:
    Z, S = betrag.shape
    ausgabe = np.zeros_like(betrag)
    # Richtung auf 4 diskrete Richtungen runden: 0, 45, 90, 135 Grad
    winkel = np.rad2deg(richtung) % 180

    gepolstert = np.pad(betrag, 1, mode="constant")

    for z in range(Z):
        for s in range(S):
            w = winkel[z, s]
            zp, sp = z + 1, s + 1  # Index im gepolsterten Array
            if w < 22.5 or w >= 157.5:
                nachbarn = (gepolstert[zp, sp - 1], gepolstert[zp, sp + 1])       # horizontal
            elif w < 67.5:
                nachbarn = (gepolstert[zp - 1, sp + 1], gepolstert[zp + 1, sp - 1])  # 45 Grad
            elif w < 112.5:
                nachbarn = (gepolstert[zp - 1, sp], gepolstert[zp + 1, sp])       # vertikal
            else:
                nachbarn = (gepolstert[zp - 1, sp - 1], gepolstert[zp + 1, sp + 1])  # 135 Grad

            if betrag[z, s] >= nachbarn[0] and betrag[z, s] >= nachbarn[1]:
                ausgabe[z, s] = betrag[z, s]
    return ausgabe


# ------------------------------------------------------------------
# Schritt 4: Doppel-Schwellenwert + Hysterese (Kriterium 1: keine
# schwachen Rauschkanten, aber schwache *echte* Kanten trotzdem behalten,
# wenn sie an eine starke Kante angrenzen)
# ------------------------------------------------------------------

def schritt4_hysterese(unterdrueckt: np.ndarray, t_niedrig: float, t_hoch: float) -> np.ndarray:
    stark = unterdrueckt >= t_hoch
    schwach = (unterdrueckt >= t_niedrig) & ~stark

    ergebnis = stark.copy()
    Z, S = unterdrueckt.shape
    gepolstert = np.pad(stark, 1, mode="constant")

    # Iterativ: eine schwache Kante wird uebernommen, wenn sie direkt an
    # eine (bereits akzeptierte) starke Kante angrenzt.
    geaendert = True
    akzeptiert = stark.copy()
    while geaendert:
        geaendert = False
        gepolstert = np.pad(akzeptiert, 1, mode="constant")
        for z in range(Z):
            for s in range(S):
                if schwach[z, s] and not akzeptiert[z, s]:
                    nachbarschaft = gepolstert[z:z + 3, s:s + 3]
                    if nachbarschaft.any():
                        akzeptiert[z, s] = True
                        geaendert = True
    return akzeptiert.astype(np.float64)


def canny(bild: np.ndarray, sigma: float = 1.2,
          t_niedrig: float = 0.10, t_hoch: float = 0.25) -> np.ndarray:
    """Fasst alle vier Schritte zum vollstaendigen Canny-Kantenbild
    zusammen: Glaetten -> Gradient -> Non-Maximum-Suppression ->
    Doppel-Schwellenwert mit Hysterese."""
    geglaettet = schritt1_glaetten(bild, sigma)
    betrag, richtung = schritt2_gradient(geglaettet)
    betrag_normiert = betrag / (betrag.max() + 1e-12)
    unterdrueckt = schritt3_non_maximum_unterdrueckung(betrag_normiert, richtung)
    return schritt4_hysterese(unterdrueckt, t_niedrig, t_hoch)


def sobel_kantenbild(bild: np.ndarray) -> np.ndarray:
    """Der einfache Sobel-Kantenbetrag aus Kapitel 10, hier als
    Vergleichsbasis fuer den deutlich aufwendigeren Canny-Algorithmus."""
    gx = falten(bild, SOBEL_X)
    gy = falten(bild, SOBEL_Y)
    betrag = np.sqrt(gx ** 2 + gy ** 2)
    return betrag / (betrag.max() + 1e-12)


def demo():
    bild = testbild_grau(128)  # kleinere Groesse, die Non-Maximum-Suppression laeuft in Python-Schleifen

    geglaettet = schritt1_glaetten(bild)
    betrag, richtung = schritt2_gradient(geglaettet)
    betrag_normiert = betrag / (betrag.max() + 1e-12)
    unterdrueckt = schritt3_non_maximum_unterdrueckung(betrag_normiert, richtung)
    kanten = schritt4_hysterese(unterdrueckt, t_niedrig=0.10, t_hoch=0.25)

    sobel = sobel_kantenbild(bild)

    # --- Die vier Zwischenschritte des Canny-Verfahrens ---
    fig1, achsen1 = plt.subplots(1, 5, figsize=(14, 3))
    schritte = [
        ("Original", bild),
        ("1) Gauss-geglaettet", geglaettet),
        ("2) Gradientenbetrag", betrag_normiert),
        ("3) Non-Max-Suppr.", unterdrueckt),
        ("4) Hysterese\n(fertige Kanten)", kanten),
    ]
    for ax, (titel, b) in zip(achsen1, schritte):
        ax.imshow(b, cmap="gray")
        ax.set_title(titel, fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel25_canny_schritte.png"), dpi=120)

    # --- Sobel vs. Canny im direkten Vergleich ---
    fig2, achsen2 = plt.subplots(1, 3, figsize=(9, 3.2))
    achsen2[0].imshow(bild, cmap="gray")
    achsen2[0].set_title("Original")
    achsen2[1].imshow(sobel, cmap="gray")
    achsen2[1].set_title("Sobel (Kapitel 10)\nbreite \"Kantenwaelle\"")
    achsen2[2].imshow(kanten, cmap="gray")
    achsen2[2].set_title("Canny\nduenne, eindeutige Linie")
    for a in achsen2:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel25_sobel_vs_canny.png"), dpi=120)

    print(f"Anteil Kantenpixel (Sobel, > 0.3):  {(sobel > 0.3).mean():.4f}")
    print(f"Anteil Kantenpixel (Canny):         {kanten.mean():.4f}")
    print("Kapitel 25 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
