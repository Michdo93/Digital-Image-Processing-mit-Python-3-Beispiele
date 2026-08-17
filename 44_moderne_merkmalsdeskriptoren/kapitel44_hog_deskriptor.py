"""
Kapitel 44 - Moderne Merkmalsdeskriptoren: SIFT, BRIEF, ORB, CENSURE, DAISY, HOG
====================================================================================
Implementiert einen vereinfachten HOG-Deskriptor (Histogram of Oriented
Gradients) von Grund auf: das Bild wird in Zellen zerlegt, in jeder
Zelle wird ein Histogramm der Gradientenrichtungen (gewichtet mit dem
Gradientenbetrag) gebildet.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def gradientenbild(bild: np.ndarray):
    gy, gx = np.gradient(bild.astype(np.float64))
    betrag = np.sqrt(gx ** 2 + gy ** 2)
    richtung = np.arctan2(gy, gx) % np.pi  # ungerichtet: 0..180 Grad
    return betrag, richtung


def hog_deskriptor(bild: np.ndarray, zellgroesse: int = 8, bins: int = 9):
    """Zerlegt das Bild in zellgroesse x zellgroesse Zellen und bildet
    pro Zelle ein Histogramm der Gradientenrichtungen (0-180 Grad),
    gewichtet mit dem Gradientenbetrag."""
    betrag, richtung = gradientenbild(bild)
    Z, S = bild.shape
    zellen_z, zellen_s = Z // zellgroesse, S // zellgroesse
    histogramme = np.zeros((zellen_z, zellen_s, bins))

    bin_breite = np.pi / bins
    for zz in range(zellen_z):
        for zs in range(zellen_s):
            teil_betrag = betrag[zz * zellgroesse:(zz + 1) * zellgroesse,
                                  zs * zellgroesse:(zs + 1) * zellgroesse]
            teil_richtung = richtung[zz * zellgroesse:(zz + 1) * zellgroesse,
                                      zs * zellgroesse:(zs + 1) * zellgroesse]
            bin_indizes = np.clip((teil_richtung / bin_breite).astype(int), 0, bins - 1)
            for b in range(bins):
                histogramme[zz, zs, b] = teil_betrag[bin_indizes == b].sum()
    return histogramme


def hog_visualisieren(histogramme: np.ndarray, zellgroesse: int) -> np.ndarray:
    """Zeichnet fuer jede Zelle eine kleine Linie je Richtungs-Bin, deren
    Laenge proportional zur Histogramm-Staerke ist - die klassische
    HOG-"Buerstenhaar"-Visualisierung."""
    zellen_z, zellen_s, bins = histogramme.shape
    darstellung = np.zeros((zellen_z * zellgroesse, zellen_s * zellgroesse))
    bin_winkel = np.linspace(0, np.pi, bins, endpoint=False) + np.pi / (2 * bins)

    yy_lok, xx_lok = np.mgrid[0:zellgroesse, 0:zellgroesse]
    mitte = zellgroesse / 2

    for zz in range(zellen_z):
        for zs in range(zellen_s):
            staerken = histogramme[zz, zs]
            if staerken.max() == 0:
                continue
            staerken = staerken / staerken.max()
            for b, w in enumerate(bin_winkel):
                laenge = staerken[b] * (zellgroesse / 2 - 1)
                dx, dy = np.cos(w) * laenge, np.sin(w) * laenge
                n = max(int(2 * laenge), 1)
                for t in np.linspace(-1, 1, n):
                    px = int(round(mitte + t * dx))
                    py = int(round(mitte + t * dy))
                    if 0 <= py < zellgroesse and 0 <= px < zellgroesse:
                        darstellung[zz * zellgroesse + py, zs * zellgroesse + px] = staerken[b]
    return darstellung


if __name__ == "__main__":
    bild = testbild_grau()
    histogramme = hog_deskriptor(bild, zellgroesse=8, bins=9)
    darstellung = hog_visualisieren(histogramme, zellgroesse=8)

    fig, achsen = plt.subplots(1, 2, figsize=(11, 5.5))
    achsen[0].imshow(bild, cmap="gray")
    achsen[0].set_title("Original")
    achsen[0].axis("off")

    achsen[1].imshow(darstellung, cmap="gray")
    achsen[1].set_title("HOG-Deskriptor (Gradientenrichtungen pro Zelle)")
    achsen[1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel44_hog.png"), dpi=150)
    plt.close()

    print("HOG-Histogramm-Form (Zellen_Z, Zellen_S, Bins):", histogramme.shape)
