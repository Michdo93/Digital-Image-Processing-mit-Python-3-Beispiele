"""
Kapitel 15 - Radon-Transformation
===================================
Berechnet das Sinogramm eines einfachen Testbilds (Summe der Grauwerte
entlang paralleler Strahlen fuer viele Projektionswinkel) sowie eine
einfache (ungefilterte) Rueckprojektion zur Rekonstruktion. Die Rotation
wird - wie in Kapitel 7 - von Grund auf per Rueckwaertsabbildung mit
Nearest-Neighbour-Zuordnung berechnet, ganz ohne zusaetzliche
Bildverarbeitungs-Bibliothek.
"""
import os
import numpy as np
import matplotlib.pyplot as plt


def drehen(bild: np.ndarray, phi_grad: float) -> np.ndarray:
    """Dreht eine quadratische Bildmatrix um ihren Mittelpunkt.

    Nutzt Rueckwaertsabbildung: fuer jeden Zielpixel wird die passende
    Quellposition berechnet (vektorisiert ueber ein Koordinatengitter),
    Werte ausserhalb des Bildes werden zu Null (kein Signal ausserhalb
    des Objekts, wie beim Sinogramm gewuenscht).
    """
    Z, S = bild.shape
    phi = np.deg2rad(phi_grad)

    yy, xx = np.mgrid[0:Z, 0:S]
    xk = xx - S / 2
    yk = yy - Z / 2

    xq = np.cos(phi) * xk + np.sin(phi) * yk + S / 2
    yq = -np.sin(phi) * xk + np.cos(phi) * yk + Z / 2

    xq_i = np.round(xq).astype(int)
    yq_i = np.round(yq).astype(int)

    gueltig = (xq_i >= 0) & (xq_i < S) & (yq_i >= 0) & (yq_i < Z)
    ergebnis = np.zeros_like(bild)
    ergebnis[gueltig] = bild[yq_i[gueltig], xq_i[gueltig]]
    return ergebnis


def radon_transformation(bild: np.ndarray, winkel: np.ndarray) -> np.ndarray:
    """Berechnet die Radon-Transformation (das Sinogramm) eines Bildes:
    fuer jeden Winkel wird das Bild gedreht und spaltenweise aufsummiert
    - jede Summe entspricht einem Linienintegral durch das Bild in
    genau dieser Richtung."""
    sinogramm = np.zeros((bild.shape[0], len(winkel)))
    for i, w in enumerate(winkel):
        gedreht = drehen(bild, w)
        sinogramm[:, i] = gedreht.sum(axis=1)
    return sinogramm


def einfache_rueckprojektion(sinogramm: np.ndarray, winkel: np.ndarray, groesse: int) -> np.ndarray:
    """Ungefilterte Rueckprojektion: "verschmiert" jede Projektion
    zurueck ins Bild und summiert alle Winkel auf. Liefert ein
    unscharfes, aber gut erkennbares Ergebnis - das typische
    Weichzeichnungs-Artefakt echter CT-Rekonstruktion ohne Filterung."""
    rekonstruktion = np.zeros((groesse, groesse))
    for i, w in enumerate(winkel):
        streifen = np.tile(sinogramm[:, i], (groesse, 1)).T
        rekonstruktion += drehen(streifen, -w)
    return rekonstruktion / len(winkel)


if __name__ == "__main__":
    groesse = 128
    yy, xx = np.mgrid[0:groesse, 0:groesse]
    bild = np.zeros((groesse, groesse))
    bild[(xx - 64) ** 2 + (yy - 64) ** 2 < 50 ** 2] = 0.5
    bild[(xx - 80) ** 2 + (yy - 64) ** 2 < 15 ** 2] = 1.0

    winkel = np.linspace(0.0, 180.0, 180, endpoint=False)
    sinogramm = radon_transformation(bild, winkel)
    rekonstruktion = einfache_rueckprojektion(sinogramm, winkel, groesse)

    fig, achsen = plt.subplots(1, 3, figsize=(12, 4))
    achsen[0].imshow(bild, cmap="gray")
    achsen[0].set_title("Original")
    achsen[0].axis("off")

    achsen[1].imshow(sinogramm, cmap="gray", aspect="auto",
                      extent=(0, 180, 0, groesse))
    achsen[1].set_title("Sinogramm")
    achsen[1].set_xlabel("Projektionswinkel (Grad)")
    achsen[1].set_ylabel("Detektorposition")

    achsen[2].imshow(rekonstruktion, cmap="gray")
    achsen[2].set_title("Ungefilterte Rueckprojektion")
    achsen[2].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel15_radon_sinogramm.png"), dpi=150)
    plt.close()

    print("Sinogramm-Form:", sinogramm.shape)
