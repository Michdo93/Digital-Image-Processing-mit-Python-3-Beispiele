"""
Kapitel 43 - Eckenerkennung: Harris, Foerstner, FAST und Shi-Tomasi
======================================================================
Implementiert den Harris-Eckendetektor von Grund auf ueber den
Strukturtensor und vergleicht das Harris-Mass mit dem Shi-Tomasi-Mass
(kleinster Eigenwert des Strukturtensors).
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def gauss_kernel(groesse: int, sigma: float) -> np.ndarray:
    ax = np.arange(-groesse // 2 + 1, groesse // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


def falten(bild: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    gepolstert = np.pad(bild, ((ph, ph), (pw, pw)), mode="edge")
    ergebnis = np.zeros_like(bild, dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            ergebnis += kernel[i, j] * gepolstert[i:i + bild.shape[0], j:j + bild.shape[1]]
    return ergebnis


def strukturtensor(bild: np.ndarray, sigma: float = 1.0):
    """Berechnet die drei unabhaengigen Eintraege des 2x2-Strukturtensors
    M = [[Ix^2, Ix*Iy], [Ix*Iy, Iy^2]] an jedem Pixel, gemittelt ueber
    ein Gauss-Fenster."""
    gy, gx = np.gradient(bild.astype(np.float64))
    kernel = gauss_kernel(7, sigma)
    Ixx = falten(gx * gx, kernel)
    Iyy = falten(gy * gy, kernel)
    Ixy = falten(gx * gy, kernel)
    return Ixx, Iyy, Ixy


def harris_mass(Ixx, Iyy, Ixy, k: float = 0.05) -> np.ndarray:
    """R = det(M) - k * spur(M)^2 - hoch an Ecken, negativ an Kanten,
    nahe Null in glatten Bereichen."""
    det = Ixx * Iyy - Ixy ** 2
    spur = Ixx + Iyy
    return det - k * spur ** 2


def shi_tomasi_mass(Ixx, Iyy, Ixy) -> np.ndarray:
    """Kleinster Eigenwert des Strukturtensors - eine Ecke liegt vor,
    wenn SELBST der kleinere Eigenwert schon gross ist."""
    spur = Ixx + Iyy
    det = Ixx * Iyy - Ixy ** 2
    diskriminante = np.sqrt(np.clip((spur / 2) ** 2 - det, 0, None))
    return spur / 2 - diskriminante


def lokale_maxima(mass: np.ndarray, schwelle: float, radius: int = 5):
    """Non-Maximum-Suppression: behaelt nur Punkte, die in ihrer
    Nachbarschaft das Maximum sind und ueber der Schwelle liegen."""
    ergebnisse = []
    Z, S = mass.shape
    for z in range(radius, Z - radius):
        for s in range(radius, S - radius):
            wert = mass[z, s]
            if wert < schwelle:
                continue
            fenster = mass[z - radius:z + radius + 1, s - radius:s + radius + 1]
            if wert == fenster.max():
                ergebnisse.append((s, z))
    return ergebnisse


if __name__ == "__main__":
    bild = testbild_grau()
    Ixx, Iyy, Ixy = strukturtensor(bild, sigma=1.5)

    harris = harris_mass(Ixx, Iyy, Ixy)
    shi_tomasi = shi_tomasi_mass(Ixx, Iyy, Ixy)

    ecken_harris = lokale_maxima(harris, schwelle=0.01 * harris.max())
    ecken_shi = lokale_maxima(shi_tomasi, schwelle=0.1 * shi_tomasi.max())

    fig, achsen = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, ecken, titel in zip(
        achsen, [ecken_harris, ecken_shi], ["Harris-Ecken", "Shi-Tomasi-Ecken"]
    ):
        ax.imshow(bild, cmap="gray")
        if ecken:
            xs, ys = zip(*ecken)
            ax.scatter(xs, ys, s=18, facecolors="none", edgecolors="red", linewidths=1.2)
        ax.set_title(f"{titel} ({len(ecken)} gefunden)")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel43_eckenerkennung.png"), dpi=150)
    plt.close()

    print(f"Harris: {len(ecken_harris)} Ecken, Shi-Tomasi: {len(ecken_shi)} Ecken")
