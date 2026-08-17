"""
Kapitel 41 - Hauptachsentransformation (PCA)
===============================================
Die Hauptachsentransformation (Principal Component Analysis, PCA)
findet fuer eine Wolke von Datenpunkten die Richtungen der groessten
Streuung (Varianz) -- die Hauptachsen. In der Bildverarbeitung wird sie
u. a. genutzt, um:
- die Orientierung eines Objekts im Bild zu bestimmen (z. B. Ausrichtung
  einer erkannten Form),
- die drei Farbkanaele eines Bildes zu entkoppeln (aehnlich wie in
  Kapitel 8, aber mit einer aus den Bilddaten selbst berechneten statt
  einer festen Transformationsmatrix).

Ablauf:
1. Datenpunkte um ihren Mittelwert zentrieren.
2. Kovarianzmatrix berechnen.
3. Eigenwerte/Eigenvektoren der Kovarianzmatrix bestimmen -- die
   Eigenvektoren sind die Hauptachsen, die Eigenwerte geben an, wie viel
   Varianz auf jeder Achse liegt.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def hauptachsen_der_objektregion(bild_binaer: np.ndarray):
    """Bestimmt Schwerpunkt und Hauptachsen (Orientierung) einer
    binaeren Objektregion (z. B. eines segmentierten Objekts):
    1. Koordinaten (x,y) aller Vordergrundpixel als Punktwolke auffassen.
    2. Schwerpunkt (Mittelwert) berechnen und abziehen (zentrieren).
    3. Kovarianzmatrix der zentrierten Koordinaten, daraus Eigenwerte
       und Eigenvektoren -- die Eigenvektoren sind die Hauptachsen.

    Rueckgabe: (schwerpunkt_xy, hauptachsen_richtungen, eigenwerte)
    """
    ys, xs = np.nonzero(bild_binaer)
    punkte = np.stack([xs, ys], axis=1).astype(np.float64)

    schwerpunkt = punkte.mean(axis=0)
    zentriert = punkte - schwerpunkt

    kovarianz = np.cov(zentriert, rowvar=False)
    eigenwerte, eigenvektoren = np.linalg.eigh(kovarianz)

    # np.linalg.eigh liefert aufsteigend sortierte Eigenwerte -> umkehren,
    # damit die Hauptachse mit der groessten Varianz zuerst kommt.
    reihenfolge = np.argsort(-eigenwerte)
    return schwerpunkt, eigenvektoren[:, reihenfolge], eigenwerte[reihenfolge]


def farbkanaele_dekorrelieren(bild_rgb: np.ndarray):
    """Wendet PCA auf die drei Farbkanaele eines RGB-Bildes an: liefert
    eine Transformationsmatrix, die R/G/B in drei unkorrelierte
    Komponenten ueberfuehrt (analog zur festen Matrix aus Kapitel 8,
    hier aber direkt aus den Bilddaten berechnet)."""
    pixel = bild_rgb.reshape(-1, 3).astype(np.float64)
    mittelwert = pixel.mean(axis=0)
    zentriert = pixel - mittelwert

    kovarianz = np.cov(zentriert, rowvar=False)
    eigenwerte, eigenvektoren = np.linalg.eigh(kovarianz)
    reihenfolge = np.argsort(-eigenwerte)
    hauptachsen = eigenvektoren[:, reihenfolge]

    transformiert = zentriert @ hauptachsen
    komponenten = [transformiert[:, i].reshape(bild_rgb.shape[:2]) for i in range(3)]
    return komponenten, eigenwerte[reihenfolge]


def kovarianzmatrix_manuell(zufallsvektoren: np.ndarray) -> np.ndarray:
    """Berechnet die Kovarianzmatrix exakt nach der Formel

        Cx = (1/M) * sum_k [ xk * xk^T ]  -  mx * mx^T

    aus einer Liste von Spaltenvektoren xk (Zeilen von
    'zufallsvektoren'). Diese Zwei-Schritt-Form (erst die
    Summe der Aussenprodukte, dann den Mittelwert-Term abziehen)
    entspricht der klassischen Herleitung aus der GDV-Vorlesung und
    ist rechnerisch identisch zu np.cov()."""
    M = zufallsvektoren.shape[0]
    mx = zufallsvektoren.mean(axis=0)

    summe_aussenprodukte = np.zeros((zufallsvektoren.shape[1], zufallsvektoren.shape[1]))
    for xk in zufallsvektoren:
        summe_aussenprodukte += np.outer(xk, xk)
    summe_aussenprodukte /= M

    return summe_aussenprodukte - np.outer(mx, mx)


def beispiel_aus_vorlesung():
    """Rechnet ein Lehrbuchbeispiel nach: drei kleine 2x2-Binaerbilder
    A, B, C werden pixelweise zu vier Zufallsvektoren x1..x4
    zusammengefasst (jeder Vektor enthaelt den Grauwert von A, B und C
    an derselben Pixelposition). Gesucht ist die Kovarianzmatrix
    zwischen den drei Bildern."""
    bild_a = np.array([[0, 1], [1, 1]])
    bild_b = np.array([[0, 0], [1, 0]])
    bild_c = np.array([[0, 0], [0, 1]])

    # Ein Zufallsvektor pro Bildpunkt: (Wert aus A, Wert aus B, Wert aus C)
    zufallsvektoren = np.stack([bild_a.ravel(), bild_b.ravel(), bild_c.ravel()], axis=1).astype(np.float64)

    print("Zufallsvektoren (je eine Zeile x1..x4):")
    print(zufallsvektoren)

    cx = kovarianzmatrix_manuell(zufallsvektoren)
    print("\nKovarianzmatrix Cx (manuell nach Formel):")
    print(cx)
    print("\nErwartet aus der Vorlesung: 1/16 * [[3,1,1],[1,3,-1],[1,-1,3]] =")
    print(np.array([[3, 1, 1], [1, 3, -1], [1, -1, 3]]) / 16)

    # Kontrolle gegen numpy's eingebaute Kovarianzfunktion (ddof=0, da
    # wir durch M statt M-1 teilen -- die "Populationskovarianz")
    cx_numpy = np.cov(zufallsvektoren, rowvar=False, ddof=0)
    print("\nZum Vergleich np.cov(..., ddof=0):")
    print(cx_numpy)


def demo():
    beispiel_aus_vorlesung()
    print()

    bild = testbild_grau(256)
    objektregion = bild > 0.6  # z. B. der helle Kreis aus dem Testbild

    schwerpunkt, achsen, eigenwerte = hauptachsen_der_objektregion(objektregion)
    print(f"Schwerpunkt der Objektregion (x,y): {schwerpunkt}")
    print(f"Eigenwerte (Varianz je Hauptachse):  {eigenwerte}")

    rgb = np.stack([bild, np.roll(bild, 15, axis=0), np.roll(bild, -15, axis=1)], axis=-1)
    komponenten, eigenwerte_farbe = farbkanaele_dekorrelieren(rgb)
    print(f"Eigenwerte der Farbkanal-PCA: {eigenwerte_farbe}")

    fig, achsen_plot = plt.subplots(1, 4, figsize=(12, 3.2))
    achsen_plot[0].imshow(objektregion, cmap="gray")
    achsen_plot[0].plot(*schwerpunkt, "r+", markersize=12)
    laenge = 40
    for i in range(2):
        richtung = achsen[:, i] * np.sqrt(eigenwerte[i]) * 0.3
        achsen_plot[0].plot(
            [schwerpunkt[0], schwerpunkt[0] + richtung[0]],
            [schwerpunkt[1], schwerpunkt[1] + richtung[1]],
            linewidth=2,
        )
    achsen_plot[0].set_title("Objektregion + Hauptachsen")

    for i, komp in enumerate(komponenten):
        achsen_plot[i + 1].imshow(komp, cmap="gray")
        achsen_plot[i + 1].set_title(f"PCA-Komponente {i+1}")

    for a in achsen_plot:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel41_ausgabe.png"), dpi=120)
    print("Kapitel 41 Demo abgeschlossen, Grafik gespeichert.")


if __name__ == "__main__":
    demo()
