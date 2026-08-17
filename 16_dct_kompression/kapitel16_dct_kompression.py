"""
Kapitel 16 - Diskrete Kosinustransformation (DCT) und Kompression
===================================================================
Die diskrete Kosinustransformation zerlegt einen Bildblock in eine
Summe von Kosinus-Mustern zunehmender Frequenz. Der entscheidende Punkt
fuer Kompression: bei den meisten natuerlichen Bildern stecken fast die
gesamte Energie (Bildinformation) in wenigen niederfrequenten
Koeffizienten. Behaelt man nur die groessten Koeffizienten und setzt den
Rest auf 0, laesst sich ein Bild mit wenig sichtbarem Qualitaetsverlust
stark komprimieren -- genau das Prinzip hinter JPEG.

Dieses Kapitel implementiert die DCT selbst (ueber die definierende
Summenformel, nicht ueber eine Bibliotheksfunktion) und wendet sie
blockweise (8x8, wie bei JPEG) auf ein Bild an.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def dct_matrix(n: int = 8) -> np.ndarray:
    """Erzeugt die n x n DCT-II-Basismatrix. Eine Matrixmultiplikation
    C @ Block @ C.T entspricht dann der 2D-DCT eines n x n Blocks --
    deutlich schneller als die Summenformel direkt auszuwerten, aber
    mathematisch identisch dazu."""
    C = np.zeros((n, n))
    for k in range(n):
        for i in range(n):
            alpha = np.sqrt(1 / n) if k == 0 else np.sqrt(2 / n)
            C[k, i] = alpha * np.cos((2 * i + 1) * k * np.pi / (2 * n))
    return C


def dct2(block: np.ndarray) -> np.ndarray:
    """2D-DCT eines quadratischen Blocks."""
    n = block.shape[0]
    C = dct_matrix(n)
    return C @ block @ C.T


def idct2(block: np.ndarray) -> np.ndarray:
    """Inverse 2D-DCT (Rekonstruktion aus Koeffizienten)."""
    n = block.shape[0]
    C = dct_matrix(n)
    return C.T @ block @ C


def blockweise_anwenden(bild: np.ndarray, funktion, blockgroesse: int = 8) -> np.ndarray:
    """Wendet eine Blockfunktion (z. B. dct2/idct2) auf jeden
    nicht ueberlappenden blockgroesse x blockgroesse-Block eines Bildes
    an. Das Bild muss ein Vielfaches der Blockgroesse in jeder
    Dimension sein."""
    Z, S = bild.shape
    out = np.zeros_like(bild, dtype=np.float64)
    for z in range(0, Z, blockgroesse):
        for s in range(0, S, blockgroesse):
            block = bild[z:z + blockgroesse, s:s + blockgroesse]
            out[z:z + blockgroesse, s:s + blockgroesse] = funktion(block)
    return out


def komprimieren(bild: np.ndarray, anzahl_koeffizienten: int, blockgroesse: int = 8):
    """Komprimiert ein Bild nach dem JPEG-Grundprinzip:
    1. Bild in blockgroesse x blockgroesse Bloecke zerlegen und je Block
       die DCT berechnen.
    2. Pro Block nur die 'anzahl_koeffizienten' Koeffizienten mit der
       groessten Varianz ueber alle Bloecke hinweg behalten, den Rest
       auf 0 setzen.
    3. Inverse DCT je Block -> rekonstruiertes (komprimiertes) Bild.

    Rueckgabe: (rekonstruiertes Bild, Maske der behaltenen Koeffizienten)
    """
    Z, S = bild.shape
    n = blockgroesse

    # Schritt 1: alle Bloecke transformieren, Koeffizienten sammeln fuer
    # die Varianzanalyse ueber alle Bloecke hinweg.
    koeffizienten_liste = []
    positionen = []
    for z in range(0, Z, n):
        for s in range(0, S, n):
            block = bild[z:z + n, s:s + n]
            koeffizienten_liste.append(dct2(block))
            positionen.append((z, s))

    alle = np.stack(koeffizienten_liste)  # Form (anzahl_bloecke, n, n)
    varianz_je_koeffizient = alle.reshape(len(alle), -1).var(axis=0)
    reihenfolge = np.argsort(-varianz_je_koeffizient)
    behalten_indizes = reihenfolge[:anzahl_koeffizienten]

    maske = np.zeros(n * n, dtype=bool)
    maske[behalten_indizes] = True
    maske = maske.reshape(n, n)

    # Schritt 2+3: Maske anwenden, inverse DCT je Block
    rekonstruiert = np.zeros_like(bild, dtype=np.float64)
    for koeff, (z, s) in zip(koeffizienten_liste, positionen):
        koeff_maskiert = koeff * maske
        rekonstruiert[z:z + n, s:s + n] = idct2(koeff_maskiert)

    return rekonstruiert, maske


def demo():
    bild = testbild_grau(256)

    fig, achsen = plt.subplots(1, 4, figsize=(12, 3.2))
    achsen[0].imshow(bild, cmap="gray", vmin=0, vmax=1)
    achsen[0].set_title("Original")
    achsen[0].axis("off")

    for idx, n_koeff in enumerate([3, 10, 30], start=1):
        rekonstruiert, maske = komprimieren(bild, n_koeff)
        fehler = np.mean((bild - rekonstruiert) ** 2)
        achsen[idx].imshow(rekonstruiert, cmap="gray", vmin=0, vmax=1)
        achsen[idx].set_title(f"{n_koeff}/64 Koeff.\nMSE={fehler:.4f}", fontsize=8)
        achsen[idx].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel16_ausgabe.png"), dpi=120)
    print("Kapitel 16 Demo abgeschlossen, Grafik gespeichert.")


if __name__ == "__main__":
    demo()
