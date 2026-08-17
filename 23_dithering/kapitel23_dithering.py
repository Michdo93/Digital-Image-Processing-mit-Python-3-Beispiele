"""
Kapitel 23 - Digitale Halbtonverfahren (Dithering)
====================================================
Viele Ausgabegeraete (alte Drucker, einfache Displays) koennen pro
Pixel nur Schwarz oder Weiss darstellen. Dithering erzeugt trotzdem
den optischen Eindruck von Graustufen, indem Schwarz- und Weisspixel
so verteilt werden, dass das Auge sie im Mittel als Graustufe
wahrnimmt.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def dithering_fester_schwellwert(bild: np.ndarray, schwelle: float = 0.5) -> np.ndarray:
    """Einfachstes Halbtonverfahren: fester globaler Schwellwert ohne
    jede Streuung. Aus Graustufen werden nur die beiden Werte 0/1,
    grosse zusammenhaengende Flaechen gehen dabei verloren."""
    return (bild >= schwelle).astype(np.float64)


def bayer_matrix(ordnung: int = 2) -> np.ndarray:
    """Erzeugt rekursiv eine Bayer-Schwellwertmatrix der Groesse
    (2**ordnung) x (2**ordnung), normiert auf [0, 1). Grundbaustein
    fuer geordnetes Dithering (ordered dithering)."""
    if ordnung == 0:
        return np.array([[0.0]])
    kleiner = bayer_matrix(ordnung - 1)
    n = kleiner.shape[0]
    groesser = np.zeros((2 * n, 2 * n))
    groesser[0:n, 0:n] = 4 * kleiner + 0
    groesser[0:n, n:2 * n] = 4 * kleiner + 2
    groesser[n:2 * n, 0:n] = 4 * kleiner + 3
    groesser[n:2 * n, n:2 * n] = 4 * kleiner + 1
    return groesser / (4 * n * n)


def geordnetes_dithering(bild: np.ndarray, ordnung: int = 3) -> np.ndarray:
    """Ordered Dithering: die Bayer-Matrix wird kachelartig ueber das
    Bild gelegt. Ein Pixel wird weiss, wenn sein Grauwert groesser ist
    als der an dieser Position stehende Schwellwert -- je nach lokaler
    Position im Kachel-Muster ergibt sich so ein feines, regelmaessiges
    Punktmuster, das im Mittel die urspruengliche Graustufe trifft."""
    matrix = bayer_matrix(ordnung)
    n = matrix.shape[0]
    Z, S = bild.shape
    kacheln_z = int(np.ceil(Z / n))
    kacheln_s = int(np.ceil(S / n))
    schwellwertbild = np.tile(matrix, (kacheln_z, kacheln_s))[:Z, :S]
    return (bild > schwellwertbild).astype(np.float64)


def floyd_steinberg(bild: np.ndarray) -> np.ndarray:
    """Fehlerdiffusion nach Floyd und Steinberg: Jeder Pixel wird auf
    0 oder 1 gerundet, der dabei gemachte Rundungsfehler wird
    gewichtet an die noch nicht besuchten Nachbarpixel weitergereicht
    (7/16 rechts, 3/16 links-unten, 5/16 unten, 1/16 rechts-unten).
    Dadurch verteilt sich der Fehler ueber das ganze Bild, statt sich
    lokal aufzusummieren -- es entstehen unregelmaessige, aber sehr
    natuerlich wirkende Halbtonmuster."""
    arbeitsbild = bild.copy().astype(np.float64)
    Z, S = arbeitsbild.shape
    ausgabe = np.zeros_like(arbeitsbild)

    for z in range(Z):
        for s in range(S):
            alt = arbeitsbild[z, s]
            neu = 1.0 if alt >= 0.5 else 0.0
            ausgabe[z, s] = neu
            fehler = alt - neu

            if s + 1 < S:
                arbeitsbild[z, s + 1] += fehler * 7 / 16
            if z + 1 < Z and s - 1 >= 0:
                arbeitsbild[z + 1, s - 1] += fehler * 3 / 16
            if z + 1 < Z:
                arbeitsbild[z + 1, s] += fehler * 5 / 16
            if z + 1 < Z and s + 1 < S:
                arbeitsbild[z + 1, s + 1] += fehler * 1 / 16

    return ausgabe


def demo():
    bild = testbild_grau(256)

    fest = dithering_fester_schwellwert(bild)
    geordnet = geordnetes_dithering(bild, ordnung=3)
    fehlerdiffusion = floyd_steinberg(bild)

    fig, achsen = plt.subplots(2, 2, figsize=(8, 8))
    achsen[0, 0].imshow(bild, cmap="gray")
    achsen[0, 0].set_title("Original (Graustufen)")
    achsen[0, 1].imshow(fest, cmap="gray")
    achsen[0, 1].set_title("Fester Schwellwert")
    achsen[1, 0].imshow(geordnet, cmap="gray")
    achsen[1, 0].set_title("Geordnetes Dithering\n(Bayer-Matrix)")
    achsen[1, 1].imshow(fehlerdiffusion, cmap="gray")
    achsen[1, 1].set_title("Floyd-Steinberg\n(Fehlerdiffusion)")

    for zeile in achsen:
        for a in zeile:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel23_dithering.png"), dpi=120)
    print("Kapitel 23 Demo abgeschlossen, Grafik gespeichert.")


if __name__ == "__main__":
    demo()
