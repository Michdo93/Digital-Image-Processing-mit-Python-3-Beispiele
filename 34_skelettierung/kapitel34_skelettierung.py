"""
Kapitel 34 - Skelettierung
============================
Ein Binaerbild eines Objekts (etwa ein Buchstabe oder eine Werkzeug-
Kontur) laesst sich auf sein Skelett reduzieren: eine ein Pixel breite
Linie, die die Grundform und Topologie des Objekts erhaelt, aber alle
"Fuellpixel" entfernt. Das ist z. B. eine gute Vorstufe fuer die
Vektorisierung (Kapitel 35).
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_synthetisch


def _acht_nachbarn(bild: np.ndarray, z: int, s: int) -> list:
    """Liefert die 8 Nachbarn eines Pixels im Uhrzeigersinn, beginnend
    oben (Norden). Reihenfolge: N, NO, O, SO, S, SW, W, NW."""
    Z, S = bild.shape
    versaetze = [(-1, 0), (-1, 1), (0, 1), (1, 1),
                 (1, 0), (1, -1), (0, -1), (-1, -1)]
    nachbarn = []
    for dz, ds in versaetze:
        nz, ns = z + dz, s + ds
        if 0 <= nz < Z and 0 <= ns < S:
            nachbarn.append(bild[nz, ns])
        else:
            nachbarn.append(0)
    return nachbarn


def _uebergaenge(nachbarn: list) -> int:
    """Zaehlt die Anzahl der 0->1-Uebergaenge in der zyklischen Liste
    der 8 Nachbarn -- ein zentraler Baustein des Zhang-Suen-Tests."""
    erweitert = nachbarn + [nachbarn[0]]
    return sum(1 for i in range(8) if erweitert[i] == 0 and erweitert[i + 1] == 1)


def zhang_suen_skelettierung(bild_bin: np.ndarray, max_iterationen: int = 100) -> np.ndarray:
    """Thinning-Algorithmus nach Zhang und Suen (1984): In zwei
    abwechselnden Teilschritten pro Iteration werden Randpixel
    entfernt, die (a) zwischen 2 und 6 weisse Nachbarn haben, (b)
    genau einen 0->1-Uebergang in der Nachbarschaft aufweisen, und
    (c)+(d) je nach Teilschritt bestimmte Nachbarn nicht selbst weiss
    sind. Diese vier Bedingungen sorgen dafuer, dass nur echte
    "Randschicht"-Pixel entfernt werden, ohne das Objekt in mehrere
    Teile zu zerreissen oder Endpunkte von Linien zu verlieren."""
    bild = bild_bin.copy().astype(np.uint8)
    Z, S = bild.shape

    for _ in range(max_iterationen):
        veraendert = False

        for teilschritt in (1, 2):
            zu_loeschen = []
            for z in range(1, Z - 1):
                for s in range(1, S - 1):
                    if bild[z, s] != 1:
                        continue
                    nachbarn = _acht_nachbarn(bild, z, s)
                    n = sum(nachbarn)
                    if not (2 <= n <= 6):
                        continue
                    if _uebergaenge(nachbarn) != 1:
                        continue
                    p2, p4, p6, p8 = nachbarn[0], nachbarn[2], nachbarn[4], nachbarn[6]
                    if teilschritt == 1:
                        if p2 * p4 * p6 != 0 or p4 * p6 * p8 != 0:
                            continue
                    else:
                        if p2 * p4 * p8 != 0 or p2 * p6 * p8 != 0:
                            continue
                    zu_loeschen.append((z, s))

            if zu_loeschen:
                veraendert = True
                for z, s in zu_loeschen:
                    bild[z, s] = 0

        if not veraendert:
            break

    return bild


def demo():
    bild = testbild_synthetisch(96)
    bild_bin = (bild > 0.6).astype(np.uint8)
    skelett = zhang_suen_skelettierung(bild_bin)

    fig, achsen = plt.subplots(1, 2, figsize=(7, 4))
    achsen[0].imshow(bild_bin, cmap="gray")
    achsen[0].set_title("Binärbild (Objekt)")
    achsen[1].imshow(skelett, cmap="gray")
    achsen[1].set_title("Skelett\n(Zhang-Suen)")

    for a in achsen:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel34_skelettierung.png"), dpi=120)
    print("Kapitel 34 Demo abgeschlossen, Grafik gespeichert.")


if __name__ == "__main__":
    demo()
