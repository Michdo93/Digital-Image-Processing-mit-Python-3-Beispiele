"""
Kapitel 31 - Bildsegmentierung: Gebietswachstum und Split-and-Merge
======================================================================
Ein einzelner globaler Schwellwert (Kapitel 5) reicht oft nicht aus,
um ein Bild sinnvoll in Objekte zu zerlegen -- gerade bei
unregelmaessiger Beleuchtung oder mehreren aehnlichen Grauwertbereichen.
Gebietswachstum und Split-and-Merge sind zwei klassische Alternativen,
die die raeumliche Nachbarschaft der Pixel mit einbeziehen.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_synthetisch


def gebietswachstum(bild: np.ndarray, saatpunkt: tuple, toleranz: float = 0.1) -> np.ndarray:
    """Region Growing: ausgehend von einem einzelnen Saatpunkt (Pixel-
    koordinate) werden iterativ alle direkt benachbarten Pixel
    hinzugenommen, deren Grauwert sich um hoechstens `toleranz` vom
    Mittelwert der bisherigen Region unterscheidet. Die Region waechst
    so lange, bis kein Nachbar mehr die Bedingung erfuellt."""
    Z, S = bild.shape
    region = np.zeros((Z, S), dtype=bool)
    region[saatpunkt] = True
    stapel = [saatpunkt]
    summe = bild[saatpunkt]
    anzahl = 1

    while stapel:
        z, s = stapel.pop()
        mittelwert = summe / anzahl
        for dz, ds in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nz, ns = z + dz, s + ds
            if 0 <= nz < Z and 0 <= ns < S and not region[nz, ns]:
                if abs(bild[nz, ns] - mittelwert) <= toleranz:
                    region[nz, ns] = True
                    stapel.append((nz, ns))
                    summe += bild[nz, ns]
                    anzahl += 1

    return region


def _homogen(block: np.ndarray, toleranz: float) -> bool:
    """Ein Block gilt als homogen, wenn die Differenz zwischen groesstem
    und kleinstem Grauwert innerhalb einer Toleranzschwelle liegt."""
    return (block.max() - block.min()) <= toleranz


def split_and_merge(bild: np.ndarray, toleranz: float = 0.15, min_groesse: int = 4) -> list:
    """Split-Phase des Split-and-Merge-Verfahrens (Quadtree-Zerlegung):
    Ein quadratischer Bildbereich wird rekursiv in vier gleich grosse
    Teilquadrate aufgeteilt, solange er nicht homogen genug ist und
    noch groesser als `min_groesse` ist. Liefert eine Liste homogener
    Bloecke als (zeile, spalte, breite, mittelwert)-Tupel. (Die
    anschliessende Merge-Phase -- benachbarte, aehnliche Bloecke wieder
    zusammenfassen -- wird hier der Uebersicht halber weggelassen und
    nur als Idee im Text beschrieben.)"""
    bloecke = []

    def _teile(z0: int, s0: int, breite: int):
        block = bild[z0:z0 + breite, s0:s0 + breite]
        if breite <= min_groesse or _homogen(block, toleranz):
            bloecke.append((z0, s0, breite, float(block.mean())))
            return
        halb = breite // 2
        _teile(z0, s0, halb)
        _teile(z0, s0 + halb, halb)
        _teile(z0 + halb, s0, halb)
        _teile(z0 + halb, s0 + halb, halb)

    n = bild.shape[0]
    _teile(0, 0, n)
    return bloecke


def bloecke_als_bild(bloecke: list, groesse: int) -> np.ndarray:
    """Rendert die Split-and-Merge-Bloecke als Bild -- jeder Block wird
    flaechig mit seinem eigenen Mittelwert gefuellt."""
    ergebnis = np.zeros((groesse, groesse))
    for z0, s0, breite, mittelwert in bloecke:
        ergebnis[z0:z0 + breite, s0:s0 + breite] = mittelwert
    return ergebnis


def demo():
    bild = testbild_synthetisch(128)

    region = gebietswachstum(bild, saatpunkt=(64, 64), toleranz=0.08)

    bloecke = split_and_merge(bild, toleranz=0.12, min_groesse=8)
    quadtree_bild = bloecke_als_bild(bloecke, 128)

    fig, achsen = plt.subplots(1, 3, figsize=(11, 4))
    achsen[0].imshow(bild, cmap="gray")
    achsen[0].set_title("Original")
    achsen[1].imshow(region, cmap="gray")
    achsen[1].set_title(f"Gebietswachstum\n(Saat: Bildmitte)")
    achsen[2].imshow(quadtree_bild, cmap="gray")
    achsen[2].set_title(f"Split-and-Merge\n({len(bloecke)} Blöcke)")

    for a in achsen:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel31_segmentierung.png"), dpi=120)
    print(f"Kapitel 31 Demo abgeschlossen, {len(bloecke)} Quadtree-Blöcke, Grafik gespeichert.")


if __name__ == "__main__":
    demo()
