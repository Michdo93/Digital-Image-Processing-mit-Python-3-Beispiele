"""
Kapitel 22 (Teil 3) - Lauflaengen- und Quadtree-Kodierung
============================================================
Zwei weitere, sehr einfache verlustfreie Kompressionsverfahren als
Ergaenzung zur Huffman-Kodierung (Teil 1): Lauflaengenkodierung nutzt
gleiche Werte innerhalb einer Zeile aus, Quadtree-Kodierung nutzt
groessere gleichfoermige Flaechen im ganzen Bild aus.
"""
import sys
import os
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_synthetisch, zu_uint8


def lauflaengenkodierung(zeile: np.ndarray) -> list:
    """Kodiert eine 1D-Wertefolge (z.B. eine Bildzeile) als Liste von
    (wert, anzahl)-Paaren -- jede Wiederholung desselben Werts wird nur
    einmal gespeichert, zusammen mit ihrer Laenge."""
    if len(zeile) == 0:
        return []
    kodiert = []
    aktueller_wert = zeile[0]
    anzahl = 1
    for wert in zeile[1:]:
        if wert == aktueller_wert:
            anzahl += 1
        else:
            kodiert.append((aktueller_wert, anzahl))
            aktueller_wert = wert
            anzahl = 1
    kodiert.append((aktueller_wert, anzahl))
    return kodiert


def lauflaengendekodierung(kodiert: list) -> np.ndarray:
    """Kehrt die Lauflaengenkodierung um."""
    werte = []
    for wert, anzahl in kodiert:
        werte.extend([wert] * anzahl)
    return np.array(werte)


def _homogen(block: np.ndarray) -> bool:
    return block.min() == block.max()


def quadtree_kodierung(bild_uint8: np.ndarray, min_groesse: int = 1) -> list:
    """Zerlegt ein Bild rekursiv in Quadranten, solange ein Block nicht
    komplett gleichfoermig ist -- die Idee aus Kapitel 31 (Split-and-
    Merge), hier aber als reines Kompressionsverfahren: Statt jeden
    Pixel einzeln zu speichern, speichert man nur homogene Blöcke mit
    Position, Größe und ihrem einen gemeinsamen Wert."""
    bloecke = []

    def _teile(z0, s0, breite):
        block = bild_uint8[z0:z0 + breite, s0:s0 + breite]
        if breite <= min_groesse or _homogen(block):
            bloecke.append((z0, s0, breite, int(block[0, 0])))
            return
        halb = breite // 2
        _teile(z0, s0, halb)
        _teile(z0, s0 + halb, halb)
        _teile(z0 + halb, s0, halb)
        _teile(z0 + halb, s0 + halb, halb)

    _teile(0, 0, bild_uint8.shape[0])
    return bloecke


def demo():
    bild = zu_uint8(testbild_synthetisch(64))

    # Bewusst ein einfaches Beispiel mit echten Wiederholungen statt
    # einer Zeile aus Testbild 1 (dessen Helligkeitsrampe fast nie
    # exakt gleiche Nachbarwerte liefert und die Lauflängenkodierung
    # dadurch kaum sinnvoll zeigen würde):
    beispielzeile = np.array([0, 0, 0, 0, 0, 5, 5, 5, 9, 9, 9, 9, 9, 9, 9, 2])
    rle = lauflaengenkodierung(beispielzeile)
    zurueck = lauflaengendekodierung(rle)
    assert np.array_equal(beispielzeile, zurueck)
    print(f"Lauflängenkodierung Beispielzeile: {len(beispielzeile)} Werte -> "
          f"{len(rle)} (Wert, Anzahl)-Paare: {rle}")

    bloecke = quadtree_kodierung(bild, min_groesse=2)
    pixel_gesamt = bild.shape[0] * bild.shape[1]
    print(f"Quadtree-Kodierung: {pixel_gesamt} Pixel -> {len(bloecke)} Blöcke")


if __name__ == "__main__":
    demo()
