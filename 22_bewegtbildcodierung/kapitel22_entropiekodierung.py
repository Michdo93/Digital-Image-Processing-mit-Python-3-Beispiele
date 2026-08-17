"""
Kapitel 22 - Entropiekodierung
================================
Die Shannon-Entropie eines Bildes gibt die theoretische untere Grenze
fuer den mittleren Kodieraufwand (Bit pro Pixel) an, den eine
verlustfreie Kompression erreichen kann. Der Huffman-Code ist ein
konkretes, praktisch umsetzbares Kodierverfahren, das dieser Grenze
sehr nahe kommt: haeufige Grauwerte bekommen kurze Codewoerter,
seltene Grauwerte laengere.

Als durchgehendes Beispiel dient eine 4x4-Bildmatrix aus einer
Praxisbeispiel der GDV-Vorlesung:

    1 2 2 1
    1 4 1 4
    2 1 1 2
    3 3 1 1

Die von Hand berechnete Entropie dieses Bildes betraegt 7/4 = 1,75 Bit
pro Pixel -- ein guter Testfall, um die eigene Implementierung zu
validieren.
"""
import sys
import os
import heapq
from collections import Counter
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))


def entropie_shannon(bild: np.ndarray) -> float:
    """Standard-Shannon-Entropie H = -sum p(g) * log2(p(g)) ueber alle
    vorkommenden Werte g, in Bit pro Pixel."""
    werte, anzahl = np.unique(bild, return_counts=True)
    wahrscheinlichkeiten = anzahl / anzahl.sum()
    return float(-np.sum(wahrscheinlichkeiten * np.log2(wahrscheinlichkeiten)))


class _Knoten:
    """Ein Knoten im Huffman-Baum: entweder ein Blatt (ein Grauwert)
    oder ein innerer Knoten mit zwei Kindern."""

    def __init__(self, haeufigkeit, wert=None, links=None, rechts=None):
        self.haeufigkeit = haeufigkeit
        self.wert = wert
        self.links = links
        self.rechts = rechts

    def __lt__(self, andere):
        return self.haeufigkeit < andere.haeufigkeit


def huffman_code(haeufigkeiten: dict) -> dict:
    """Baut einen Huffman-Baum aus einem Dictionary {wert: haeufigkeit}
    und liefert die zugehoerigen Codewoerter als Dictionary
    {wert: '0101...'}.

    Vorgehen: die zwei Knoten mit der geringsten Haeufigkeit werden
    wiederholt zu einem neuen Knoten zusammengefasst, bis nur noch ein
    Wurzelknoten uebrig ist -- klassischer Greedy-Algorithmus."""
    heap = [_Knoten(h, wert=w) for w, h in haeufigkeiten.items()]
    heapq.heapify(heap)

    if len(heap) == 1:
        # Sonderfall: nur ein einziger Wert im Bild -> ein Bit reicht als Code
        einziger = heap[0]
        return {einziger.wert: "0"}

    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        neuer_knoten = _Knoten(a.haeufigkeit + b.haeufigkeit, links=a, rechts=b)
        heapq.heappush(heap, neuer_knoten)

    wurzel = heap[0]
    codes = {}

    def durchlaufen(knoten, praefix):
        if knoten.wert is not None:
            codes[knoten.wert] = praefix or "0"
            return
        durchlaufen(knoten.links, praefix + "0")
        durchlaufen(knoten.rechts, praefix + "1")

    durchlaufen(wurzel, "")
    return codes


def mittlere_codelaenge(bild: np.ndarray, codes: dict) -> float:
    """Mittlere Codewortlaenge (Bit/Pixel) eines gegebenen Huffman-Codes
    fuer die tatsaechliche Haeufigkeitsverteilung eines Bildes."""
    werte, anzahl = np.unique(bild, return_counts=True)
    wahrscheinlichkeiten = anzahl / anzahl.sum()
    return float(sum(p * len(codes[int(w)]) for w, p in zip(werte, wahrscheinlichkeiten)))


def demo():
    # Beispielmatrix aus einem Praxisbeispiel (Entropie von Hand: 7/4 = 1.75 Bit)
    bild = np.array([
        [1, 2, 2, 1],
        [1, 4, 1, 4],
        [2, 1, 1, 2],
        [3, 3, 1, 1],
    ])

    entropie = entropie_shannon(bild)
    print(f"Berechnete Entropie:     {entropie:.4f} Bit/Pixel (erwartet: 1.75)")

    haeufigkeiten = dict(Counter(bild.flatten().tolist()))
    codes = huffman_code(haeufigkeiten)
    kodieraufwand = mittlere_codelaenge(bild, codes)

    print("\nHaeufigkeiten:", haeufigkeiten)
    print("Huffman-Codewoerter:")
    for wert, code in sorted(codes.items()):
        print(f"  Grauwert {wert}: {code}")
    print(f"\nMittlerer Kodieraufwand (Huffman): {kodieraufwand:.4f} Bit/Pixel")
    print(f"Entropie (theoretisches Minimum):  {entropie:.4f} Bit/Pixel")
    print(f"Differenz (Redundanz des Codes):   {kodieraufwand - entropie:.4f} Bit/Pixel")


if __name__ == "__main__":
    demo()
