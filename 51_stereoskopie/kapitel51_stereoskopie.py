"""
Kapitel 51 - Stereoskopie
===========================
Stereoskopie nutzt die Tatsache, dass unsere beiden Augen ein Objekt
aus leicht unterschiedlichen Blickwinkeln sehen (Disparitaet). Zeigt man
jedem Auge ein passendes, leicht verschobenes Bild, entsteht im Gehirn
ein raeumlicher Tiefeneindruck.

Dieses Kapitel behandelt zwei klassische Aufgaben:
1. Anaglyphenbild: ein linkes und rechtes Bild werden auf den Rot- bzw.
   Blau/Gruen-Kanal eines RGB-Bildes gelegt (Betrachtung mit
   Rot-Cyan-Brille).
2. Random-Dot-Stereogramm: ein reines Zufallspunktmuster, in dem eine
   Objektregion im rechten Bild horizontal verschoben ist -- Tiefe wird
   erst beim stereoskopischen Sehen sichtbar, ganz ohne erkennbare
   Kontur im Einzelbild.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau, testbild_paar


def anaglyphenbild(bild_links: np.ndarray, bild_rechts: np.ndarray) -> np.ndarray:
    """Erzeugt ein Rot-Cyan-Anaglyphenbild: Rot-Kanal = linkes Bild,
    Gruen- und Blau-Kanal = rechtes Bild."""
    return np.stack([bild_links, bild_rechts, bild_rechts], axis=-1)


def random_dot_stereogramm(groesse: int = 256, verschiebung: int = 10):
    """Erzeugt ein Random-Dot-Stereogramm: eine kreisfoermige Region in
    der Bildmitte ist im rechten Bild um 'verschiebung' Pixel nach links
    verschoben -- alles ausserhalb der Region bleibt identisch. Beide
    Bilder fuer sich genommen sehen wie reines Rauschen aus; nur beim
    stereoskopischen Betrachten (z. B. Schielblick) wird die Kreisregion
    als vor- oder zurueckgesetzte Flaeche sichtbar.
    """
    zufallsmuster = np.random.randint(0, 2, size=(groesse, groesse)).astype(np.float64)

    y, x = np.mgrid[0:groesse, 0:groesse]
    mitte = groesse / 2
    radius = groesse / 5
    region = (x - mitte) ** 2 + (y - mitte) ** 2 <= radius ** 2

    links = zufallsmuster.copy()
    rechts = zufallsmuster.copy()

    verschobene_spalten = (np.arange(groesse) - verschiebung) % groesse
    verschobenes_muster = zufallsmuster[:, verschobene_spalten]
    rechts[region] = verschobenes_muster[region]

    return links, rechts


def demo():
    links, rechts = testbild_paar(256, verschiebung=8)
    anaglyphe = anaglyphenbild(links, rechts)

    rds_links, rds_rechts = random_dot_stereogramm(256, verschiebung=10)

    fig, achsen = plt.subplots(1, 4, figsize=(12, 3.2))
    achsen[0].imshow(links, cmap="gray")
    achsen[0].set_title("Links")
    achsen[1].imshow(rechts, cmap="gray")
    achsen[1].set_title("Rechts")
    achsen[2].imshow(anaglyphe)
    achsen[2].set_title("Anaglyphe\n(Rot-Cyan-Brille)")
    achsen[3].imshow(rds_links, cmap="gray")
    achsen[3].set_title("Random-Dot-\nStereogramm (links)")
    for a in achsen:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel51_ausgabe.png"), dpi=120)
    print("Kapitel 51 Demo abgeschlossen, Grafik gespeichert.")


if __name__ == "__main__":
    demo()
