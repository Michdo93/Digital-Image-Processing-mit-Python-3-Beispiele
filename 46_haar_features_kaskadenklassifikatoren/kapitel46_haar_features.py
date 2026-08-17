"""
Kapitel 46 - Haar-like Features und Kaskadenklassifikatoren zur Gesichtserkennung
=====================================================================================
Implementiert das Integralbild (fuer O(1)-Bereichssummen) sowie zwei
einfache Haar-like Features (Zwei-Rechteck-Merkmale, horizontal und
vertikal) von Grund auf, und demonstriert das Prinzip einer Kaskade
als schrittweise Verwerfung von Fensterkandidaten.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def integralbild(bild: np.ndarray) -> np.ndarray:
    """Das Integralbild II(x, y) enthaelt an jeder Stelle die Summe
    aller Pixel oberhalb und links davon (inklusive). Damit laesst
    sich die Summe jedes beliebigen Rechtecks mit nur 4 Zugriffen
    berechnen - unabhaengig von der Rechteckgroesse."""
    return np.cumsum(np.cumsum(bild.astype(np.float64), axis=0), axis=1)


def rechtecksumme(ii: np.ndarray, z1, s1, z2, s2) -> float:
    """Summe des Rechtecks von (z1, s1) bis (z2, s2) exklusive, in O(1)
    ueber vier Zugriffe auf das Integralbild (Einschluss-Ausschluss-Prinzip)."""
    a = ii[z2 - 1, s2 - 1]
    b = ii[z1 - 1, s2 - 1] if z1 > 0 else 0
    c = ii[z2 - 1, s1 - 1] if s1 > 0 else 0
    d = ii[z1 - 1, s1 - 1] if (z1 > 0 and s1 > 0) else 0
    return a - b - c + d


def haar_zwei_rechteck_horizontal(ii: np.ndarray, z, s, hoehe, breite) -> float:
    """Helligkeitsdifferenz zwischen linker und rechter Haelfte eines
    Fensters - reagiert stark auf vertikale Kanten (z.B. Augenpaare)."""
    mitte = s + breite // 2
    links = rechtecksumme(ii, z, s, z + hoehe, mitte)
    rechts = rechtecksumme(ii, z, mitte, z + hoehe, s + breite)
    return links - rechts


def haar_zwei_rechteck_vertikal(ii: np.ndarray, z, s, hoehe, breite) -> float:
    """Helligkeitsdifferenz zwischen oberer und unterer Haelfte - reagiert
    auf horizontale Kanten (z.B. Augenbraue gegen Stirn)."""
    mitte = z + hoehe // 2
    oben = rechtecksumme(ii, z, s, mitte, s + breite)
    unten = rechtecksumme(ii, mitte, s, z + hoehe, s + breite)
    return oben - unten


def kaskaden_demo(bild: np.ndarray, ii: np.ndarray, fenstergroesse=24, schritt=8):
    """Vereinfachte Kaskade mit zwei Stufen: Stufe 1 verwirft die meisten
    Fenster ueber einen groben Schwellwert auf dem horizontalen Merkmal
    (billig, schnell), Stufe 2 prueft die verbleibenden Kandidaten
    zusaetzlich mit dem vertikalen Merkmal (teurer, praeziser). Das ist
    genau das Prinzip von Viola-Jones: frueh und guenstig verwerfen,
    nur vielversprechende Fenster genauer pruefen.

    Die Schwellwerte werden hier als Perzentile ueber alle Fenster
    bestimmt, damit die Demo unabhaengig vom Wertebereich des Bildes
    (0..1 oder 0..255) funktioniert - ein echter Viola-Jones-
    Klassifikator wuerde die Schwellwerte stattdessen aus
    Trainingsdaten lernen."""
    Z, S = bild.shape
    positionen = [(z, s) for z in range(0, Z - fenstergroesse, schritt)
                          for s in range(0, S - fenstergroesse, schritt)]
    merkmale_h = np.array([abs(haar_zwei_rechteck_horizontal(ii, z, s, fenstergroesse, fenstergroesse))
                            for z, s in positionen])
    schwelle_stufe1 = np.percentile(merkmale_h, 60)
    schwelle_stufe2 = np.percentile(merkmale_h, 85)

    stufe1_ueberlebt, stufe2_ueberlebt = [], []
    for (z, s), merkmal_h in zip(positionen, merkmale_h):
        if merkmal_h < schwelle_stufe1:  # Stufe 1: grober, guenstiger Test
            continue
        stufe1_ueberlebt.append((s, z))
        merkmal_v = abs(haar_zwei_rechteck_vertikal(ii, z, s, fenstergroesse, fenstergroesse))
        if merkmal_h < schwelle_stufe2 or merkmal_v < schwelle_stufe2 / 2:  # Stufe 2
            continue
        stufe2_ueberlebt.append((s, z))
    return stufe1_ueberlebt, stufe2_ueberlebt


if __name__ == "__main__":
    bild = testbild_grau()
    ii = integralbild(bild)

    stufe1, stufe2 = kaskaden_demo(bild, ii)

    fig, achsen = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, kandidaten, titel in zip(
        achsen, [stufe1, stufe2], ["Nach Kaskadenstufe 1", "Nach Kaskadenstufe 2"]
    ):
        ax.imshow(bild, cmap="gray")
        for (s, z) in kandidaten:
            ax.add_patch(plt.Rectangle((s, z), 24, 24, edgecolor="red", facecolor="none", linewidth=0.8))
        ax.set_title(f"{titel} ({len(kandidaten)} Fenster)")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel46_haar_kaskade.png"), dpi=150)
    plt.close()

    print(f"Stufe 1: {len(stufe1)} Kandidaten, Stufe 2: {len(stufe2)} Kandidaten")
