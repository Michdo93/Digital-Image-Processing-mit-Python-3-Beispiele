"""
Kapitel 4 - Histogramme & Punktstatistik
=========================================
Ein Histogramm zaehlt, wie oft jeder Grauwert (0-255) in einem Bild
vorkommt, und liefert damit die Grundlage fuer viele weitere Kennzahlen:
Mittelwert (mittlere Helligkeit), Varianz (Kontrast) und Entropie
(Informationsgehalt) eines Bildes.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def berechne_histogramm(bild: np.ndarray) -> np.ndarray:
    """Relative Haeufigkeiten der 256 moeglichen Grauwerte eines
    double-Bildes (Wertebereich [0,1]). Ergebnis-Array der Laenge 256,
    Summe aller Eintraege ist 1.0."""
    werte = np.clip(np.round(bild * 255), 0, 255).astype(np.uint8).ravel()
    histo = np.zeros(256, dtype=np.float64)
    for v in werte:
        histo[v] += 1
    histo /= werte.size
    return histo


def berechne_histogramm_2d(bild1: np.ndarray, bild2: np.ndarray) -> np.ndarray:
    """2D-Histogramm zweier gleich grosser Bilder: zaehlt, wie oft jede
    Grauwert-Kombination (Grauwert aus Bild 1, Grauwert aus Bild 2) an
    derselben Pixelposition gemeinsam auftritt. Nuetzlich z. B. um die
    statistische Abhaengigkeit zweier Bilder sichtbar zu machen.

    Die y-Achse wird gespiegelt (255 - Grauwert1), damit bei der
    Darstellung mit plt.imshow() steigende Grauwerte nach oben zeigen."""
    a = np.clip(np.round(bild1 * 255), 0, 255).astype(np.int64)
    b = np.clip(np.round(bild2 * 255), 0, 255).astype(np.int64)
    out = np.zeros((256, 256), dtype=np.float64)
    for za, zb in zip(a.ravel(), b.ravel()):
        out[255 - za, zb] += 1
    out /= a.size
    return out


def kumuliertes_histogramm(bild: np.ndarray) -> np.ndarray:
    """Kumuliertes Histogramm: An Stelle g steht die Summe der relativen
    Haeufigkeiten aller Grauwerte <= g (die kumulierte
    Verteilungsfunktion, CDF). Array der Laenge 256, monoton steigend,
    letzter Wert ist immer 1.0. Genau diese kumulierte Summe ist die
    Grundlage des Histogrammausgleichs (Equalization) in Kapitel 5."""
    histo = berechne_histogramm(bild)
    return np.cumsum(histo)


def mittelwert(bild: np.ndarray) -> float:
    """Arithmetischer Mittelwert aller Matrixeintraege (mittlere
    Helligkeit eines Bildes)."""
    return float(np.sum(bild) / bild.size)


def varianz(bild: np.ndarray) -> float:
    """Varianz der Matrixeintraege (ein Mass fuer den Kontrast):
    Var(x) = E[x^2] - E[x]^2."""
    mu = mittelwert(bild)
    return float(np.mean(bild * bild) - mu ** 2)


def relative_haeufigkeit(bild_uint8: np.ndarray, grauwert: int) -> float:
    """Relative Haeufigkeit eines einzelnen Grauwerts (0..255) in einem
    uint8-Bild."""
    return float(np.sum(bild_uint8 == grauwert) / bild_uint8.size)


def entropie(bild: np.ndarray) -> float:
    """Mass fuer den Informationsgehalt eines Bildes auf Basis seines
    Histogramms. Gemittelt ueber alle Grauwerte mit einer Haeufigkeit
    groesser als 0, Logarithmus zur Basis 2 (Einheit: bit)."""
    histo = berechne_histogramm(bild)
    with np.errstate(divide="ignore", invalid="ignore"):
        beitraege = -(histo * np.log2(histo))
    gueltig = beitraege[np.isfinite(beitraege) & (beitraege > 0)]
    if gueltig.size == 0:
        return 0.0
    return float(np.sum(gueltig) / gueltig.size)


def entropie_shannon(bild: np.ndarray) -> float:
    """Die eigentliche (unveraenderte) Shannon-Entropie:

        H = -sum_g [ p(g) * log2(p(g)) ]

    ohne Mittelung ueber die Anzahl der Grauwerte. Dies ist die
    theoretische Groesse, die in Kapitel 22 als untere Grenze fuer
    verlustfreie Kompression verwendet wird."""
    histo = berechne_histogramm(bild)
    with np.errstate(divide="ignore", invalid="ignore"):
        beitraege = -(histo * np.log2(histo))
    return float(np.sum(beitraege[np.isfinite(beitraege)]))


def entropie_maximal(anzahl_grauwerte: int) -> float:
    """Die maximal moegliche Entropie fuer eine gegebene Anzahl
    moeglicher Grauwerte (Gleichverteilung, alle Grauwerte gleich
    haeufig): Hmax = log2(anzahl_grauwerte). Fuer eine 8-Bit-Codierung
    (256 moegliche Grauwerte) ergibt sich Hmax = log2(256) = 8 Bit/Pixel
    -- in diesem Fall bringt eine Kodierung mit variabler Wortlaenge
    keinen Vorteil mehr, da keinerlei Redundanz vorhanden ist."""
    return float(np.log2(anzahl_grauwerte))


def kleine_beispiele():
    """Zwei kleine, von Hand nachrechenbare Beispielmatrizen, an denen
    sich Mittelwert und Entropie ueberpruefen lassen."""
    S1 = np.array([[1, 2], [3, 4]], dtype=np.float64)
    m1 = np.sum(S1) / S1.size
    print(f"S1 = {S1.tolist()} -> Mittelwert = {m1} (erwartet: 2.5)")

    S2 = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    werte, anzahl = np.unique(S2, return_counts=True)
    wahrscheinlichkeiten = anzahl / anzahl.sum()
    h2 = float(-np.sum(wahrscheinlichkeiten * np.log2(wahrscheinlichkeiten)))
    print(f"S2 = {S2.tolist()} -> Entropie = {h2} bit (erwartet: 1.0, "
          f"da beide Grauwerte je zur Haelfte vorkommen)")


def demo():
    kleine_beispiele()

    bild = testbild_grau(256)
    histo = berechne_histogramm(bild)
    bild_uint8 = np.clip(np.round(bild * 255), 0, 255).astype(np.uint8)

    print(f"\nMittelwert:              {mittelwert(bild):.4f}")
    print(f"Varianz:                 {varianz(bild):.6f}")
    print(f"Entropie (gemittelt):    {entropie(bild):.4f} bit")
    print(f"Entropie (Shannon):      {entropie_shannon(bild):.4f} bit")
    print(f"Maximale Entropie (8bit): {entropie_maximal(256):.4f} bit")
    print(f"Haeufigkeit Grauwert 128: {relative_haeufigkeit(bild_uint8, 128):.4f}")
    print(f"Summe Histogramm:        {histo.sum():.4f} (sollte 1.0 sein)")

    fig, achsen = plt.subplots(1, 2, figsize=(9, 3.6))
    achsen[0].imshow(bild, cmap="gray", vmin=0, vmax=1)
    achsen[0].set_title("Testbild")
    achsen[0].axis("off")
    achsen[1].bar(np.arange(256), histo, width=1.0, color="steelblue")
    achsen[1].set_title(
        f"Histogramm\nMittelwert={mittelwert(bild):.3f}  "
        f"Varianz={varianz(bild):.4f}\nEntropie={entropie_shannon(bild):.3f} bit",
        fontsize=9,
    )
    achsen[1].set_xlabel("Grauwert")
    achsen[1].set_ylabel("relative Haeufigkeit")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel04_ausgabe.png"), dpi=120)

    # --- Kumuliertes Histogramm ---
    kumuliert = kumuliertes_histogramm(bild)
    print(f"Kumuliertes Histogramm bei Grauwert 128: {kumuliert[128]:.4f}")
    print(f"Kumuliertes Histogramm am letzten Grauwert 255: {kumuliert[255]:.4f} (muss 1.0 sein)")

    fig2, achsen2 = plt.subplots(1, 2, figsize=(9, 3.6))
    achsen2[0].bar(np.arange(256), histo, width=1.0, color="steelblue")
    achsen2[0].set_title("Histogramm")
    achsen2[0].set_xlabel("Grauwert")
    achsen2[0].set_ylabel("relative Haeufigkeit")
    achsen2[1].bar(np.arange(256), kumuliert, width=1.0, color="darkorange")
    achsen2[1].set_title("Kumuliertes Histogramm (CDF)")
    achsen2[1].set_xlabel("Grauwert")
    achsen2[1].set_ylabel("kumulierte relative Haeufigkeit")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel04_kumuliert.png"), dpi=120)


if __name__ == "__main__":
    demo()
