"""
Kapitel 24 - Adaptive Histogrammeinebnung und Grauwertquantisierung
========================================================================
Kapitel 5 hat den (globalen) Histogrammausgleich eingefuehrt: eine
einzige Transformation fuer das ganze Bild. Das versagt, sobald ein
Bild aus sehr unterschiedlich ausgeleuchteten Bereichen besteht -- ein
grossflaechiger, dominanter Hintergrund "erdrueckt" dann die feineren
Strukturen im Rest des Bildes.

Dieses Kapitel ergaenzt zwei Bausteine:

1. Die *adaptive Histogrammeinebnung* (AHE): das Bild wird in kleine
   Kacheln zerlegt, jede Kachel bekommt ihren eigenen Histogrammausgleich,
   und zwischen den Kacheln wird bilinear interpoliert, damit keine
   sichtbaren Bloecke entstehen.
2. Die *Grauwertquantisierung mit Extremwert-Klipping*: vor einer
   Skalierung auf den darstellbaren Bereich werden die obersten/untersten
   Prozentwerte des Histogramms abgeschnitten (geklippt), damit einzelne
   Ausreisser nicht den gesamten Kontrastbereich dominieren.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau, zu_uint8, zu_double


# ------------------------------------------------------------------
# 1) Adaptive Histogrammeinebnung (AHE)
# ------------------------------------------------------------------

def histogramm_ausgleich_kachel(kachel_uint8: np.ndarray) -> np.ndarray:
    """Histogrammausgleich (wie Kapitel 5), aber fuer eine einzelne
    Kachel: liefert die Look-Up-Table (256 Eintraege), NICHT das Bild --
    diese LUT wird anschliessend zwischen Nachbarkacheln interpoliert."""
    histogramm, _ = np.histogram(kachel_uint8, bins=256, range=(0, 256))
    kumuliert = np.cumsum(histogramm)
    n = kachel_uint8.size
    lut = np.round((kumuliert - kumuliert.min()) / max(1, (n - kumuliert.min())) * 255)
    return np.clip(lut, 0, 255)


def adaptive_histogrammeinebnung(bild: np.ndarray, kachelgroesse: int = 32) -> np.ndarray:
    """Adaptive Histogrammeinebnung (AHE) nach Vorbild von
    Marr/Hildreth-aehnlichen Kachelverfahren: das Bild wird in
    kachelgroesse x kachelgroesse grosse Felder zerlegt, jede Kachel
    bekommt ihre eigene Ausgleichs-LUT, und der neue Grauwert eines
    Pixels wird durch bilineare Interpolation zwischen den vier
    naechstgelegenen Kachel-Mittelpunkten bestimmt. So entstehen keine
    sichtbaren Bloecke an den Kachelgrenzen."""
    uint8_bild = zu_uint8(bild)
    Z, S = uint8_bild.shape
    anzahl_z = int(np.ceil(Z / kachelgroesse))
    anzahl_s = int(np.ceil(S / kachelgroesse))

    # LUT je Kachel vorab berechnen
    luts = np.zeros((anzahl_z, anzahl_s, 256))
    mittelpunkte_z = np.zeros(anzahl_z)
    mittelpunkte_s = np.zeros(anzahl_s)
    for i in range(anzahl_z):
        z0, z1 = i * kachelgroesse, min(Z, (i + 1) * kachelgroesse)
        mittelpunkte_z[i] = (z0 + z1 - 1) / 2
        for j in range(anzahl_s):
            s0, s1 = j * kachelgroesse, min(S, (j + 1) * kachelgroesse)
            mittelpunkte_s[j] = (s0 + s1 - 1) / 2
            luts[i, j] = histogramm_ausgleich_kachel(uint8_bild[z0:z1, s0:s1])

    ausgabe = np.zeros((Z, S), dtype=np.float64)
    for z in range(Z):
        # umgebende Kachel-Zeilenindizes i0 (oben) / i1 (unten) finden
        i1 = np.searchsorted(mittelpunkte_z, z)
        i0 = max(0, i1 - 1)
        i1 = min(anzahl_z - 1, i1)
        z0m, z1m = mittelpunkte_z[i0], mittelpunkte_z[i1]
        a = 0.5 if z1m == z0m else (z - z0m) / (z1m - z0m)
        a = np.clip(a, 0.0, 1.0)
        for s in range(S):
            j1 = np.searchsorted(mittelpunkte_s, s)
            j0 = max(0, j1 - 1)
            j1 = min(anzahl_s - 1, j1)
            s0m, s1m = mittelpunkte_s[j0], mittelpunkte_s[j1]
            b = 0.5 if s1m == s0m else (s - s0m) / (s1m - s0m)
            b = np.clip(b, 0.0, 1.0)

            wert_alt = uint8_bild[z, s]
            oben = (1 - b) * luts[i0, j0, wert_alt] + b * luts[i0, j1, wert_alt]
            unten = (1 - b) * luts[i1, j0, wert_alt] + b * luts[i1, j1, wert_alt]
            ausgabe[z, s] = (1 - a) * oben + a * unten

    return zu_double(np.clip(ausgabe, 0, 255).astype(np.uint8))


def histogramm_ausgleich_global(bild: np.ndarray) -> np.ndarray:
    """Der globale Histogrammausgleich aus Kapitel 5, hier als
    Vergleichsbasis fuer die adaptive Variante."""
    uint8_bild = zu_uint8(bild)
    lut = histogramm_ausgleich_kachel(uint8_bild)
    return zu_double(lut[uint8_bild].astype(np.uint8))


# ------------------------------------------------------------------
# 2) Grauwertquantisierung mit Extremwert-Klipping
# ------------------------------------------------------------------

def histogramm_klippen_und_skalieren(bild: np.ndarray, prozent: float = 2.0) -> np.ndarray:
    """Unterdrueckt vor der Kontrastspreizung die obersten/untersten
    `prozent` Prozent der Pixel im (kumulativen) Histogramm und skaliert
    den verbleibenden Bereich auf [0, 1]. So dominieren einzelne sehr
    helle/dunkle Ausreisser nicht den gesamten Kontrastbereich, wie es
    bei einer reinen Min/Max-Spreizung (Kapitel 5) passieren wuerde."""
    uint8_bild = zu_uint8(bild)
    histogramm, _ = np.histogram(uint8_bild, bins=256, range=(0, 256))
    kumuliert = np.cumsum(histogramm)
    gesamt = uint8_bild.size

    unterer_index = np.searchsorted(kumuliert, gesamt * (prozent / 100.0))
    oberer_index = np.searchsorted(kumuliert, gesamt * (1.0 - prozent / 100.0))
    unterer_index = int(np.clip(unterer_index, 0, 255))
    oberer_index = int(np.clip(oberer_index, unterer_index + 1, 255))

    geklippt = np.clip(uint8_bild, unterer_index, oberer_index).astype(np.float64)
    skaliert = (geklippt - unterer_index) / (oberer_index - unterer_index)
    return np.clip(skaliert, 0.0, 1.0), unterer_index, oberer_index


def min_max_spreizung(bild: np.ndarray) -> np.ndarray:
    """Einfache Kontrastspreizung ohne Klipping (Kapitel 5) --
    Vergleichsbasis, die durch einzelne Ausreisser leicht verzerrt wird."""
    minimum, maximum = bild.min(), bild.max()
    if maximum - minimum < 1e-12:
        return bild.copy()
    return (bild - minimum) / (maximum - minimum)


def demo():
    bild = testbild_grau(64)  # klein halten wegen AHE-Doppelschleife in reinem Python

    # --- 1) AHE vs. globaler Ausgleich, mit kuenstlich dominantem
    #        Hintergrund (grossflaechiger sehr heller Rand) ---
    bild_dominant = bild.copy()
    rand = 6
    bild_dominant[:rand, :] = 0.98
    bild_dominant[-rand:, :] = 0.98
    bild_dominant[:, :rand] = 0.98
    bild_dominant[:, -rand:] = 0.98

    global_ausgleich = histogramm_ausgleich_global(bild_dominant)
    ahe = adaptive_histogrammeinebnung(bild_dominant, kachelgroesse=16)

    fig1, achsen1 = plt.subplots(1, 3, figsize=(9, 3.2))
    achsen1[0].imshow(bild_dominant, cmap="gray", vmin=0, vmax=1)
    achsen1[0].set_title("Original\n(dominanter heller Rand)")
    achsen1[1].imshow(global_ausgleich, cmap="gray", vmin=0, vmax=1)
    achsen1[1].set_title("Globaler Ausgleich\n(Kapitel 5)")
    achsen1[2].imshow(ahe, cmap="gray", vmin=0, vmax=1)
    achsen1[2].set_title("Adaptiv (AHE)\nKachelgroesse 16")
    for a in achsen1:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel24_ahe_vergleich.png"), dpi=120)

    # --- 2) Grauwertquantisierung mit Extremwert-Klipping ---
    bild_ausreisser = bild.copy()
    # einzelne sehr helle/dunkle Ausreisserpixel einstreuen
    rng = np.random.default_rng(42)
    z_idx = rng.integers(0, bild.shape[0], size=15)
    s_idx = rng.integers(0, bild.shape[1], size=15)
    bild_ausreisser[z_idx[:8], s_idx[:8]] = 1.0
    bild_ausreisser[z_idx[8:], s_idx[8:]] = 0.0

    ohne_klipping = min_max_spreizung(bild_ausreisser)
    mit_klipping, u_idx, o_idx = histogramm_klippen_und_skalieren(bild_ausreisser, prozent=2.0)

    fig2, achsen2 = plt.subplots(1, 3, figsize=(9, 3.2))
    achsen2[0].imshow(bild_ausreisser, cmap="gray", vmin=0, vmax=1)
    achsen2[0].set_title("Original\n(mit Ausreisser-Pixeln)")
    achsen2[1].imshow(ohne_klipping, cmap="gray", vmin=0, vmax=1)
    achsen2[1].set_title("Min/Max-Spreizung\n(ohne Klipping)")
    achsen2[2].imshow(mit_klipping, cmap="gray", vmin=0, vmax=1)
    achsen2[2].set_title(f"Mit Klipping (2%)\nBereich [{u_idx},{o_idx}]")
    for a in achsen2:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel24_klipping_vergleich.png"), dpi=120)

    print(f"AHE: Standardabweichung Original={bild_dominant.std():.4f}, "
          f"global={global_ausgleich.std():.4f}, adaptiv={ahe.std():.4f}")
    print(f"Klipping-Bereich: [{u_idx}, {o_idx}] von [0, 255]")
    print("Kapitel 24 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
