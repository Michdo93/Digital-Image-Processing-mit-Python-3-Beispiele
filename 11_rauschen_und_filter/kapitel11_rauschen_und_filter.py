"""
Kapitel 11 - Rauschen und Rauschfilterung
========================================================================
Rauschen ist jede unerwuenschte Veraenderung des Bildsignals durch
aeussere Stoereinfluesse (Sensorrauschen, Uebertragungsfehler,
Kornstruktur bei Radar-/Ultraschallbildern). Wir bauen drei klassische
Rauschmodelle von Grund auf nach und zeigen anschliessend, wie sich
zwei einfache Filter beim Entfernen dieses Rauschens schlagen -- ein
direkter Anwendungsfall fuer die Faltung aus Kapitel 10.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


# ------------------------------------------------------------------
# Rauschmodelle
# ------------------------------------------------------------------

def salt_and_pepper_rauschen(bild: np.ndarray, dichte: float = 0.05,
                              rng: np.random.Generator = None) -> np.ndarray:
    """Salt & Pepper: durch ploetzliche Stoerungen verursacht -- ein
    zufaellig verteilter Anteil `dichte` der Pixel wird auf 0 (Pepper)
    oder 1 (Salt) gesetzt, alle anderen Pixel bleiben unveraendert."""
    if rng is None:
        rng = np.random.default_rng(0)
    ergebnis = bild.copy()
    zufall = rng.random(bild.shape)
    ergebnis[zufall < dichte / 2] = 0.0
    ergebnis[(zufall >= dichte / 2) & (zufall < dichte)] = 1.0
    return ergebnis


def gauss_rauschen(bild: np.ndarray, sigma: float = 0.08,
                    rng: np.random.Generator = None) -> np.ndarray:
    """Gaussian-Rauschen: additives, normalverteiltes Rauschen mit
    Mittelwert 0 und Standardabweichung sigma -- entsteht durch
    zufaellige, unabhaengige Schwankungen im Signal selbst."""
    if rng is None:
        rng = np.random.default_rng(0)
    return np.clip(bild + rng.normal(0.0, sigma, bild.shape), 0.0, 1.0)


def speckle_rauschen(bild: np.ndarray, sigma: float = 0.3,
                      rng: np.random.Generator = None) -> np.ndarray:
    """Speckle-Rauschen: multiplikatives Rauschen, y = x + x*n mit
    normalverteiltem n -- typisch fuer Radar- und Ultraschallbilder, wo
    das Rauschen mit der Signalstaerke selbst skaliert."""
    if rng is None:
        rng = np.random.default_rng(0)
    n = rng.normal(0.0, sigma, bild.shape)
    return np.clip(bild + bild * n, 0.0, 1.0)


# ------------------------------------------------------------------
# Rauschfilter
# ------------------------------------------------------------------

def mittelwertfilter(bild: np.ndarray, fenster: int = 3) -> np.ndarray:
    """Ersetzt jeden Pixel durch den Mittelwert seiner fenster x fenster
    Nachbarschaft (Faltung mit einem konstanten Kern, vgl. Kapitel 10)."""
    r = fenster // 2
    gepolstert = np.pad(bild, r, mode="edge")
    ausgabe = np.zeros_like(bild)
    for dz in range(-r, r + 1):
        for ds in range(-r, r + 1):
            ausgabe += gepolstert[r + dz:r + dz + bild.shape[0],
                                  r + ds:r + ds + bild.shape[1]]
    return ausgabe / (fenster * fenster)


def medianfilter(bild: np.ndarray, fenster: int = 3) -> np.ndarray:
    """Ersetzt jeden Pixel durch den Median (nicht den Mittelwert!) der
    fenster x fenster Nachbarschaft. Der Median ist robust gegenueber
    einzelnen Ausreissern -- deshalb eignet er sich fuer Salt & Pepper
    -Rauschen deutlich besser als ein Mittelwertfilter, das jeden
    Ausreisser mit in seine Summe aufnimmt."""
    r = fenster // 2
    gepolstert = np.pad(bild, r, mode="edge")
    Z, S = bild.shape
    stapel = np.empty((fenster * fenster, Z, S), dtype=bild.dtype)
    k = 0
    for dz in range(-r, r + 1):
        for ds in range(-r, r + 1):
            stapel[k] = gepolstert[r + dz:r + dz + Z, r + ds:r + ds + S]
            k += 1
    return np.median(stapel, axis=0)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def demo():
    bild = testbild_grau(256)
    rng = np.random.default_rng(42)

    sp = salt_and_pepper_rauschen(bild, dichte=0.08, rng=rng)
    gauss = gauss_rauschen(bild, sigma=0.08, rng=rng)
    speckle = speckle_rauschen(bild, sigma=0.35, rng=rng)

    # --- Die drei Rauschmodelle im Vergleich ---
    fig1, achsen1 = plt.subplots(1, 4, figsize=(11, 3))
    for ax, (titel, b) in zip(achsen1, [
        ("Original", bild), ("Salt & Pepper", sp),
        ("Gaussian", gauss), ("Speckle", speckle),
    ]):
        ax.imshow(b, cmap="gray", vmin=0, vmax=1)
        ax.set_title(titel, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel11_rauschmodelle.png"), dpi=120)

    # --- Salt & Pepper entfernen: Mittelwert- vs. Medianfilter ---
    gefiltert_mittel = mittelwertfilter(sp, fenster=3)
    gefiltert_median = medianfilter(sp, fenster=3)

    fig2, achsen2 = plt.subplots(1, 4, figsize=(11, 3))
    titel_mse = [
        ("Original", bild, None),
        ("Verrauscht (S&P)", sp, mse(bild, sp)),
        ("Mittelwertfilter 3x3", gefiltert_mittel, mse(bild, gefiltert_mittel)),
        ("Medianfilter 3x3", gefiltert_median, mse(bild, gefiltert_median)),
    ]
    for ax, (titel, b, fehler) in zip(achsen2, titel_mse):
        ax.imshow(b, cmap="gray", vmin=0, vmax=1)
        ax.set_title(titel if fehler is None else f"{titel}\nMSE={fehler:.4f}", fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel11_entrauschen.png"), dpi=120)

    print(f"MSE verrauscht (Salt & Pepper):     {mse(bild, sp):.5f}")
    print(f"MSE nach Mittelwertfilter 3x3:      {mse(bild, gefiltert_mittel):.5f}")
    print(f"MSE nach Medianfilter 3x3:          {mse(bild, gefiltert_median):.5f}")
    print("Kapitel 11 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
