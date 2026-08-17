"""
Kapitel 21 - Die Wavelet-Transformation (Haar-Wavelet)
========================================================================
Die Fourier-Transformation (Kapitel 13) zerlegt ein Bild vollstaendig
nach Frequenz -- verliert dabei aber jede Ortsinformation: eine einzelne
Fourier-Komponente beschreibt ein Muster, das sich ueber das GANZE Bild
erstreckt. Wavelets loesen das, indem sie ein Bild gleichzeitig nach
Frequenz UND Ort auflösen: Jede Wavelet-Komponente gehoert zu einer
bestimmten Bildregion UND einer bestimmten Detailstufe.

Das einfachste Wavelet ist das Haar-Wavelet (Alfred Haar, 1909): Statt
mit Sinus/Kosinus wird mit stueckweise konstanten +1/-1-Funktionen
gearbeitet, was die Berechnung auf Summen und Differenzen benachbarter
Werte reduziert -- keine trigonometrischen Funktionen noetig.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


# ------------------------------------------------------------------
# 1) Die 1D-Haar-Transformation: ein Schritt
# ------------------------------------------------------------------

def haar_schritt_1d(werte: np.ndarray) -> np.ndarray:
    """Ein Schritt der 1D-Haar-Wavelet-Transformation: aus n Werten
    werden n/2 Approximationskoeffizienten (gleitender, nicht
    ueberlappender Mittelwert) und n/2 Detailkoeffizienten (halbe
    Differenz benachbarter Werte) berechnet. Beide zusammen enthalten
    exakt dieselbe Information wie die Originalwerte (verlustfrei)."""
    gerade = werte[0::2]
    ungerade = werte[1::2]
    approximation = (gerade + ungerade) / np.sqrt(2)
    detail = (gerade - ungerade) / np.sqrt(2)
    return np.concatenate([approximation, detail])


def inverse_haar_schritt_1d(koeffizienten: np.ndarray) -> np.ndarray:
    """Kehrt haar_schritt_1d() exakt um."""
    n = len(koeffizienten) // 2
    approximation = koeffizienten[:n]
    detail = koeffizienten[n:]
    gerade = (approximation + detail) / np.sqrt(2)
    ungerade = (approximation - detail) / np.sqrt(2)
    werte = np.zeros(2 * n)
    werte[0::2] = gerade
    werte[1::2] = ungerade
    return werte


# ------------------------------------------------------------------
# 2) Die 2D-Haar-Transformation: zeilenweise, dann spaltenweise
# ------------------------------------------------------------------

def haar_2d_schritt(bild: np.ndarray) -> np.ndarray:
    """Ein Zerlegungsschritt in 2D: zuerst wird haar_schritt_1d() auf
    jede Zeile angewendet, danach auf jede Spalte des Ergebnisses. Das
    Bild zerfaellt dadurch in vier gleich grosse Quadranten:
    LL (grobe Approximation), LH (horizontale Details),
    HL (vertikale Details), HH (diagonale Details)."""
    Z, S = bild.shape
    nach_zeilen = np.zeros_like(bild)
    for z in range(Z):
        nach_zeilen[z, :] = haar_schritt_1d(bild[z, :])

    ergebnis = np.zeros_like(bild)
    for s in range(S):
        ergebnis[:, s] = haar_schritt_1d(nach_zeilen[:, s])
    return ergebnis


def inverse_haar_2d_schritt(koeffizienten: np.ndarray) -> np.ndarray:
    Z, S = koeffizienten.shape
    nach_spalten = np.zeros_like(koeffizienten)
    for s in range(S):
        nach_spalten[:, s] = inverse_haar_schritt_1d(koeffizienten[:, s])

    ergebnis = np.zeros_like(koeffizienten)
    for z in range(Z):
        ergebnis[z, :] = inverse_haar_schritt_1d(nach_spalten[z, :])
    return ergebnis


def haar_2d_mehrstufig(bild: np.ndarray, stufen: int) -> np.ndarray:
    """Wendet haar_2d_schritt() wiederholt nur auf den jeweils
    verbleibenden LL-Quadranten (obere linke Ecke) an -- das
    charakteristische Mehrskalen-'Pyramiden'-Schema der
    Wavelet-Zerlegung. Jede weitere Stufe halbiert die Kantenlaenge
    des noch zu zerlegenden Bereichs."""
    ergebnis = bild.copy()
    groesse = bild.shape[0]
    for _ in range(stufen):
        ausschnitt = ergebnis[:groesse, :groesse]
        ergebnis[:groesse, :groesse] = haar_2d_schritt(ausschnitt)
        groesse //= 2
    return ergebnis


def inverse_haar_2d_mehrstufig(koeffizienten: np.ndarray, stufen: int) -> np.ndarray:
    """Kehrt haar_2d_mehrstufig() exakt um -- von der groebsten zur
    feinsten Stufe."""
    ergebnis = koeffizienten.copy()
    groessen = [koeffizienten.shape[0] // (2 ** k) for k in range(stufen - 1, -1, -1)]
    for groesse in groessen:
        ausschnitt = ergebnis[:groesse, :groesse]
        ergebnis[:groesse, :groesse] = inverse_haar_2d_schritt(ausschnitt)
    return ergebnis


# ------------------------------------------------------------------
# 3) Anwendung: Entrauschen durch Schwellenwert auf den Detailkoeffizienten
# ------------------------------------------------------------------

def wavelet_entrauschen(bild: np.ndarray, stufen: int, schwelle: float) -> np.ndarray:
    """Zerlegt das Bild, setzt alle Detailkoeffizienten (die drei
    Nicht-LL-Quadranten jeder Stufe) unterhalb der Schwelle auf 0
    ('Soft-Thresholding' waere eine sanftere Variante) und rekonstruiert
    danach das Bild. Rauschen konzentriert sich typischerweise in den
    kleinen, hochfrequenten Detailkoeffizienten -- eine grobe
    Bildstruktur bleibt dagegen in den grossen LL/Detail-Koeffizienten
    erhalten und wird kaum beeinflusst."""
    koeffizienten = haar_2d_mehrstufig(bild, stufen)
    gefiltert = koeffizienten.copy()

    groesse = bild.shape[0]
    for _ in range(stufen):
        halbe = groesse // 2
        for (z0, z1, s0, s1) in [
            (0, halbe, halbe, groesse),   # LH
            (halbe, groesse, 0, halbe),   # HL
            (halbe, groesse, halbe, groesse),  # HH
        ]:
            ausschnitt = gefiltert[z0:z1, s0:s1]
            ausschnitt[np.abs(ausschnitt) < schwelle] = 0.0
        groesse = halbe

    return inverse_haar_2d_mehrstufig(gefiltert, stufen)


def demo():
    bild = testbild_grau(128)

    # --- 1) Verlustfreiheit der Transformation nachweisen ---
    koeffizienten = haar_2d_mehrstufig(bild, stufen=3)
    rekonstruiert = inverse_haar_2d_mehrstufig(koeffizienten, stufen=3)
    max_fehler = np.abs(bild - rekonstruiert).max()

    # --- 2) Mehrstufige Zerlegung visualisieren ---
    # Zur Darstellung werden die Detail-Quadranten (klein um 0 verteilt)
    # kontrastverstaerkt, damit ihre Struktur ueberhaupt sichtbar wird.
    darstellung = np.abs(koeffizienten.copy())
    darstellung = darstellung / (darstellung.max() + 1e-12)
    darstellung = darstellung ** 0.35  # Gamma-artige Streckung nur fuer die Anzeige

    fig1, achsen1 = plt.subplots(1, 3, figsize=(9.5, 3.5))
    achsen1[0].imshow(bild, cmap="gray")
    achsen1[0].set_title("Original")
    achsen1[1].imshow(darstellung, cmap="gray")
    achsen1[1].set_title("3-stufige Haar-Zerlegung\n(Details kontrastverstaerkt)")
    achsen1[2].imshow(rekonstruiert, cmap="gray")
    achsen1[2].set_title(f"Rekonstruiert\n(max. Fehler {max_fehler:.1e})")
    for a in achsen1:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel21_zerlegung.png"), dpi=120)

    # --- 3) Entrauschen ---
    rng = np.random.default_rng(3)
    verrauscht = np.clip(bild + rng.normal(0, 0.08, bild.shape), 0, 1)
    entrauscht = wavelet_entrauschen(verrauscht, stufen=2, schwelle=0.25)

    fig2, achsen2 = plt.subplots(1, 3, figsize=(9.5, 3.5))
    achsen2[0].imshow(bild, cmap="gray")
    achsen2[0].set_title("Original")
    achsen2[1].imshow(verrauscht, cmap="gray")
    achsen2[1].set_title("Mit Rauschen")
    achsen2[2].imshow(entrauscht, cmap="gray")
    achsen2[2].set_title("Wavelet-entrauscht\n(Schwellenwert auf Details)")
    for a in achsen2:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel21_entrauschen.png"), dpi=120)

    fehler_verrauscht = np.sqrt(np.mean((bild - verrauscht) ** 2))
    fehler_entrauscht = np.sqrt(np.mean((bild - entrauscht) ** 2))

    print(f"Maximaler Rekonstruktionsfehler: {max_fehler:.2e}  (sollte ~0 sein)")
    print(f"RMS-Fehler verrauscht:   {fehler_verrauscht:.4f}")
    print(f"RMS-Fehler entrauscht:   {fehler_entrauscht:.4f}")
    print("Kapitel 21 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
