"""
Kapitel 6 - Lookup-Tables (LUT)
=================================
Eine Lookup-Table (LUT) ist eine einfache Zuordnungstabelle: zu jedem
moeglichen Eingabewert (z. B. Grauwert 0-255 oder Farbe) steht in der
Tabelle direkt der zugehoerige Ausgabewert. Statt eine Berechnung fuer
jeden Pixel erneut durchzufuehren, schlaegt man das Ergebnis einfach in
der Tabelle nach -- das ist der Grundgedanke hinter praktisch jeder
schnellen Bild-/Farbverarbeitung.

Zwei Beispiele in diesem Kapitel:
1. Farbhaeufigkeits-LUT: Wie oft kommt welche Farbe in einem Bild vor?
2. Helligkeits-LUT: Abbildung alter Helligkeitswert -> neuer Helligkeitswert,
   z. B. fuer Kontrastanhebung oder Gamma-Korrektur.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau, zu_uint8


def farbhaeufigkeits_lut(bild_rgb_uint8: np.ndarray) -> dict:
    """Zaehlt, wie oft jede vorkommende (R,G,B)-Farbkombination in einem
    Farbbild auftritt. Liefert ein Dictionary {(r,g,b): anzahl}, sortiert
    nach Haeufigkeit (haeufigste Farbe zuerst).

    Das ist die klassische Grundlage einer Farbpaletten-Reduktion: man
    behaelt nur die n haeufigsten Farben und bildet alle anderen auf die
    naechstgelegene Palettenfarbe ab.
    """
    pixel = bild_rgb_uint8.reshape(-1, bild_rgb_uint8.shape[-1])
    farben, anzahl = np.unique(pixel, axis=0, return_counts=True)
    reihenfolge = np.argsort(-anzahl)
    lut = {tuple(int(k) for k in farben[i]): int(anzahl[i]) for i in reihenfolge}
    return lut


def helligkeits_lut_linear(kontrastfaktor: float = 1.5, verschiebung: int = -30) -> np.ndarray:
    """Erzeugt eine 256-Werte-LUT fuer eine lineare Helligkeits-/
    Kontrastanpassung: neuer_wert = alter_wert * kontrastfaktor + verschiebung,
    auf [0,255] begrenzt (geklippt).

    Einmal berechnet, wird diese Tabelle fuer jeden Pixel nur noch per
    Index nachgeschlagen -- lut[alter_grauwert] -- statt die Formel pro
    Pixel neu auszuwerten.
    """
    eingabe = np.arange(256, dtype=np.float64)
    ausgabe = eingabe * kontrastfaktor + verschiebung
    return np.clip(np.round(ausgabe), 0, 255).astype(np.uint8)


def helligkeits_lut_gamma(gamma: float = 0.5) -> np.ndarray:
    """Erzeugt eine 256-Werte-LUT fuer eine Gamma-Korrektur:
    neuer_wert = 255 * (alter_wert/255)^gamma.
    gamma < 1 hellt dunkle Bereiche auf, gamma > 1 verdunkelt sie."""
    eingabe = np.arange(256, dtype=np.float64) / 255.0
    ausgabe = 255.0 * (eingabe ** gamma)
    return np.clip(np.round(ausgabe), 0, 255).astype(np.uint8)


def lut_teilinversion(a: int, b: int) -> np.ndarray:
    """Erzeugt eine 256-Werte-LUT, die nur innerhalb des Bereichs [a, b]
    eine Videoinversion vornimmt (neuer_wert = a + b - alter_wert) und
    außerhalb davon die Identität ist (alter_wert bleibt unveraendert).

    Zeigt, dass eine LUT nicht aus einer einzigen Formel bestehen muss,
    sondern stueckweise aus mehreren Teilfunktionen zusammengesetzt sein
    kann - hier: Identitaet, Inversion, Identitaet."""
    eingabe = np.arange(256, dtype=np.float64)
    invertiert = a + b - eingabe
    ausgabe = np.where((eingabe >= a) & (eingabe <= b), invertiert, eingabe)
    return np.clip(np.round(ausgabe), 0, 255).astype(np.uint8)


def lut_anwenden(bild_uint8: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Wendet eine 256-Werte-LUT auf ein komplettes Bild an. Das ist der
    eigentliche Vorteil einer LUT: ein einziger Array-Zugriff pro Pixel
    (lut[bild]) statt einer erneuten Berechnung."""
    return lut[bild_uint8]


def demo():
    grau = testbild_grau(256)
    grau_uint8 = zu_uint8(grau)

    # --- Beispiel 1: Farbhaeufigkeits-LUT ---
    rgb = np.stack([grau_uint8, np.roll(grau_uint8, 10, axis=0),
                     np.roll(grau_uint8, -10, axis=1)], axis=-1)
    lut_farben = farbhaeufigkeits_lut(rgb)
    top5 = list(lut_farben.items())[:5]
    print("5 haeufigste Farben (R,G,B) -> Anzahl Pixel:")
    for farbe, anzahl in top5:
        print(f"  {farbe} -> {anzahl}")
    print(f"Anzahl unterschiedlicher Farben insgesamt: {len(lut_farben)}")

    # --- Beispiel 2: Helligkeits-LUT ---
    lut_kontrast = helligkeits_lut_linear(kontrastfaktor=1.8, verschiebung=-60)
    lut_gamma = helligkeits_lut_gamma(gamma=0.4)

    bild_kontrast = lut_anwenden(grau_uint8, lut_kontrast)
    bild_gamma = lut_anwenden(grau_uint8, lut_gamma)

    fig, achsen = plt.subplots(1, 3, figsize=(9, 3))
    achsen[0].imshow(grau_uint8, cmap="gray", vmin=0, vmax=255)
    achsen[0].set_title("Original")
    achsen[1].imshow(bild_kontrast, cmap="gray", vmin=0, vmax=255)
    achsen[1].set_title("Kontrast-LUT")
    achsen[2].imshow(bild_gamma, cmap="gray", vmin=0, vmax=255)
    achsen[2].set_title("Gamma-LUT")
    for a in achsen:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel06_ausgabe.png"), dpi=120)

    # --- Beispiel 3: Teilbereichs-Inversion ---
    a, b = 88, 148
    lut_teil = lut_teilinversion(a, b)
    bild_teilinvertiert = lut_anwenden(grau_uint8, lut_teil)

    fig2, achsen2 = plt.subplots(1, 2, figsize=(7, 3.4))
    achsen2[0].plot(np.arange(256), np.arange(256), "k:", label="Identität")
    achsen2[0].plot(np.arange(256), lut_teil, color="darkorange", label=f"LUT [{a},{b}]")
    achsen2[0].set_title("Kennlinie: Teilbereichs-Inversion")
    achsen2[0].set_xlabel("alter Grauwert")
    achsen2[0].set_ylabel("neuer Grauwert")
    achsen2[0].legend(fontsize=7)
    achsen2[1].imshow(bild_teilinvertiert, cmap="gray", vmin=0, vmax=255)
    achsen2[1].set_title(f"Nur Bereich [{a},{b}] invertiert")
    achsen2[1].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel06_teilinversion.png"), dpi=120)
    print("Kapitel 6 Demo abgeschlossen, Grafik gespeichert.")


if __name__ == "__main__":
    demo()
