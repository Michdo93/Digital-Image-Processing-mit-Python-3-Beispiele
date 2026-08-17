"""
Kapitel 52 - Steganographie
=============================
Steganographie versteckt eine Nachricht so in einem Traegermedium
(hier: einem Bild), dass die Existenz der Nachricht selbst verborgen
bleibt -- im Unterschied zur Kryptographie, die eine sichtbare
Nachricht unlesbar macht.

Das klassische Bildverfahren ist LSB-Steganographie (Least Significant
Bit): das niedrigstwertige Bit jedes Pixelwerts hat kaum sichtbaren
Einfluss auf das Bild, kann aber gezielt gesetzt werden, um dort
Nachrichtenbits zu verstecken. Bei 8 Bit pro Pixel aendert das
niedrigste Bit den Grauwert hoechstens um 1 von 255 -- fuer das
menschliche Auge nicht wahrnehmbar.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau, zu_uint8, zu_double


def text_zu_bits(text: str) -> np.ndarray:
    """Wandelt einen Text in ein Array einzelner Bits (0/1) um, inkl.
    eines Terminierungssymbols (Nullbyte), damit der Decoder weiss,
    wann die Nachricht endet."""
    daten = text.encode("utf-8") + b"\x00"
    bits = np.unpackbits(np.frombuffer(daten, dtype=np.uint8))
    return bits


def bits_zu_text(bits: np.ndarray) -> str:
    """Kehrt text_zu_bits() um: liest Bytes, bis das Nullbyte-Terminator
    gefunden wird."""
    volle_bytes = len(bits) // 8
    daten = np.packbits(bits[:volle_bytes * 8]).tobytes()
    ende = daten.find(b"\x00")
    if ende != -1:
        daten = daten[:ende]
    return daten.decode("utf-8", errors="replace")


def verstecken(bild_uint8: np.ndarray, text: str) -> np.ndarray:
    """Versteckt 'text' im niedrigstwertigen Bit jedes Pixels
    (zeilenweise durchnummeriert). Wirft einen Fehler, wenn der Text
    nicht in das Bild passt."""
    bits = text_zu_bits(text)
    kapazitaet = bild_uint8.size
    if len(bits) > kapazitaet:
        raise ValueError(
            f"Text zu lang: braucht {len(bits)} Bit, Bild bietet nur {kapazitaet} Bit Kapazitaet."
        )

    flach = bild_uint8.flatten().copy()
    # niedrigstwertiges Bit loeschen, dann durch das Nachrichtenbit ersetzen
    flach[:len(bits)] = (flach[:len(bits)] & 0b11111110) | bits
    return flach.reshape(bild_uint8.shape)


def auslesen(bild_uint8: np.ndarray, max_zeichen: int = 500) -> str:
    """Liest eine mit verstecken() eingebettete Textnachricht wieder
    aus."""
    anzahl_bits = min(bild_uint8.size, (max_zeichen + 1) * 8)
    flach = bild_uint8.flatten()[:anzahl_bits]
    bits = flach & 0b00000001
    return bits_zu_text(bits)


def demo():
    bild = zu_uint8(testbild_grau(256))
    nachricht = "Steganographie versteckt Daten im niedrigstwertigen Bit."

    bild_mit_nachricht = verstecken(bild, nachricht)
    ausgelesen = auslesen(bild_mit_nachricht)

    differenz = np.abs(bild.astype(int) - bild_mit_nachricht.astype(int))
    print(f"Versteckte Nachricht:  {nachricht}")
    print(f"Ausgelesene Nachricht: {ausgelesen}")
    print(f"Uebereinstimmung: {ausgelesen == nachricht}")
    print(f"Maximale Pixelabweichung durch das Verstecken: {differenz.max()} (von 255)")

    fig, achsen = plt.subplots(1, 3, figsize=(9, 3.2))
    achsen[0].imshow(bild, cmap="gray", vmin=0, vmax=255)
    achsen[0].set_title("Original")
    achsen[1].imshow(bild_mit_nachricht, cmap="gray", vmin=0, vmax=255)
    achsen[1].set_title("Mit versteckter Nachricht\n(optisch ununterscheidbar)")
    achsen[2].imshow(differenz, cmap="gray", vmin=0, vmax=1)
    achsen[2].set_title("Differenzbild\n(x255 verstaerkt sichtbar)")
    for a in achsen:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel52_ausgabe.png"), dpi=120)
    print("Kapitel 52 Demo abgeschlossen, Grafik gespeichert.")


if __name__ == "__main__":
    demo()
