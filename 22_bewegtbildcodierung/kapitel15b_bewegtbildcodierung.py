"""
Kapitel 22 (Teil 2) - Bewegtbildcodierung
===========================================
Videokompression nutzt aus, dass sich aufeinanderfolgende Bilder
(Frames) meist nur wenig unterscheiden. Zwei Grundtechniken:

1. Differenzbildung: statt jedes Frame einzeln zu speichern, speichert
   man nur die Differenz zum vorherigen Frame -- bei statischen
   Bildbereichen ist diese Differenz nahezu 0 und laesst sich sehr
   effizient (entropie-)kodieren (siehe Kapitel 22, Teil 1).

2. Bewegungskompensation: bewegt sich ein Bildbereich nur seine
   Position, aber nicht sein Inhalt (z. B. ein verschobenes Objekt),
   lohnt es sich, nach der best passenden Position im vorherigen Frame
   zu suchen (Block-Matching) und nur den Bewegungsvektor plus eine
   kleine Restdifferenz zu speichern -- das ist deutlich weniger
   Datenmenge als das gesamte Differenzbild.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def frame_erzeugen(verschiebung_x: int, verschiebung_y: int, groesse: int = 128) -> np.ndarray:
    """Erzeugt ein Frame durch Verschiebung des Testbilds -- simuliert
    ein bewegtes Objekt zwischen zwei Videobildern."""
    basis = testbild_grau(groesse)
    return np.roll(np.roll(basis, verschiebung_y, axis=0), verschiebung_x, axis=1)


def differenzbild(frame_a: np.ndarray, frame_b: np.ndarray) -> np.ndarray:
    """Einfachste Form der Bewegtbildkodierung: reine Pixel-Differenz
    zwischen zwei aufeinanderfolgenden Frames."""
    return frame_b - frame_a


def block_matching(frame_referenz: np.ndarray, frame_aktuell: np.ndarray,
                    blockgroesse: int = 16, suchbereich: int = 8):
    """Einfache blockbasierte Bewegungsschaetzung: fuer jeden Block im
    aktuellen Frame wird im Referenzframe innerhalb von +/- suchbereich
    Pixeln der am besten passende Block gesucht (kleinste
    Summenabweichung, "Sum of Absolute Differences").

    Rueckgabe: Bewegungsvektorfeld (dy, dx) je Block sowie das
    Restfehlerbild nach Bewegungskompensation."""
    Z, S = frame_aktuell.shape
    vektorfeld = np.zeros((Z // blockgroesse, S // blockgroesse, 2), dtype=int)
    rest = np.zeros_like(frame_aktuell)

    for bz in range(0, Z, blockgroesse):
        for bs in range(0, S, blockgroesse):
            aktueller_block = frame_aktuell[bz:bz + blockgroesse, bs:bs + blockgroesse]

            beste_bewertung = np.inf
            beste_verschiebung = (0, 0)
            for dy in range(-suchbereich, suchbereich + 1):
                for dx in range(-suchbereich, suchbereich + 1):
                    z0, z1 = bz + dy, bz + dy + blockgroesse
                    s0, s1 = bs + dx, bs + dx + blockgroesse
                    if z0 < 0 or s0 < 0 or z1 > Z or s1 > S:
                        continue
                    kandidat = frame_referenz[z0:z1, s0:s1]
                    bewertung = np.sum(np.abs(kandidat - aktueller_block))
                    if bewertung < beste_bewertung:
                        beste_bewertung = bewertung
                        beste_verschiebung = (dy, dx)

            dy, dx = beste_verschiebung
            vektorfeld[bz // blockgroesse, bs // blockgroesse] = beste_verschiebung
            bester_block = frame_referenz[bz + dy:bz + dy + blockgroesse, bs + dx:bs + dx + blockgroesse]
            rest[bz:bz + blockgroesse, bs:bs + blockgroesse] = aktueller_block - bester_block

    return vektorfeld, rest


def demo():
    frame1 = frame_erzeugen(0, 0)
    frame2 = frame_erzeugen(6, -4)  # simuliert eine leichte Kamera-/Objektbewegung

    diff_ohne_kompensation = differenzbild(frame1, frame2)
    vektorfeld, rest_mit_kompensation = block_matching(frame1, frame2)

    energie_ohne = np.sum(diff_ohne_kompensation ** 2)
    energie_mit = np.sum(rest_mit_kompensation ** 2)
    print(f"Restenergie ohne Bewegungskompensation: {energie_ohne:.2f}")
    print(f"Restenergie mit Bewegungskompensation:  {energie_mit:.2f}")
    print(f"Reduktion durch Bewegungskompensation:  {(1 - energie_mit / energie_ohne) * 100:.1f} %")

    fig, achsen = plt.subplots(1, 4, figsize=(12, 3.2))
    achsen[0].imshow(frame1, cmap="gray")
    achsen[0].set_title("Frame 1 (Referenz)")
    achsen[1].imshow(frame2, cmap="gray")
    achsen[1].set_title("Frame 2 (aktuell)")
    achsen[2].imshow(np.abs(diff_ohne_kompensation), cmap="gray")
    achsen[2].set_title("Differenz ohne\nBewegungskompensation")
    achsen[3].imshow(np.abs(rest_mit_kompensation), cmap="gray")
    achsen[3].set_title("Restfehler mit\nBewegungskompensation")
    for a in achsen:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel15b_ausgabe.png"), dpi=120)
    print("Kapitel 22 (Bewegtbildcodierung) Demo abgeschlossen, Grafik gespeichert.")


if __name__ == "__main__":
    demo()
