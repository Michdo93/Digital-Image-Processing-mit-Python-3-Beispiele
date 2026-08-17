"""
Kapitel 12 - Bewegungsdetektion
==================================
Ein sehr verbreitetes Anwendungsgebiet der Bildverarbeitung ist die
Erkennung sich bewegender Objekte in einer Bildsequenz (Video). Zwei
Grundtechniken dafuer:

1. Einfache Differenzbildung zwischen zwei aufeinanderfolgenden
   Frames -- schnell, aber mit zwei bekannten Schwaechen: bewegte
   Objekte werden im Differenzbild immer ZWEI MAL sichtbar (an ihrer
   alten und ihrer neuen Position), und grossflaechige, einfarbige
   Objekte werden schlecht erkannt.

2. Hintergrundschaetzung ueber die gesamte Sequenz per gleitendem
   Mittelwert -- deutlich robuster, weil ein tatsaechliches Modell des
   (unbewegten) Hintergrunds vorliegt, gegen das jedes neue Frame
   verglichen werden kann.

Wichtig: Dies ist NICHT dasselbe wie die Differenzbildung aus Kapitel 22 (dort geht es um Videokompression -- moeglichst wenig Daten pro
Frame) und auch nicht dasselbe wie die Hintergrundkorrektur aus
Kapitel 10 (dort wird ein EINZELNES Bild raeumlich weichgezeichnet, um
einen Beleuchtungsgradienten zu entfernen). Hier schaetzen wir den
Hintergrund zeitlich, aus vielen Frames derselben Szene.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def frame_mit_bewegtem_objekt(zeitschritt: int, groesse: int = 128,
                               objekt_groesse: int = 14) -> np.ndarray:
    """Erzeugt ein einzelnes Frame einer synthetischen Videosequenz:
    ein fester Hintergrund (das Testbild) plus ein dunkles quadratisches
    Objekt, das sich mit jedem Zeitschritt diagonal ueber das Bild
    bewegt (mit Umlauf am Bildrand via Modulo)."""
    hintergrund = testbild_grau(groesse)
    frame = hintergrund.copy()

    x = (zeitschritt * 9) % (groesse - objekt_groesse)
    y = (zeitschritt * 7) % (groesse - objekt_groesse)
    frame[y:y + objekt_groesse, x:x + objekt_groesse] = 0.05
    return frame


def differenzbild_bewegung(frame_k: np.ndarray, frame_k1: np.ndarray, gmax: float = 1.0) -> np.ndarray:
    """Symmetrisch um Grau codiertes Differenzbild zwischen zwei Frames:
    delta = 0.5 * (gmax + frame_k1 - frame_k). Identische Bereiche
    ergeben exakt gmax/2 (mittleres Grau), positive Aenderungen gehen
    Richtung Weiss, negative Richtung Schwarz. So bleibt das Ergebnis
    immer im darstellbaren Bereich [0, gmax], ganz ohne die Extremwerte
    des einfachen Differenzbilds aus Kapitel 22 abschneiden zu muessen."""
    delta = 0.5 * (gmax + frame_k1 - frame_k)
    return np.clip(delta, 0.0, gmax)


def schwellenwert_bewegung(diff: np.ndarray, toleranz: float = 0.08, gmax: float = 1.0) -> np.ndarray:
    """Hebt bewegte Bereiche im Differenzbild hervor: alles, was mehr
    als 'toleranz' vom mittleren Grau (gmax/2, d.h. 'keine Aenderung')
    abweicht, wird als Bewegung erkannt (weiss); der Rest (nahe am
    mittleren Grau, also unveraendert) bleibt schwarz."""
    mitte = gmax / 2
    return (np.abs(diff - mitte) > toleranz).astype(np.float64)


def hintergrund_schaetzen(frames: list, alpha: float = 0.9) -> np.ndarray:
    """Schaetzt den (unbewegten) Hintergrund einer Bildsequenz per
    gleitendem Mittelwert: B_n = alpha*B_(n-1) + (1-alpha)*I_n. Bewegen
    sich die Objekte oft genug, sodass jede Bildstelle irgendwann frei
    einsehbar ist, verschwinden sie in diesem Mittelwert und es bleibt
    nur der Hintergrund uebrig. Der Hintergrund wird mit dem ersten
    Frame initialisiert. Je naeher alpha an 1 liegt, desto laenger
    dauert die Einschwingzeit, aber desto stabiler das Ergebnis."""
    hintergrund = frames[0].copy()
    for frame in frames[1:]:
        hintergrund = alpha * hintergrund + (1 - alpha) * frame
    return hintergrund


def demo():
    anzahl_frames = 60
    frames = [frame_mit_bewegtem_objekt(t) for t in range(anzahl_frames)]

    # --- Problem 1: einfache Differenzbildung zwischen zwei Frames ---
    frame_a, frame_b = frames[10], frames[11]
    diff_einfach = differenzbild_bewegung(frame_a, frame_b)
    maske_einfach = schwellenwert_bewegung(diff_einfach, toleranz=0.08)

    print(f"Einfache Differenzbildung: {maske_einfach.sum():.0f} weisse Pixel "
          f"(Objekt an ZWEI Positionen sichtbar -- alte und neue Stelle)")

    fig1, achsen1 = plt.subplots(1, 4, figsize=(12, 3))
    for a, b, titel in zip(
        achsen1,
        [frame_a, frame_b, diff_einfach, maske_einfach],
        ["Frame k", "Frame k+1", "Differenzbild\n(Grau = keine Änderung)", "Schwellenwert\n(Bewegung weiß)"],
    ):
        a.imshow(b, cmap="gray", vmin=0, vmax=1)
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel12_differenzbild.png"), dpi=120)

    # --- Loesung: Hintergrundschaetzung ueber die ganze Sequenz ---
    hintergrund = hintergrund_schaetzen(frames, alpha=0.9)
    aktuelles_frame = frames[-1]
    diff_hg = differenzbild_bewegung(hintergrund, aktuelles_frame)
    maske_hg = schwellenwert_bewegung(diff_hg, toleranz=0.08)

    print(f"Hintergrundschätzung: {maske_hg.sum():.0f} weisse Pixel "
          f"(Objekt nur an SEINER AKTUELLEN Position sichtbar)")

    fig2, achsen2 = plt.subplots(1, 4, figsize=(12, 3))
    for a, b, titel in zip(
        achsen2,
        [aktuelles_frame, hintergrund, diff_hg, maske_hg],
        ["Aktuelles Frame", "Geschätzter\nHintergrund", "Differenzbild", "Schwellenwert\n(Bewegung weiß)"],
    ):
        a.imshow(b, cmap="gray", vmin=0, vmax=1)
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel12_hintergrundschaetzung.png"), dpi=120)

    print("Kapitel 12 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
