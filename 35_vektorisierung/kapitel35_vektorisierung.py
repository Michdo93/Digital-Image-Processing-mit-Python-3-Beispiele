"""
Kapitel 35 - Vektorisierung (Freeman-Kettenkode)
===================================================
Eine Objektkontur (z. B. der Rand eines Binaerbild-Objekts) laesst
sich sehr kompakt beschreiben, indem man nur den Startpunkt speichert
und danach fuer jeden weiteren Konturpunkt lediglich die Richtung zum
naechsten Punkt notiert. Diese Richtungscodes -- der Freeman-Kettenkode
-- machen aus tausenden Pixelkoordinaten eine kurze Zahlenfolge.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

# Freeman-Kettenkode, 8er-Nachbarschaft, Richtung 0 = Osten,
# gegen den Uhrzeigersinn zaehlend (Standard-Konvention).
_RICHTUNGEN = [(0, 1), (-1, 1), (-1, 0), (-1, -1),
               (0, -1), (1, -1), (1, 0), (1, 1)]


def _startpunkt_finden(bild_bin: np.ndarray):
    """Sucht den ersten weissen Pixel in Zeilen-/Spaltenreihenfolge --
    garantiert ein Randpixel, da er der am weitesten oben/links
    liegende Punkt des Objekts ist."""
    positionen = np.argwhere(bild_bin == 1)
    if len(positionen) == 0:
        return None
    return tuple(positionen[0])


def freeman_kettenkode(bild_bin: np.ndarray, max_schritte: int = 5000):
    """Verfolgt die Aussenkontur eines einzelnen Objekts nach dem
    Moore-Boundary-Tracing-Verfahren: Ausgehend vom Startpixel wird
    im Uhrzeigersinn um den zuletzt betretenen Pixel herum nach dem
    naechsten weissen Nachbarn gesucht, beginnend direkt nach der
    Richtung, aus der man selbst gekommen ist. Damit umrundet man das
    Objekt einmal komplett und sammelt dabei die Kette der
    Richtungscodes (0-7)."""
    start = _startpunkt_finden(bild_bin)
    if start is None:
        return [], []

    Z, S = bild_bin.shape
    kontur = [start]
    kette = []
    aktuelle_position = start
    letzte_richtung = 4  # wir "kommen" gedanklich von Westen (Index 4 = W)

    for _ in range(max_schritte):
        gefunden = False
        for i in range(8):
            richtung = (letzte_richtung + 1 + i) % 8
            dz, ds = _RICHTUNGEN[richtung]
            nz, ns = aktuelle_position[0] + dz, aktuelle_position[1] + ds
            if 0 <= nz < Z and 0 <= ns < S and bild_bin[nz, ns] == 1:
                kette.append(richtung)
                aktuelle_position = (nz, ns)
                kontur.append(aktuelle_position)
                letzte_richtung = (richtung + 4) % 8  # Rueckrichtung
                gefunden = True
                break
        if not gefunden:
            break
        if aktuelle_position == start and len(kontur) > 2:
            break

    return kette, kontur


def kontur_aus_kettenkode(start, kette: list) -> list:
    """Rekonstruiert die Konturpunkte allein aus Startpunkt und
    Kettenkode -- der Beweis, dass der Kettenkode verlustfrei ist."""
    punkte = [start]
    z, s = start
    for richtung in kette:
        dz, ds = _RICHTUNGEN[richtung]
        z, s = z + dz, s + ds
        punkte.append((z, s))
    return punkte


def _testkreis(groesse: int = 96, radius_anteil: float = 0.3) -> np.ndarray:
    """Erzeugt ein einfaches Binärbild mit einem einzelnen gefüllten
    Kreis -- bewusst einfacher als Testbild 1 (Kapitel 3), damit die
    Konturverfolgung an genau einem klar umrissenen Objekt gezeigt
    werden kann."""
    n = groesse
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    cx, cy, r = n / 2, n / 2, n * radius_anteil
    kreis = ((x - cx) ** 2 + (y - cy) ** 2) <= r ** 2
    return kreis.astype(np.uint8)


def demo():
    bild_bin = _testkreis(96)

    kette, kontur = freeman_kettenkode(bild_bin)
    start = kontur[0]
    rekonstruiert = kontur_aus_kettenkode(start, kette)

    print(f"Konturlaenge: {len(kontur)} Punkte, "
          f"Kettenkode-Laenge: {len(kette)} Richtungscodes")
    print(f"Erste 20 Richtungscodes: {kette[:20]}")

    kontur_arr = np.array(kontur)
    rekonstruiert_arr = np.array(rekonstruiert)

    fig, achsen = plt.subplots(1, 2, figsize=(8, 4.5))
    achsen[0].imshow(bild_bin, cmap="gray")
    achsen[0].plot(kontur_arr[:, 1], kontur_arr[:, 0], "r-", linewidth=1)
    achsen[0].set_title("Binärbild + verfolgte\nAussenkontur")
    achsen[1].plot(rekonstruiert_arr[:, 1], -rekonstruiert_arr[:, 0], "b-", linewidth=1)
    achsen[1].set_title("Nur aus Startpunkt +\nKettenkode rekonstruiert")
    achsen[1].set_aspect("equal")
    achsen[1].axis("off")
    achsen[0].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel35_vektorisierung.png"), dpi=120)
    print("Kapitel 35 Demo abgeschlossen, Grafik gespeichert.")


if __name__ == "__main__":
    demo()
