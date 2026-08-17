"""
Kapitel 36 - Direkte Vektorisierung mit dem Bresenham-Algorithmus
========================================================================
Kapitel 35 hat mit dem Freeman-Kettenkode eine Kontur als Folge von
Richtungscodes gespeichert -- ein Code pro Pixelschritt. Das ist
verlustfrei, aber liefert keine Abstraktion: eine 200 Pixel lange
gerade Strecke braucht 200 Richtungscodes.

Dieses Kapitel geht den umgekehrten Weg: Statt eine Linie *zu zeichnen*
(wie es der Bresenham-Algorithmus normalerweise tut), wird er benutzt,
um eine Pixelkette *zu Geraden zusammenzufassen*. Das Prinzip:

1. Eine Kandidaten-Strecke von einem Startpunkt zu einem versuchsweise
   weiter entfernten Punkt der Kette wird aufgestellt.
2. Fuer jeden Pixel der Kette dazwischen wird der senkrechte Abstand
   zu dieser Geraden geprueft.
3. Solange kein Punkt mehr als eine Toleranz (typischerweise ein
   Pixel) von der Geraden abweicht, wird die Strecke weiter verlaengert.
4. Sobald die Toleranz ueberschritten wird, wird die bisherige Strecke
   (Anfangs- und Endpunkt) gespeichert und eine neue Strecke begonnen.

Ergebnis sind wenige, dafuer lange Vektoren -- mit einer glaettenden
Wirkung gegenueber einzelnen Pixelstoerungen, die der reine Kettenkode
aus Kapitel 35 exakt mitschleppen wuerde.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "35_vektorisierung"))
from kapitel35_vektorisierung import freeman_kettenkode  # Konturverfolgung aus Kapitel 35


def bresenham_linie(p0: tuple, p1: tuple) -> list:
    """Klassischer Bresenham-Algorithmus: liefert alle Pixelkoordinaten
    der idealen Geraden zwischen p0 und p1 (z, s)-Tupel. Wird hier nicht
    zum Zeichnen, sondern als Referenzgerade fuer die Abstandspruefung
    in vektorisiere_kette() gebraucht."""
    z0, s0 = p0
    z1, s1 = p1
    punkte = []
    dz = abs(z1 - z0)
    ds = abs(s1 - s0)
    z, s = z0, s0
    sz = 1 if z1 > z0 else -1
    ss = 1 if s1 > s0 else -1
    if dz > ds:
        fehler = dz / 2.0
        while z != z1:
            punkte.append((z, s))
            fehler -= ds
            if fehler < 0:
                s += ss
                fehler += dz
            z += sz
    else:
        fehler = ds / 2.0
        while s != s1:
            punkte.append((z, s))
            fehler -= dz
            if fehler < 0:
                z += sz
                fehler += ds
            s += ss
    punkte.append((z1, s1))
    return punkte


def senkrechter_abstand(punkt: tuple, start: tuple, ende: tuple) -> float:
    """Senkrechter Abstand von `punkt` zur Geraden durch `start` und
    `ende` -- die praktische Realisierung der Bresenham-Fehlergroesse
    e' aus Abschnitt 13.2.2: solange dieser Abstand klein bleibt, weicht
    die Pixelkette nicht mehr als einen Punkt von der idealen
    Bresenham-Strecke ab."""
    (z0, s0), (z1, s1) = start, ende
    zp, sp = punkt
    laenge = np.hypot(z1 - z0, s1 - s0)
    if laenge < 1e-9:
        return np.hypot(zp - z0, sp - s0)
    return abs((z1 - z0) * (sp - s0) - (s1 - s0) * (zp - z0)) / laenge


def vektorisiere_kette(kette_punkte: list, toleranz: float = 1.0) -> list:
    """Fasst eine geordnete Pixelkette (z.B. eine per Kapitel-25-Kontur-
    verfolgung gewonnene Randkontur) zu moeglichst wenigen, langen
    Vektoren zusammen. Eine Kandidatenstrecke wird solange verlaengert,
    wie kein Zwischenpunkt mehr als `toleranz` Pixel von ihr abweicht
    (Bresenham-Kriterium) -- danach wird die Strecke abgeschlossen und
    eine neue begonnen. Mindestens 3 Punkte legen dabei erst die
    Hauptrichtung fest, bevor ueberhaupt prosaisch prueft wird."""
    if len(kette_punkte) < 2:
        return []

    vektoren = []
    start_idx = 0
    n = len(kette_punkte)

    while start_idx < n - 1:
        ende_idx = min(start_idx + 2, n - 1)  # mind. 3 Punkte pro Kandidatenstrecke
        letzte_gueltige_ende_idx = ende_idx

        while ende_idx < n:
            start_punkt = kette_punkte[start_idx]
            end_punkt = kette_punkte[ende_idx]
            abweichung = max(
                senkrechter_abstand(kette_punkte[k], start_punkt, end_punkt)
                for k in range(start_idx, ende_idx + 1)
            )
            if abweichung > toleranz:
                break
            letzte_gueltige_ende_idx = ende_idx
            ende_idx += 1

        vektoren.append((kette_punkte[start_idx], kette_punkte[letzte_gueltige_ende_idx]))
        start_idx = letzte_gueltige_ende_idx
        if start_idx == 0:  # Kette mit nur 2 Punkten: Notausstieg
            break

    return vektoren


# ------------------------------------------------------------------
# Testfigur: ein Fuenfeck mit geraden Kanten, an einer Stelle mit
# einem kuenstlich gestoerten (um 1 Pixel versetzten) Randpixel
# ------------------------------------------------------------------

def testfigur_fuenfeck(groesse: int = 96) -> np.ndarray:
    ecken = np.array([
        [0.20, 0.50], [0.45, 0.15], [0.80, 0.35],
        [0.70, 0.85], [0.30, 0.80],
    ]) * groesse
    bild = np.zeros((groesse, groesse), dtype=np.uint8)
    for i in range(len(ecken)):
        p0 = tuple(ecken[i].astype(int))
        p1 = tuple(ecken[(i + 1) % len(ecken)].astype(int))
        for (z, s) in bresenham_linie((p0[1], p0[0]), (p1[1], p1[0])):
            if 0 <= z < groesse and 0 <= s < groesse:
                bild[z, s] = 1
    # eine kuenstliche 1-Pixel-Stoerung entlang einer Kante einstreuen
    zs, ss = np.nonzero(bild)
    if len(zs) > 10:
        bild[zs[10], ss[10] + 1] = 1
    return bild


def demo():
    bild_bin = testfigur_fuenfeck(96)
    _, kontur = freeman_kettenkode(bild_bin)

    vektoren = vektorisiere_kette(kontur, toleranz=1.0)

    print(f"Kontur: {len(kontur)} Pixel (Freeman-Kettenkode, Kapitel 35)")
    print(f"Direkte Vektorisierung: {len(vektoren)} Vektoren "
          f"(Kompression um Faktor {len(kontur) / max(1, len(vektoren)):.1f})")

    fig, achsen = plt.subplots(1, 2, figsize=(9, 4.5))
    achsen[0].imshow(bild_bin, cmap="gray")
    achsen[0].set_title(f"Original / Kontur\n({len(kontur)} Pixel)")
    achsen[0].axis("off")

    achsen[1].imshow(np.zeros_like(bild_bin), cmap="gray", vmin=0, vmax=1)
    for (start, ende) in vektoren:
        achsen[1].plot([start[1], ende[1]], [start[0], ende[0]], color="lime", linewidth=1.5)
        achsen[1].plot(start[1], start[0], "o", color="red", markersize=3)
    achsen[1].set_title(f"Vektorisiert\n({len(vektoren)} Vektoren)")
    achsen[1].axis("off")
    achsen[1].set_xlim(0, bild_bin.shape[1])
    achsen[1].set_ylim(bild_bin.shape[0], 0)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel36_vektorisierung.png"), dpi=120)

    # --- Toleranz-Vergleich: strenger vs. lockerer Wert ---
    fig2, achsen2 = plt.subplots(1, 3, figsize=(10.5, 4))
    for ax, tol in zip(achsen2, [0.5, 1.0, 2.5]):
        vek = vektorisiere_kette(kontur, toleranz=tol)
        ax.imshow(np.zeros_like(bild_bin), cmap="gray", vmin=0, vmax=1)
        for (start, ende) in vek:
            ax.plot([start[1], ende[1]], [start[0], ende[0]], color="lime", linewidth=1.5)
        ax.set_title(f"Toleranz={tol}\n{len(vek)} Vektoren")
        ax.axis("off")
        ax.set_xlim(0, bild_bin.shape[1])
        ax.set_ylim(bild_bin.shape[0], 0)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel36_toleranz_vergleich.png"), dpi=120)

    print("Kapitel 36 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
