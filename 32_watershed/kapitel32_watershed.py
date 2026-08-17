"""
Kapitel 32 - Watershed-Segmentierung
========================================================================
Region Growing und Split-and-Merge (Kapitel 31) sowie Schwellenwerte
(Kapitel 5) sind alle "flaechenorientiert". Die Watershed-Transformation
denkt ein Bild stattdessen als Hoehenlandschaft: Grauwerte werden als
Hoehe interpretiert, das Bild wird von den tiefsten Punkten (Minima) aus
"geflutet", und ueberall dort, wo sich das Wasser aus zwei
unterschiedlichen Minima treffen wuerde, entsteht ein Wasserscheiden-Damm
-- die spaetere Objektgrenze.
"""
import sys
import os
import heapq
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "29_morphologie_partikelanalyse"))
from gdv_utils.testbild import testbild_grau
from kapitel29_morphologie_partikelanalyse import erosion, dilatation, objekte_markieren


# ------------------------------------------------------------------
# 1) Distanztransformation (wiederverwendet die Erosion aus Kapitel 29)
# ------------------------------------------------------------------

def distanztransformation(bild_bin: np.ndarray) -> np.ndarray:
    """Fuer jeden Vordergrundpixel: wie oft muss man das Bild mit einer
    3x3-Erosion (Kapitel 29) noch schrumpfen, bis genau dieser Pixel
    verschwindet? Das ist die (Chebyshev-)Distanz zum naechsten
    Hintergrundpixel bzw. Bildrand -- je zentraler ein Pixel in einem
    Objekt liegt, desto mehr Erosionsschritte uebersteht er."""
    distanz = np.zeros(bild_bin.shape, dtype=np.int32)
    aktuell = bild_bin.astype(np.uint8).copy()
    ebene = 0
    while aktuell.any():
        ebene += 1
        distanz[aktuell == 1] = ebene
        aktuell = erosion(aktuell, groesse=3)
    return distanz


# ------------------------------------------------------------------
# 2) Watershed durch Immersions-Simulation (Vincent/Soille 1991)
# ------------------------------------------------------------------

WASSERSCHEIDE = -1
UNMARKIERT = 0


def _kernbereiche_markieren(bild: np.ndarray, anteil: float = 0.85) -> np.ndarray:
    """Markiert die 'Kernbereiche' hoher Werte als eigene Marker: alle
    Pixel, die mindestens anteil * Maximum erreichen, zusammenhaengend
    gelabelt. Robuster als ein exakter Regionalmaxima-Vergleich (der bei
    flachen Plateaus leicht in viele kleine Fragmente zerfaellt) und
    liefert trotzdem einen kompakten Marker pro Objektzentrum."""
    kern = (bild >= anteil * bild.max()).astype(np.uint8)
    labels, _ = objekte_markieren(kern)
    return labels


def _regionale_minima_markieren(bild: np.ndarray) -> np.ndarray:
    """Markiert zusammenhaengende Gebiete lokaler Minima als eigene
    Marker (fuer ein Gradientenbild: die vermeintlich homogenen
    Bildregionen)."""
    ist_minimum = (bild == erosion(bild, groesse=3))
    labels, anzahl = objekte_markieren(ist_minimum.astype(np.uint8))
    return labels


def watershed(hoehenbild: np.ndarray, marker: np.ndarray | None = None) -> np.ndarray:
    """Flutet hoehenbild ausgehend von den (gegebenen oder automatisch
    aus regionalen Minima bestimmten) Markern in aufsteigender
    Hoehenreihenfolge. Jeder Pixel wird dem Marker zugeordnet, von dem
    aus er zuerst erreicht wird; trifft die Flut an einem Pixel auf
    zwei UNTERSCHIEDLICHE bereits gefluteten Marker, wird er als
    Wasserscheide (-1) markiert und keinem Gebiet mehr zugeteilt."""
    if marker is None:
        marker = _regionale_minima_markieren(hoehenbild)

    Z, S = hoehenbild.shape
    labels = marker.copy().astype(np.int32)

    warteschlange = []
    zaehler = 0  # als Tie-Breaker, damit heapq nie Arrays vergleichen muss
    for z in range(Z):
        for s in range(S):
            if labels[z, s] > 0:
                heapq.heappush(warteschlange, (hoehenbild[z, s], zaehler, z, s))
                zaehler += 1

    besucht = labels > 0
    nachbarn = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    while warteschlange:
        _, _, z, s = heapq.heappop(warteschlange)
        aktuelles_label = labels[z, s]
        if aktuelles_label <= 0:
            continue
        for dz, ds in nachbarn:
            nz, ns = z + dz, s + ds
            if not (0 <= nz < Z and 0 <= ns < S) or besucht[nz, ns]:
                continue
            if labels[nz, ns] == 0:
                labels[nz, ns] = aktuelles_label
                besucht[nz, ns] = True
                heapq.heappush(warteschlange, (hoehenbild[nz, ns], zaehler, nz, ns))
                zaehler += 1
            elif labels[nz, ns] != aktuelles_label and labels[nz, ns] > 0:
                labels[nz, ns] = WASSERSCHEIDE
                besucht[nz, ns] = True

    return labels


# ------------------------------------------------------------------
# Testfiguren
# ------------------------------------------------------------------

def testfigur_beruehrende_kreise(groesse: int = 96) -> np.ndarray:
    """Zwei sich nur leicht ueberlappende Kreise -- der klassische
    Testfall, an dem ein einfacher Schwellenwert (Kapitel 5) oder
    Connected-Component-Labeling (Kapitel 29) nur EIN verschmolzenes
    Objekt findet."""
    y, x = np.mgrid[0:groesse, 0:groesse].astype(np.float64)
    r = groesse * 0.20
    kreis1 = (x - groesse * 0.32) ** 2 + (y - groesse * 0.5) ** 2 <= r ** 2
    kreis2 = (x - groesse * 0.68) ** 2 + (y - groesse * 0.5) ** 2 <= r ** 2
    return (kreis1 | kreis2).astype(np.uint8)


def sobel_betrag(bild: np.ndarray) -> np.ndarray:
    SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    kz, ks = 3, 3
    gepolstert = np.pad(bild, 1, mode="edge")
    gx = np.zeros_like(bild)
    gy = np.zeros_like(bild)
    for i in range(kz):
        for j in range(ks):
            gx += SOBEL_X[i, j] * gepolstert[i:i + bild.shape[0], j:j + bild.shape[1]]
            gy += SOBEL_Y[i, j] * gepolstert[i:i + bild.shape[0], j:j + bild.shape[1]]
    betrag = np.sqrt(gx ** 2 + gy ** 2)
    return betrag / (betrag.max() + 1e-12)


# ------------------------------------------------------------------
# Aktive Konturen (Snakes) -- Alternative zur pixelbasierten Segmentierung
# ------------------------------------------------------------------
# Statt Pixel Regionen zuzuordnen (wie Watershed) oder Kanten pixelweise
# zu detektieren (wie Canny), startet eine "Snake" mit einer groben
# Anfangskontur (z.B. einem Kreis um das vermutete Objekt) und verformt
# diese Kontur iterativ, bis sie sich eng an die tatsaechliche
# Objektkante anschmiegt. Kass, Witkin und Terzopoulos stellten das
# Verfahren 1988 vor.

def _bilineare_abtastung(bild: np.ndarray, y: float, x: float) -> float:
    """Liest einen Grauwert an nicht-ganzzahligen Koordinaten (y, x) per
    bilinearer Interpolation aus (vgl. Kapitel 7) - die Snake-Punkte
    bewegen sich kontinuierlich, nicht nur von Pixel zu Pixel."""
    Z, S = bild.shape
    y = np.clip(y, 0, Z - 1 - 1e-6)
    x = np.clip(x, 0, S - 1 - 1e-6)
    y0, x0 = int(y), int(x)
    y1, x1 = y0 + 1, x0 + 1
    dy, dx = y - y0, x - x0
    return (bild[y0, x0] * (1 - dy) * (1 - dx) + bild[y0, x1] * (1 - dy) * dx +
            bild[y1, x0] * dy * (1 - dx) + bild[y1, x1] * dy * dx)


def kreisfoermige_startkontur(mittelpunkt, radius: float, anzahl_punkte: int = 60) -> np.ndarray:
    """Erzeugt eine kreisfoermige Anfangskontur mit anzahl_punkte
    Stuetzstellen - der uebliche Startpunkt, wenn man weiss, dass sich
    das gesuchte Objekt ungefaehr in der Bildmitte befindet."""
    winkel = np.linspace(0, 2 * np.pi, anzahl_punkte, endpoint=False)
    cy, cx = mittelpunkt
    y = cy + radius * np.sin(winkel)
    x = cx + radius * np.cos(winkel)
    return np.stack([y, x], axis=1)


def aktive_kontur(kantenstaerke: np.ndarray, kontur: np.ndarray, iterationen: int = 150,
                   alpha: float = 0.1, beta: float = 0.1, gamma: float = 1.0,
                   suchradius: int = 2) -> np.ndarray:
    """Verformt eine Startkontur iterativ per Greedy-Snake-Algorithmus:
    Fuer jeden Konturpunkt werden alle Positionen in einem kleinen
    Suchfenster bewertet, und die Position mit der geringsten
    Gesamtenergie wird uebernommen. Die Energie setzt sich aus drei
    Termen zusammen:

      - Elastizitaet (alpha): bestraft grosse Abstaende zum Vorgaenger-
        punkt -- haelt die Kontur zusammenhaengend und "straff".
      - Kruemmung (beta): bestraft starke Richtungsaenderungen --
        haelt die Kontur glatt statt zackig.
      - Bildkraft (gamma): zieht die Kontur zu Stellen starker
        Kantenstaerke -- das eigentliche "Anschmiegen" an die Kante.

    Wichtig: Die Bildkraft wird NEGATIV eingerechnet, da wir die
    Gesamtenergie minimieren, aber hohe Kantenstaerke belohnen wollen."""
    kontur = kontur.copy()
    n = len(kontur)
    versaetze = [(dz, ds) for dz in range(-suchradius, suchradius + 1)
                           for ds in range(-suchradius, suchradius + 1)]

    for _ in range(iterationen):
        neue_kontur = kontur.copy()
        for i in range(n):
            vorgaenger = kontur[i - 1]
            nachfolger = kontur[(i + 1) % n]
            aktuelle_position = kontur[i]

            beste_energie = np.inf
            beste_position = aktuelle_position
            for dz, ds in versaetze:
                kandidat = aktuelle_position + np.array([dz, ds])

                elastizitaet = np.sum((kandidat - vorgaenger) ** 2)
                kruemmung = np.sum((vorgaenger - 2 * kandidat + nachfolger) ** 2)
                bildkraft = -_bilineare_abtastung(kantenstaerke, kandidat[0], kandidat[1])

                energie = alpha * elastizitaet + beta * kruemmung + gamma * bildkraft
                if energie < beste_energie:
                    beste_energie = energie
                    beste_position = kandidat

            neue_kontur[i] = beste_position
        kontur = neue_kontur
    return kontur


def demo():
    # --- 1) Watershed ueber die Distanztransformation: Kreise trennen ---
    kreise = testfigur_beruehrende_kreise(96)
    dist = distanztransformation(kreise)
    marker_kreise = _kernbereiche_markieren(dist, anteil=0.85)
    # Fluten der NEGATIVEN Distanz: die Objektzentren (hoechste Distanz)
    # werden so zu Minima, von denen aus die Wasserscheide waechst.
    labels_kreise = watershed(-dist, marker=marker_kreise)
    labels_kreise[kreise == 0] = 0  # Hintergrund ausblenden

    fig1, achsen1 = plt.subplots(1, 4, figsize=(12, 3.2))
    achsen1[0].imshow(kreise, cmap="gray")
    achsen1[0].set_title("Original\n(2 beruehrende Kreise)")
    achsen1[1].imshow(dist, cmap="viridis")
    achsen1[1].set_title("Distanztransformation")
    achsen1[2].imshow(marker_kreise > 0, cmap="gray")
    achsen1[2].set_title("Marker\n(regionale Maxima)")
    achsen1[3].imshow(labels_kreise, cmap="tab10")
    achsen1[3].set_title("Watershed-Ergebnis\n(getrennte Objekte)")
    for a in achsen1:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel32_distanz_watershed.png"), dpi=120)

    # --- 2) Watershed ueber den Gradienten: Uebersegmentierung ---
    bild = testbild_grau(80)
    gradient = sobel_betrag(bild)
    labels_gradient = watershed(gradient, marker=None)  # automatische Minima -> viele Marker
    anzahl_regionen = len(np.unique(labels_gradient[labels_gradient > 0]))

    # --- 3) Marker-kontrolliertes Watershed: dieselbe Aufnahme, aber mit
    #        nur wenigen, gezielt gesetzten Markern ---
    grobe_marker = np.zeros_like(bild, dtype=np.int32)
    rng_punkte = [(15, 15), (15, 60), (60, 15), (60, 60), (40, 40)]
    for i, (z, s) in enumerate(rng_punkte, start=1):
        grobe_marker[z - 3:z + 3, s - 3:s + 3] = i
    labels_kontrolliert = watershed(gradient, marker=grobe_marker)
    anzahl_kontrolliert = len(np.unique(labels_kontrolliert[labels_kontrolliert > 0]))

    fig2, achsen2 = plt.subplots(1, 4, figsize=(12, 3.2))
    achsen2[0].imshow(bild, cmap="gray")
    achsen2[0].set_title("Original")
    achsen2[1].imshow(gradient, cmap="gray")
    achsen2[1].set_title("Gradientenbetrag\n(Kapitel 10)")
    achsen2[2].imshow(labels_gradient, cmap="nipy_spectral")
    achsen2[2].set_title(f"Watershed, automat.\nMarker ({anzahl_regionen} Regionen)")
    achsen2[3].imshow(labels_kontrolliert, cmap="tab10")
    achsen2[3].set_title(f"Marker-kontrolliert\n({anzahl_kontrolliert} Regionen)")
    for a in achsen2:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel32_gradient_watershed.png"), dpi=120)

    print(f"Anzahl getrennter Kreise: {len(np.unique(labels_kreise[labels_kreise > 0]))} (erwartet: 2)")
    print(f"Regionen bei automatischen Gradienten-Markern (Uebersegmentierung): {anzahl_regionen}")
    print(f"Regionen bei 5 kontrollierten Markern: {anzahl_kontrolliert}")
    print("Kapitel 32 Demo abgeschlossen, Grafiken gespeichert.")

    # --- Aktive Kontur (Snake) auf einem der beiden Kreise ---
    kanten_kreise = sobel_betrag(kreise.astype(np.float64))
    start_kontur = kreisfoermige_startkontur(mittelpunkt=(48, 30.72), radius=15, anzahl_punkte=40)
    end_kontur = aktive_kontur(kanten_kreise, start_kontur, iterationen=200,
                                alpha=0.05, beta=0.0, gamma=3.0, suchradius=2)

    fig3, achsen3 = plt.subplots(1, 2, figsize=(7, 3.6))
    for ax, kontur, titel in zip(achsen3, [start_kontur, end_kontur], ["Startkontur (Kreis)", "Nach 200 Iterationen"]):
        ax.imshow(kreise, cmap="gray")
        geschlossen = np.vstack([kontur, kontur[0]])
        ax.plot(geschlossen[:, 1], geschlossen[:, 0], "r-", linewidth=1.5)
        ax.set_title(titel, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel32_aktive_kontur.png"), dpi=120)
    print("Aktive-Kontur-Grafik gespeichert.")


if __name__ == "__main__":
    demo()
