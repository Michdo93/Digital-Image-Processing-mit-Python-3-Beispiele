"""
Kapitel 27 - Kanten-Nachbearbeitung als eigenstaendige Bausteine
========================================================================
In Kapitel 25 stecken Non-Maximum-Suppression und Hysterese-Schwellwert
fest im Canny-Verfahren. Dabei sind es eigenstaendige Werkzeuge, die
sich auf *jedes* Gradientenbild anwenden lassen -- zum Beispiel auf den
einfachen Sobel-Betrag aus Kapitel 10, ganz ohne vorherige
Gauss-Glaettung oder Richtungsberechnung.

Dieses Kapitel loest die drei Bausteine heraus:

1. Eine *ungerichtete* Non-Maximum-Suppression, die nur die lokale
   8er-Nachbarschaft betrachtet (kein Gradientenwinkel noetig) --
   deutlich einfacher, daher etwas groeber als die gerichtete Version
   aus Kapitel 25.
2. Den Hysterese-Schwellwert als wiederverwendbare Funktion, anwendbar
   auf beliebige Gradientenbilder.
3. Das *Constraint-Thinning*: das Skelettierungsverfahren aus Kapitel 34
   wird so eingeschraenkt, dass bereits als Maxima erkannte Punkte nie
   geloescht werden -- das schliesst Luecken, die durch die lokale
   Natur von Kantenoperatoren an Kreuzungspunkten entstehen.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def falten(bild: np.ndarray, kern: np.ndarray) -> np.ndarray:
    kz, ks = kern.shape
    rz, rs = kz // 2, ks // 2
    gepolstert = np.pad(bild, ((rz, rz), (rs, rs)), mode="edge")
    ausgabe = np.zeros_like(bild, dtype=np.float64)
    for i in range(kz):
        for j in range(ks):
            ausgabe += kern[i, j] * gepolstert[i:i + bild.shape[0], j:j + bild.shape[1]]
    return ausgabe


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)


def sobel_betrag(bild: np.ndarray) -> np.ndarray:
    gx = falten(bild, SOBEL_X)
    gy = falten(bild, SOBEL_Y)
    betrag = np.sqrt(gx ** 2 + gy ** 2)
    return betrag / (betrag.max() + 1e-12)


# ------------------------------------------------------------------
# 1) Ungerichtete Non-Maximum-Suppression (wirkt auf JEDES Gradientenbild)
# ------------------------------------------------------------------

def non_maximum_unterdrueckung_ungerichtet(gradientenbild: np.ndarray) -> np.ndarray:
    """Behaelt einen Pixel nur, wenn er das Maximum seiner eigenen
    3x3-Nachbarschaft ist -- ohne Kenntnis einer Gradientenrichtung.
    Einfacher als die gerichtete Variante aus Kapitel 25, dafuer etwas
    groebere (potenziell dickere) Ergebnislinien."""
    Z, S = gradientenbild.shape
    gepolstert = np.pad(gradientenbild, 1, mode="constant")
    ausgabe = np.zeros_like(gradientenbild)
    for z in range(Z):
        for s in range(S):
            nachbarschaft = gepolstert[z:z + 3, s:s + 3]
            if gradientenbild[z, s] == nachbarschaft.max() and gradientenbild[z, s] > 0:
                ausgabe[z, s] = gradientenbild[z, s]
    return ausgabe


# ------------------------------------------------------------------
# 2) Hysterese-Schwellwert als eigenstaendiger, wiederverwendbarer Baustein
# ------------------------------------------------------------------

def hysterese_schwellwert(gradientenbild: np.ndarray, t_niedrig: float, t_hoch: float) -> np.ndarray:
    """Wie Schritt 4 aus Kapitel 25, aber als eigenstaendige Funktion:
    beliebige Gradientenbilder (z.B. reiner Sobel-Betrag) koennen so
    von einem einzelnen starren Schwellenwert auf Hysterese umgestellt
    werden, ohne den Rest von Canny mitzunehmen."""
    stark = gradientenbild >= t_hoch
    schwach = (gradientenbild >= t_niedrig) & ~stark

    akzeptiert = stark.copy()
    Z, S = gradientenbild.shape
    geaendert = True
    while geaendert:
        geaendert = False
        gepolstert = np.pad(akzeptiert, 1, mode="constant")
        for z in range(Z):
            for s in range(S):
                if schwach[z, s] and not akzeptiert[z, s]:
                    if gepolstert[z:z + 3, s:s + 3].any():
                        akzeptiert[z, s] = True
                        geaendert = True
    return akzeptiert.astype(np.float64)


def einfacher_schwellwert(gradientenbild: np.ndarray, t: float) -> np.ndarray:
    return (gradientenbild >= t).astype(np.float64)


# ------------------------------------------------------------------
# 3) Constraint-Thinning: Skelettierung, die geschuetzte Punkte nie loescht
# ------------------------------------------------------------------

def zhang_suen_durchlauf(bild: np.ndarray, geschuetzt: np.ndarray, richtung: int) -> tuple:
    """Ein Zhang-Suen-Durchlauf (wie Kapitel 34), erweitert um eine
    Schutzmaske: Pixel, die in `geschuetzt` gesetzt sind (z.B. weil sie
    ein lokales Gradientenmaximum sind), werden nie geloescht -- das ist
    der Kern des Constraint-Thinning."""
    Z, S = bild.shape
    loeschen = np.zeros((Z, S), dtype=bool)
    for z in range(1, Z - 1):
        for s in range(1, S - 1):
            if bild[z, s] == 0 or geschuetzt[z, s]:
                continue
            p2, p3, p4 = bild[z - 1, s], bild[z - 1, s + 1], bild[z, s + 1]
            p5, p6, p7 = bild[z + 1, s + 1], bild[z + 1, s], bild[z + 1, s - 1]
            p8, p9 = bild[z, s - 1], bild[z - 1, s - 1]
            nachbarn = [p2, p3, p4, p5, p6, p7, p8, p9]
            anzahl_weiss = sum(1 for p in nachbarn if p)
            uebergaenge = sum(
                1 for i in range(8) if nachbarn[i] == 0 and nachbarn[(i + 1) % 8] != 0
            )
            if not (2 <= anzahl_weiss <= 6):
                continue
            if uebergaenge != 1:
                continue
            if richtung == 0:
                if (p2 and p4 and p6) or (p4 and p6 and p8):
                    continue
            else:
                if (p2 and p4 and p8) or (p2 and p6 and p8):
                    continue
            loeschen[z, s] = True
    ergebnis = bild.copy()
    ergebnis[loeschen] = 0
    return ergebnis, loeschen.any()


def constraint_thinning(binaerbild: np.ndarray, geschuetzt: np.ndarray, max_iter: int = 50) -> np.ndarray:
    """Skelettiert binaerbild per Zhang-Suen, verbietet dabei aber das
    Loeschen von Pixeln, die in `geschuetzt` markiert sind (z.B. bereits
    per Non-Maximum-Suppression gefundene Kantenmaxima). Damit bleiben
    starke lokale Maxima erhalten, waehrend die Umgebung ausgeduennt
    wird -- Luecken an Kreuzungspunkten werden so teilweise geschlossen."""
    bild = binaerbild.copy()
    for _ in range(max_iter):
        bild, geaendert1 = zhang_suen_durchlauf(bild, geschuetzt, richtung=0)
        bild, geaendert2 = zhang_suen_durchlauf(bild, geschuetzt, richtung=1)
        if not (geaendert1 or geaendert2):
            break
    return bild


def demo():
    bild = testbild_grau(80)  # klein halten, da mehrere Python-Schleifen-Verfahren im Spiel sind

    betrag = sobel_betrag(bild)

    # --- 1) Ungerichtete NMS direkt auf dem Sobel-Betrag ---
    unterdrueckt = non_maximum_unterdrueckung_ungerichtet(betrag)

    # --- 2) Vergleich: einfacher Schwellwert vs. Hysterese, beide auf
    #        demselben (bereits unterdrueckten) Gradientenbild ---
    einfach = einfacher_schwellwert(unterdrueckt, t=0.25)
    hysterese = hysterese_schwellwert(unterdrueckt, t_niedrig=0.10, t_hoch=0.30)

    fig1, achsen1 = plt.subplots(1, 4, figsize=(12, 3.2))
    bilder = [
        ("Sobel-Betrag", betrag),
        ("Ungerichtete NMS", unterdrueckt),
        ("Einfacher Schwellwert", einfach),
        ("Hysterese-Schwellwert", hysterese),
    ]
    for ax, (titel, b) in zip(achsen1, bilder):
        ax.imshow(b, cmap="gray")
        ax.set_title(titel, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel27_nms_und_hysterese.png"), dpi=120)

    # --- 3) Constraint-Thinning: Ausgangspunkt ist absichtlich der noch
    #        NICHT unterdrueckte Sobel-Betrag, per niedrigem Schwellwert
    #        binarisiert -- das ergibt breite, mehrere Pixel dicke
    #        "Kantenwaelle". Erst das nachfolgende Thinning macht daraus
    #        eine duenne Linie. Als geschuetzte Punkte dienen die
    #        bereits per Hysterese (auf dem unterdrueckten Betrag)
    #        gefundenen "sicheren" Kantenpixel.
    binaer = (betrag >= 0.15).astype(np.uint8)
    geschuetzt = hysterese >= 0.30

    normal_geduennt = constraint_thinning(binaer, geschuetzt=np.zeros_like(geschuetzt))
    constraint_geduennt = constraint_thinning(binaer, geschuetzt=geschuetzt)

    fig2, achsen2 = plt.subplots(1, 3, figsize=(9, 3.2))
    achsen2[0].imshow(binaer, cmap="gray")
    achsen2[0].set_title("Binaeres Kantenbild\n(vor Thinning)")
    achsen2[1].imshow(normal_geduennt, cmap="gray")
    achsen2[1].set_title("Normales Thinning\n(Kapitel 34)")
    achsen2[2].imshow(constraint_geduennt, cmap="gray")
    achsen2[2].set_title("Constraint-Thinning\n(Maxima geschuetzt)")
    for a in achsen2:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel27_constraint_thinning.png"), dpi=120)

    print(f"Pixel im binaeren Kantenbild:      {int(binaer.sum())}")
    print(f"Pixel nach normalem Thinning:      {int(normal_geduennt.sum())}")
    print(f"Pixel nach Constraint-Thinning:    {int(constraint_geduennt.sum())}")
    print("Kapitel 27 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
