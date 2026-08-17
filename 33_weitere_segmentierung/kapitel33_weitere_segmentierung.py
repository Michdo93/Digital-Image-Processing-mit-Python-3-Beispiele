"""
Kapitel 33 - Dynamische Schwellwertbildung, Templates und Füllalgorithmen
========================================================================
Kapitel 5 (Otsu), Kapitel 31 (Gebietswachstum/Split-and-Merge) und
Kapitel 28 (Hough) decken die klassischen Segmentierungsansätze schon
weitgehend ab. Dieses Kapitel ergänzt drei weitere, sehr praktische
Verfahren:

1. Die *dynamische* (lokale) Schwellwertbildung: statt eines einzigen
   globalen Schwellwerts (wie bei Otsu) wird der Schwellwert fuer jeden
   Bildpunkt aus seiner unmittelbaren Umgebung neu berechnet -- damit
   funktioniert die Binarisierung auch bei ungleichmaessig
   ausgeleuchteten Bildern.
2. Die Segmentierung über *Templates*: ist die Form der gesuchten
   Objekte bekannt, koennen vorgefertigte Schablonen direkt im Bild
   gesucht werden.
3. Die Segmentierung über Kantendetektion mit anschliessendem
   *Füllalgorithmus*, bei dem kleine Lücken in der Umrandung durch
   abnehmend kleine "Pinselgrössen" geschlossen werden.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau, zu_uint8


# ------------------------------------------------------------------
# 1) Dynamische (lokale) Schwellwertbildung
# ------------------------------------------------------------------

def lokaler_mittelwert(bild: np.ndarray, fenstergroesse: int) -> np.ndarray:
    """Berechnet fuer jeden Pixel den Mittelwert seiner
    fenstergroesse x fenstergroesse grossen Umgebung -- per
    Integralbild (Summed-Area-Table), damit die Berechnung nicht
    Pixel-fuer-Pixel mit einer eigenen Schleife ueber das Fenster
    erfolgen muss."""
    Z, S = bild.shape
    r = fenstergroesse // 2
    gepolstert = np.pad(bild, r, mode="edge")
    integral = np.cumsum(np.cumsum(gepolstert, axis=0), axis=1)
    integral = np.pad(integral, ((1, 0), (1, 0)), mode="constant")

    ausgabe = np.zeros((Z, S), dtype=np.float64)
    fenster = 2 * r + 1
    for z in range(Z):
        for s in range(S):
            z0, z1 = z, z + fenster
            s0, s1 = s, s + fenster
            summe = (integral[z1, s1] - integral[z0, s1]
                     - integral[z1, s0] + integral[z0, s0])
            ausgabe[z, s] = summe / (fenster * fenster)
    return ausgabe


def dynamische_schwellwertbildung(bild: np.ndarray, fenstergroesse: int = 15,
                                   offset: float = -0.02) -> np.ndarray:
    """Binarisiert ein Bild mit einem lokal berechneten Schwellwert:
    ein Pixel wird zum Objekt, wenn sein Grauwert über dem Mittelwert
    seiner eigenen Umgebung liegt (plus/minus `offset`). Dahinter steckt
    die Annahme, dass Hintergrund und Objekt in einem hinreichend
    kleinen Ausschnitt etwa gleich häufig vorkommen."""
    schwelle = lokaler_mittelwert(bild, fenstergroesse) + offset
    return (bild > schwelle).astype(np.float64)


def histogramm_glaetten(histogramm: np.ndarray, fensterbreite: int = 5) -> np.ndarray:
    """Glättet ein Histogramm durch einen gleitenden Mittelwert, damit
    lokale Minima (zur Bestimmung eines bimodalen Schwellwerts) nicht
    durch kleine statistische Schwankungen verdeckt werden."""
    kern = np.ones(fensterbreite) / fensterbreite
    return np.convolve(histogramm, kern, mode="same")


def bimodalen_schwellwert_finden(bild_uint8: np.ndarray, glaettung: int = 5) -> int:
    """Bestimmt den Schwellwert als das globale Minimum zwischen den
    zwei größten Maxima eines geglätteten Histogramms -- die klassische
    Umsetzung des bimodalen Histogramms aus Kapitel 41."""
    histogramm, _ = np.histogram(bild_uint8, bins=256, range=(0, 256))
    geglaettet = histogramm_glaetten(histogramm.astype(np.float64), glaettung)

    # die zwei staerksten, hinreichend weit auseinanderliegenden Maxima suchen
    maxima = []
    for i in range(1, 255):
        if geglaettet[i] > geglaettet[i - 1] and geglaettet[i] > geglaettet[i + 1]:
            maxima.append(i)
    if len(maxima) < 2:
        return int(np.argmin(geglaettet))
    maxima.sort(key=lambda i: geglaettet[i], reverse=True)
    m1, m2 = sorted(maxima[:2])
    tal = m1 + int(np.argmin(geglaettet[m1:m2 + 1]))
    return tal


# ------------------------------------------------------------------
# 2) Segmentierung ueber Templates
# ------------------------------------------------------------------

def template_suchen(bild_bin: np.ndarray, template: np.ndarray, schwelle: float = 0.85) -> list:
    """Sucht ein binaeres Template an allen Positionen im Bild und
    meldet jede Stelle, an der mindestens `schwelle` (z.B. 85%) der
    Templatepixel mit dem darunterliegenden Bildausschnitt
    uebereinstimmen. Geeignet, wenn nur wenige, bekannte Objektformen
    im Bild vorkommen -- typisch fuer die industrielle Bildverarbeitung
    mit konstanten Aufnahmebedingungen."""
    Z, S = bild_bin.shape
    tz, ts = template.shape
    treffer = []
    template_groesse = template.sum()
    if template_groesse == 0:
        return treffer

    for z in range(0, Z - tz + 1):
        for s in range(0, S - ts + 1):
            ausschnitt = bild_bin[z:z + tz, s:s + ts]
            uebereinstimmung = np.sum(ausschnitt == template) / (tz * ts)
            if uebereinstimmung >= schwelle:
                treffer.append((z, s, uebereinstimmung))
    return _treffer_ausduennen(treffer, tz, ts)


def _treffer_ausduennen(treffer: list, tz: int, ts: int) -> list:
    """Mehrere ueberlappende Treffer fuer dasselbe Objekt werden auf
    den jeweils besten in der Nachbarschaft reduziert (einfaches
    Non-Maximum-Suppression auf den Trefferkoordinaten)."""
    treffer_sortiert = sorted(treffer, key=lambda t: t[2], reverse=True)
    ausgewaehlt = []
    for (z, s, wert) in treffer_sortiert:
        if all(abs(z - az) >= tz // 2 or abs(s - as_) >= ts // 2 for (az, as_, _) in ausgewaehlt):
            ausgewaehlt.append((z, s, wert))
    return ausgewaehlt


def rotierte_templates(template: np.ndarray) -> dict:
    """Erzeugt das Template in 4 Rotationen (0/90/180/270 Grad) -- fuer
    Objekte mit fester, aber unbekannter Orientierung."""
    return {
        0: template,
        90: np.rot90(template, k=1),
        180: np.rot90(template, k=2),
        270: np.rot90(template, k=3),
    }


# ------------------------------------------------------------------
# 3) Segmentierung mit Kantendetektion + Füllalgorithmen
# ------------------------------------------------------------------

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


def kantenbild(bild: np.ndarray, schwelle: float = 0.2) -> np.ndarray:
    gx = falten(bild, SOBEL_X)
    gy = falten(bild, SOBEL_Y)
    betrag = np.sqrt(gx ** 2 + gy ** 2)
    betrag /= (betrag.max() + 1e-12)
    return (betrag > schwelle).astype(np.uint8)


def dilatieren(bin_bild: np.ndarray, pinselgroesse: int) -> np.ndarray:
    """Einfache quadratische Dilatation mit einem
    pinselgroesse x pinselgroesse grossen Element (vergleiche Kapitel 29)."""
    if pinselgroesse <= 1:
        return bin_bild.copy()
    r = pinselgroesse // 2
    gepolstert = np.pad(bin_bild, r, mode="constant")
    ausgabe = np.zeros_like(bin_bild)
    Z, S = bin_bild.shape
    for z in range(Z):
        for s in range(S):
            fenster = gepolstert[z:z + 2 * r + 1, s:s + 2 * r + 1]
            ausgabe[z, s] = 1 if fenster.any() else 0
    return ausgabe


def fluten(bin_bild: np.ndarray, startpunkt: tuple) -> np.ndarray:
    """Flood-Fill (4er-Nachbarschaft) ausgehend von `startpunkt` --
    fuellt alle Hintergrundpixel, die ohne Ueberschreiten einer
    Kantenlinie erreichbar sind."""
    Z, S = bin_bild.shape
    gefuellt = np.zeros((Z, S), dtype=np.uint8)
    stapel = [startpunkt]
    besucht = np.zeros((Z, S), dtype=bool)
    besucht[startpunkt] = True
    while stapel:
        z, s = stapel.pop()
        gefuellt[z, s] = 1
        for dz, ds in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nz, ns = z + dz, s + ds
            if 0 <= nz < Z and 0 <= ns < S and not besucht[nz, ns] and bin_bild[nz, ns] == 0:
                besucht[nz, ns] = True
                stapel.append((nz, ns))
    return gefuellt


def segmentierung_mit_luecken_schliessen(bild: np.ndarray, startpunkt: tuple,
                                          pinselgroessen: list = (7, 3, 1)) -> np.ndarray:
    """Segmentiert ein Objekt über seine Kantenumrandung: Die erste,
    gröbste Pinselgrösse dilatiert die Kanten so stark, dass auch
    grössere Lücken sicher geschlossen sind -- die Füllung "läuft"
    dadurch garantiert nicht aus, ergibt aber eine noch grobe,
    aufgedickte Kontur. Jede weitere, feinere Pinselgrösse verfeinert
    diese Kontur wieder, darf sich dabei aber nur innerhalb eines
    (leicht aufgeweiteten) Toleranzbereichs um die vorherige, sichere
    Füllung ausbreiten -- so kann die Füllung durch noch offene, feine
    Lücken nicht plötzlich wieder nach aussen entkommen."""
    kanten = kantenbild(bild)
    erlaubtes_gebiet = None
    ergebnis = None

    for groesse in pinselgroessen:
        erweiterte_kanten = dilatieren(kanten, groesse)
        if erlaubtes_gebiet is None:
            gesperrt = erweiterte_kanten
        else:
            toleranzbereich = dilatieren(erlaubtes_gebiet, groesse + 4)
            gesperrt = np.clip(
                erweiterte_kanten.astype(int) + (1 - toleranzbereich.astype(int)), 0, 1
            ).astype(np.uint8)
        gefuellt = fluten(gesperrt, startpunkt)
        erlaubtes_gebiet = gefuellt
        ergebnis = gefuellt

    return np.clip(ergebnis.astype(int) + kanten.astype(int), 0, 1)


def demo():
    bild = testbild_grau(80)

    # --- 1) Dynamische Schwellwertbildung bei ungleichmaessiger Beleuchtung ---
    n = bild.shape[0]
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    beleuchtungsgradient = 0.5 * (x / n)  # von links dunkel nach rechts hell
    bild_ungleich = np.clip(bild * 0.6 + beleuchtungsgradient, 0, 1)

    global_schwelle = bimodalen_schwellwert_finden(zu_uint8(bild_ungleich)) / 255.0
    global_binaer = (bild_ungleich > global_schwelle).astype(np.float64)
    dynamisch_binaer = dynamische_schwellwertbildung(bild_ungleich, fenstergroesse=15)

    fig1, achsen1 = plt.subplots(1, 3, figsize=(9, 3.2))
    achsen1[0].imshow(bild_ungleich, cmap="gray")
    achsen1[0].set_title("Original\n(mit Beleuchtungsgradient)")
    achsen1[1].imshow(global_binaer, cmap="gray")
    achsen1[1].set_title(f"Globaler Schwellwert\n({global_schwelle:.2f})")
    achsen1[2].imshow(dynamisch_binaer, cmap="gray")
    achsen1[2].set_title("Dynamischer\n(lokaler) Schwellwert")
    for a in achsen1:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel33_dynamischer_schwellwert.png"), dpi=120)

    # --- 2) Template-Segmentierung: mehrere kleine Kreuze in einem Bild ---
    n2 = 80
    szene = np.zeros((n2, n2), dtype=np.uint8)
    kreuz = np.zeros((9, 9), dtype=np.uint8)
    kreuz[4, :] = 1
    kreuz[:, 4] = 1
    positionen = [(10, 12), (30, 50), (55, 20), (60, 60)]
    for (pz, ps) in positionen:
        szene[pz:pz + 9, ps:ps + 9] = kreuz
    # etwas Rauschen zufuegen, damit die Suche realistischer ist
    rng = np.random.default_rng(0)
    rauschen_maske = rng.random((n2, n2)) < 0.01
    szene = np.clip(szene + rauschen_maske.astype(np.uint8), 0, 1)

    treffer = template_suchen(szene, kreuz, schwelle=0.9)

    fig2, ax2 = plt.subplots(figsize=(4.5, 4.5))
    ax2.imshow(szene, cmap="gray")
    for (z, s, wert) in treffer:
        rect = plt.Rectangle((s, z), 9, 9, fill=False, edgecolor="lime", linewidth=1.5)
        ax2.add_patch(rect)
    ax2.set_title(f"Template-Suche: {len(treffer)} von {len(positionen)} Kreuzen gefunden")
    ax2.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel33_template_suche.png"), dpi=120)

    # --- 3) Segmentierung mit Kantendetektion + Fuellalgorithmus, Kanten
    #        absichtlich mit kleinen Luecken ---
    kreis_bild = np.zeros((80, 80), dtype=np.float64)
    yk, xk = np.mgrid[0:80, 0:80].astype(np.float64)
    kreis_maske = ((xk - 40) ** 2 + (yk - 40) ** 2) <= 25 ** 2
    kreis_bild[kreis_maske] = 1.0
    # kuenstliche, mehrere Pixel breite Luecken in den Kreisrand schneiden
    kanten_test = kantenbild(kreis_bild)
    luecken_kanten = kanten_test.copy()
    zs, ss = np.nonzero(luecken_kanten)
    rng2 = np.random.default_rng(1)
    for idx in rng2.choice(len(zs), size=6, replace=False):
        z0, s0 = zs[idx], ss[idx]
        luecken_kanten[max(0, z0 - 2):z0 + 3, max(0, s0 - 2):s0 + 3] = 0

    # Fuellung direkt auf dem geloecherten Kantenbild, ganz ohne Reparatur
    ohne_reparatur = fluten(luecken_kanten, (40, 40))

    # mit abnehmenden Pinselgroessen und Toleranzbereich repariert (s.o.)
    ergebnis_repariert = segmentierung_mit_luecken_schliessen(
        kreis_bild, startpunkt=(40, 40), pinselgroessen=(7, 3, 1)
    )

    fig3, achsen3 = plt.subplots(1, 3, figsize=(9, 3.2))
    achsen3[0].imshow(luecken_kanten, cmap="gray")
    achsen3[0].set_title("Kantenbild\nmit kuenstlichen Luecken")
    achsen3[1].imshow(ohne_reparatur, cmap="gray")
    achsen3[1].set_title("Fuellung ohne\nLueckenschluss\n(laeuft aus)")
    achsen3[2].imshow(ergebnis_repariert, cmap="gray")
    achsen3[2].set_title("Fuellung nach\nLueckenschluss\n(7 -> 3 -> 1)")
    for a in achsen3:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel33_luecken_fuellen.png"), dpi=120)

    kreisflaeche_ideal = int(kreis_maske.sum())
    print(f"Bimodaler Schwellwert (global): {global_schwelle:.3f}")
    print(f"Template-Treffer: {len(treffer)} von {len(positionen)} platzierten Kreuzen")
    print(f"Ideale Kreisflaeche: {kreisflaeche_ideal} Pixel")
    print(f"Ausgelaufene Fuellung (ohne Reparatur): {int(ohne_reparatur.sum())} Pixel gefuellt")
    print(f"Fuellung nach Lueckenschluss: {int(ergebnis_repariert.sum())} Pixel gefuellt")
    print("Kapitel 33 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
