"""
Kapitel 26 - Kantenmodelle, Kompass-Gradient und der Marr-Hildreth-Operator
========================================================================
Kapitel 10, 5 und 25 kennen bereits den Sobel-Gradienten und das
Canny-Verfahren. Hier ergaenzen wir das Bild um drei Bausteine:

1. Die klassischen *Kantenmodelle* (Stufen-, Rampen- und Dachkante), mit
   denen sich das Verhalten jedes Kantendetektors sauber erklaeren
   laesst.
2. Den *Kompass-Gradienten* (Template-Matching): statt nur horizontaler
   und vertikaler Ableitung werden acht rotierte Masken verglichen, und
   die staerkste Antwort legt gleichzeitig Betrag und Richtung fest.
3. Den *Marr-Hildreth-Operator* (Laplacian-of-Gaussian, "Mexican Hat"):
   Gauss-Glaettung und Laplace-Ableitung in einem Schritt, Kanten liegen
   an den Nulldurchgaengen statt an einem Schwellenwert.

Am Ende vergleichen wir Sobel, Kompass-Gradient, Marr-Hildreth und Canny
mit Pratt's Figure-of-Merit (FOM) gegen eine bekannte ideale Kante.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_synthetisch, testbild_grau


def falten(bild: np.ndarray, kern: np.ndarray) -> np.ndarray:
    kz, ks = kern.shape
    rz, rs = kz // 2, ks // 2
    gepolstert = np.pad(bild, ((rz, rz), (rs, rs)), mode="edge")
    ausgabe = np.zeros_like(bild, dtype=np.float64)
    for i in range(kz):
        for j in range(ks):
            ausgabe += kern[i, j] * gepolstert[i:i + bild.shape[0], j:j + bild.shape[1]]
    return ausgabe


# ------------------------------------------------------------------
# 1) Kantenmodelle: Stufenkante, Rampenkante, Dachkante als 1D-Profile
# ------------------------------------------------------------------

def stufenkante(n: int = 100, mitte: int = 50, a: float = 0.2, b: float = 0.8) -> np.ndarray:
    profil = np.full(n, a, dtype=np.float64)
    profil[mitte:] = b
    return profil


def rampenkante(n: int = 100, mitte: int = 50, breite: int = 16,
                 a: float = 0.2, b: float = 0.8) -> np.ndarray:
    profil = np.full(n, a, dtype=np.float64)
    profil[mitte + breite // 2:] = b
    anstieg = np.linspace(a, b, breite)
    profil[mitte - breite // 2: mitte + breite // 2] = anstieg
    return profil


def dachkante(n: int = 100, mitte: int = 50, breite: int = 16,
              a: float = 0.2, b: float = 0.9) -> np.ndarray:
    profil = np.full(n, a, dtype=np.float64)
    anstieg = np.linspace(a, b, breite // 2)
    abstieg = np.linspace(b, a, breite // 2)
    profil[mitte - breite // 2: mitte] = anstieg
    profil[mitte: mitte + breite // 2] = abstieg
    return profil


# ------------------------------------------------------------------
# 2) Kompass-Gradient (Template-Matching, 8 Richtungen)
# ------------------------------------------------------------------

def kompass_masken() -> list:
    """Acht um jeweils 45 Grad rotierte 3x3-Masken (Nord, Nordost, ...)."""
    nord = np.array([[-1, -1, -1], [1, -2, 1], [1, 1, 1]], dtype=np.float64)
    masken = [nord]
    aktuell = nord
    # jede weitere Maske entsteht durch Rotation der vorherigen um 45 Grad
    drehreihenfolge = [(0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    ecken = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    basis = nord.copy()
    for schritt in range(1, 8):
        neu = np.zeros_like(basis)
        for i in range(3):
            for j in range(3):
                if (i, j) == (1, 1):
                    neu[i, j] = basis[i, j]
                else:
                    idx = ecken.index((i, j))
                    quelle = ecken[(idx - schritt) % 8]
                    neu[i, j] = nord[quelle]
        masken.append(neu)
    return masken


def kompass_gradient(bild: np.ndarray):
    """Faltet mit allen 8 Kompass-Masken; liefert Betrag (staerkste
    Antwort) und Richtung (Index der Maske, die diese Antwort lieferte)."""
    masken = kompass_masken()
    antworten = np.stack([falten(bild, m) for m in masken], axis=0)
    betrag = np.max(antworten, axis=0)
    richtung = np.argmax(antworten, axis=0)
    return betrag, richtung


def _acht_rotationen(nord: np.ndarray) -> list:
    """Erzeugt aus einer 3x3-'Nord'-Maske alle 8 um jeweils 45 Grad
    rotierten Varianten (Nord, Nordost, Ost, ...), indem die acht
    Randfelder zyklisch verschoben werden (Mittelfeld bleibt fest)."""
    ecken = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    masken = []
    for schritt in range(8):
        neu = np.zeros_like(nord)
        for i in range(3):
            for j in range(3):
                if (i, j) == (1, 1):
                    neu[i, j] = nord[1, 1]
                else:
                    idx = ecken.index((i, j))
                    quelle = ecken[(idx - schritt) % 8]
                    neu[i, j] = nord[quelle]
        masken.append(neu)
    return masken


def robinson_masken() -> list:
    """Die klassischen Robinson-Compass-Masken (3-stufig): im Kern die
    acht Rotationen des Sobel-Kernels, hier aber explizit als eigene,
    fest benannte Kompassrichtungen aufgefasst statt wie bei Sobel als
    getrennte x-/y-Ableitung. Robinson selbst nutzte diese Notation, um
    direkt die Richtung der staerksten Antwort ablesen zu koennen."""
    nord = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    return _acht_rotationen(nord)


def kirsch_masken() -> list:
    """Die klassischen Kirsch-Compass-Masken (5-stufig): staerkerer
    Kontrast zwischen der hellen und dunklen Seite (5 statt 1-2) als bei
    Robinson, dadurch empfindlicher fuer schwache Kanten, aber auch
    rauschempfindlicher."""
    nord = np.array([[5, 5, 5], [-3, 0, -3], [-3, -3, -3]], dtype=np.float64)
    return _acht_rotationen(nord)


def kompass_gradient_allgemein(bild: np.ndarray, masken: list):
    """Wie kompass_gradient(), aber fuer eine beliebig uebergebene Liste
    von 8 Kompass-Masken (Robinson, Kirsch oder die generische Variante
    von oben) - liefert wieder Betrag und Richtungsindex der staerksten
    Antwort."""
    antworten = np.stack([falten(bild, m) for m in masken], axis=0)
    betrag = np.max(antworten, axis=0)
    richtung = np.argmax(antworten, axis=0)
    return betrag, richtung


# ------------------------------------------------------------------
# 3) Marr-Hildreth-Operator (Laplacian-of-Gaussian, "Mexican Hat")
# ------------------------------------------------------------------

def log_kern(radius: int, sigma: float) -> np.ndarray:
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float64)
    r2 = x ** 2 + y ** 2
    faktor = (r2 - 2 * sigma ** 2) / (sigma ** 4)
    kern = faktor * np.exp(-r2 / (2 * sigma ** 2))
    return kern - kern.mean()  # DC-Anteil entfernen, damit flaeche Bereiche 0 ergeben


def marr_hildreth(bild: np.ndarray, sigma: float = 2.0, radius: int | None = None) -> np.ndarray:
    """Faltet das Bild mit dem LoG-Kern und sucht anschliessend
    Nulldurchgaenge in einer 3x3-Nachbarschaft -- Kanten liegen dort,
    wo das gefaltete Bild von positiv nach negativ wechselt (oder
    umgekehrt), nicht an einem festen Schwellenwert."""
    if radius is None:
        radius = max(3, int(round(3 * sigma)))
    kern = log_kern(radius, sigma)
    gefaltet = falten(bild, kern)

    Z, S = gefaltet.shape
    kanten = np.zeros((Z, S), dtype=np.float64)
    gepolstert = np.pad(gefaltet, 1, mode="edge")
    for z in range(Z):
        for s in range(S):
            nachbarschaft = gepolstert[z:z + 3, s:s + 3]
            if nachbarschaft.min() < 0 < nachbarschaft.max():
                kanten[z, s] = 1.0
    return kanten, gefaltet


# ------------------------------------------------------------------
# 4) Pratt's Figure-of-Merit (FOM) -- quantitativer Vergleich
# ------------------------------------------------------------------

def naechster_abstand(kantenbild: np.ndarray, z: int, s: int, max_radius: int = 20) -> float:
    """Sucht ausgehend von (z,s) den naechsten gesetzten Pixel in
    kantenbild und gibt dessen euklidischen Abstand zurueck (einfache,
    aber fuer kleine Testbilder ausreichend schnelle Ringsuche)."""
    if kantenbild[z, s]:
        return 0.0
    Z, S = kantenbild.shape
    for r in range(1, max_radius + 1):
        z0, z1 = max(0, z - r), min(Z, z + r + 1)
        s0, s1 = max(0, s - r), min(S, s + r + 1)
        ausschnitt = kantenbild[z0:z1, s0:s1]
        if ausschnitt.any():
            zz, ss = np.nonzero(ausschnitt)
            abstaende = np.sqrt((zz + z0 - z) ** 2 + (ss + s0 - s) ** 2)
            return float(abstaende.min())
    return float(max_radius)


def pratt_fom(ideal: np.ndarray, gefunden: np.ndarray, alpha: float = 1.0 / 9.0) -> float:
    """Pratt's Figure-of-Merit: bestraft sowohl fehlende als auch
    falsch platzierte Kantenpunkte. FOM = 1 entspricht perfekter
    Uebereinstimmung, FOM nahe 0 einem schlechten Ergebnis."""
    ideal_punkte = np.argwhere(ideal > 0)
    gefunden_punkte = np.argwhere(gefunden > 0)
    i_i = len(ideal_punkte)
    i_a = len(gefunden_punkte)
    if i_i == 0 or i_a == 0:
        return 0.0

    summe = 0.0
    for (z, s) in gefunden_punkte:
        d = naechster_abstand(ideal, z, s)
        summe += 1.0 / (1.0 + alpha * d ** 2)
    return summe / max(i_i, i_a)


def demo():
    # --- 1) Kantenmodelle als 1D-Profile ---
    x = np.arange(100)
    profile = {
        "Stufenkante": stufenkante(),
        "Rampenkante": rampenkante(),
        "Dachkante": dachkante(),
    }
    fig1, achsen1 = plt.subplots(1, 3, figsize=(10, 2.8))
    for ax, (titel, profil) in zip(achsen1, profile.items()):
        ax.plot(x, profil)
        ax.set_title(titel, fontsize=10)
        ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel26_kantenmodelle.png"), dpi=120)

    # --- 2) Kompass-Gradient auf Testbild ---
    bild = testbild_grau(96)
    kompass_betrag, kompass_richtung = kompass_gradient(bild)
    kompass_betrag_n = kompass_betrag / (kompass_betrag.max() + 1e-12)

    # --- 3) Marr-Hildreth (LoG) auf Testbild ---
    log_kanten, log_gefaltet = marr_hildreth(bild, sigma=2.0)

    fig2, achsen2 = plt.subplots(1, 4, figsize=(12, 3.2))
    achsen2[0].imshow(bild, cmap="gray")
    achsen2[0].set_title("Original")
    achsen2[1].imshow(kompass_betrag_n, cmap="gray")
    achsen2[1].set_title("Kompass-Gradient\n(Betrag)")
    achsen2[2].imshow(log_gefaltet, cmap="gray")
    achsen2[2].set_title("LoG (Zwischenergebnis)")
    achsen2[3].imshow(log_kanten, cmap="gray")
    achsen2[3].set_title("Marr-Hildreth\n(Nulldurchgaenge)")
    for a in achsen2:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel26_kompass_und_log.png"), dpi=120)

    # --- Robinson- und Kirsch-Kompassmasken im Vergleich ---
    robinson_betrag, _ = kompass_gradient_allgemein(bild, robinson_masken())
    kirsch_betrag, _ = kompass_gradient_allgemein(bild, kirsch_masken())

    fig3, achsen3 = plt.subplots(1, 3, figsize=(9, 3.2))
    for a, b, titel in zip(
        achsen3,
        [kompass_betrag_n, robinson_betrag / (robinson_betrag.max() + 1e-12),
         kirsch_betrag / (kirsch_betrag.max() + 1e-12)],
        ["Generische Kompassmaske\n(von oben)", "Robinson\n(3-stufig)", "Kirsch\n(5-stufig)"],
    ):
        a.imshow(b, cmap="gray")
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel26_robinson_kirsch.png"), dpi=120)

    # --- 4) Pratt's FOM: Sobel vs. Kompass vs. LoG vs. einfache ideale Kante ---
    # Ideale Kante: exakter Kreisrand des synthetischen Testbilds
    n = 96
    y, x2 = np.mgrid[0:n, 0:n].astype(np.float64)
    cx, cy, r = n / 2, n / 2, n / 4
    abstand_zum_rand = np.abs(np.sqrt((x2 - cx) ** 2 + (y - cy) ** 2) - r)
    ideal_kante = (abstand_zum_rand < 0.75).astype(np.float64)

    testbild_kreis = testbild_synthetisch(n)

    SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    gx = falten(testbild_kreis, SOBEL_X)
    gy = falten(testbild_kreis, SOBEL_Y)
    sobel_betrag = np.sqrt(gx ** 2 + gy ** 2)
    sobel_kante = (sobel_betrag > 0.25 * sobel_betrag.max()).astype(np.float64)

    kompass_b, _ = kompass_gradient(testbild_kreis)
    kompass_kante = (kompass_b > 0.25 * kompass_b.max()).astype(np.float64)

    log_kante, _ = marr_hildreth(testbild_kreis, sigma=1.5)

    fom_sobel = pratt_fom(ideal_kante, sobel_kante)
    fom_kompass = pratt_fom(ideal_kante, kompass_kante)
    fom_log = pratt_fom(ideal_kante, log_kante)

    fig3, achsen3 = plt.subplots(1, 4, figsize=(12, 3.2))
    achsen3[0].imshow(ideal_kante, cmap="gray")
    achsen3[0].set_title("Ideale Kante\n(Kreisrand)")
    achsen3[1].imshow(sobel_kante, cmap="gray")
    achsen3[1].set_title(f"Sobel\nFOM={fom_sobel:.3f}")
    achsen3[2].imshow(kompass_kante, cmap="gray")
    achsen3[2].set_title(f"Kompass-Gradient\nFOM={fom_kompass:.3f}")
    achsen3[3].imshow(log_kante, cmap="gray")
    achsen3[3].set_title(f"Marr-Hildreth\nFOM={fom_log:.3f}")
    for a in achsen3:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel26_fom_vergleich.png"), dpi=120)

    print(f"Pratt's FOM Sobel:           {fom_sobel:.4f}")
    print(f"Pratt's FOM Kompass-Gradient: {fom_kompass:.4f}")
    print(f"Pratt's FOM Marr-Hildreth:    {fom_log:.4f}")
    print("Kapitel 26 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
