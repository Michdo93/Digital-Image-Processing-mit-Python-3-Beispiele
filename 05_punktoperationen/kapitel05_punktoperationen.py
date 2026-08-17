"""
Kapitel 5 - Punktoperationen: Arithmetik, Kontrastspreizung,
Histogrammausgleich und Schwellenwerte
========================================================================
Eine Punktoperation berechnet den neuen Wert eines Pixels ausschliesslich
aus seinem eigenen alten Wert, y = f(x) -- ganz ohne Blick auf die
Nachbarschaft (die Nachbarschaft kommt erst bei der Faltung in Kapitel 10
ins Spiel). Punktoperationen sind trotz -- oder gerade wegen -- dieser
Einfachheit die Grundlage der klassischen Bildverbesserung
("Enhancement"): Helligkeit und Kontrast anpassen, Kontrast spreizen
oder automatisch ausgleichen, und schliesslich ein Graustufenbild per
Schwellenwert in ein Binaerbild verwandeln (ein erster, einfacher
Schritt in Richtung Bildsegmentierung).

Alle Funktionen arbeiten auf double-Bildern im Wertebereich [0,1].
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau, zu_uint8, zu_double


# ------------------------------------------------------------------
# Arithmetische Punktoperationen
# ------------------------------------------------------------------

def helligkeit_addieren(bild: np.ndarray, wert: float) -> np.ndarray:
    """Addition: y = x + wert -- hellt das Bild gleichmaessig auf
    (wert < 0 dunkelt es entsprechend ab)."""
    return np.clip(bild + wert, 0.0, 1.0)


def kontrast_multiplizieren(bild: np.ndarray, faktor: float) -> np.ndarray:
    """Multiplikation: y = faktor * x -- spreizt (faktor > 1) oder staucht
    (faktor < 1) den Kontrast um den Schwarzpunkt."""
    return np.clip(bild * faktor, 0.0, 1.0)


def komplement(bild: np.ndarray) -> np.ndarray:
    """Komplement: y = 1 - x -- das fotografische Negativ."""
    return 1.0 - bild


# ------------------------------------------------------------------
# Kontrastspreizung (Histogram Stretching)
# ------------------------------------------------------------------

def kontrastspreizung(bild: np.ndarray, a: float, b: float,
                       c: float = 0.0, d: float = 1.0) -> np.ndarray:
    """Stueckweise lineare Funktion, die den Wertebereich [a,b] auf
    [c,d] spreizt (a < c erlaubt, d > b erlaubt). Werte unterhalb a
    werden auf c, Werte oberhalb b auf d abgebildet -- siehe
    imadjust(I,[a,b],[c,d]) aus der klassischen Bildverarbeitung.

        j = (c - d) / (a - b) * (i - a) + c   fuer a <= i <= b
    """
    gestreckt = (c - d) / (a - b) * (bild - a) + c
    ergebnis = np.where(bild < a, c, np.where(bild > b, d, gestreckt))
    return np.clip(ergebnis, 0.0, 1.0)


# ------------------------------------------------------------------
# Histogrammausgleich (Equalization)
# ------------------------------------------------------------------

def histogramm_ausgleich(bild_uint8: np.ndarray) -> np.ndarray:
    """Vollautomatischer Kontrastausgleich: jeder Grauwert i wird auf

        (n_0 + n_1 + ... + n_i) / n * (L - 1)

    abgebildet, wobei n_k die Anzahl der Pixel mit Grauwert k ist und n
    die Gesamtzahl aller Pixel -- das ist genau die (skalierte) kumulierte
    Verteilungsfunktion (CDF) des Histogramms. Das Ergebnis: ein
    moeglichst flaches Histogramm, ganz ohne dass man Parameter wie bei
    der Kontrastspreizung von Hand waehlen muesste."""
    L = 256
    histo = np.bincount(bild_uint8.ravel(), minlength=L).astype(np.float64)
    n = bild_uint8.size
    kumuliert = np.cumsum(histo) / n
    lut = np.clip(np.round(kumuliert * (L - 1)), 0, L - 1).astype(np.uint8)
    return lut[bild_uint8], lut


# ------------------------------------------------------------------
# Schwellenwertoperationen (Thresholding)
# ------------------------------------------------------------------

def schwellenwert_einzeln(bild: np.ndarray, T: float) -> np.ndarray:
    """Ein Pixel wird weiss (1), wenn sein Grauwert > T ist, sonst
    schwarz (0) -- macht aus einem Grauwertbild ein reines Binaerbild."""
    return (bild > T).astype(np.float64)


def schwellenwert_doppelt(bild: np.ndarray, T1: float, T2: float) -> np.ndarray:
    """Ein Pixel wird weiss (1), wenn sein Grauwert zwischen T1 und T2
    liegt, sonst schwarz (0) -- isoliert einen einzelnen Grauwertbereich,
    z.B. um nur mittelhelle Bildbereiche zu selektieren."""
    return ((bild >= T1) & (bild <= T2)).astype(np.float64)


# ------------------------------------------------------------------
# Otsu-Verfahren: automatische Schwellwertbestimmung
# ------------------------------------------------------------------

def otsu_schwellenwert(bild: np.ndarray, anzahl_bins: int = 256) -> float:
    """Bestimmt automatisch den optimalen Schwellenwert fuer die
    Binarisierung eines Grauwertbilds nach dem Verfahren von Otsu: Der
    Schwellenwert wird so gewaehlt, dass die Varianz ZWISCHEN
    Vordergrund- und Hintergrundklasse maximal wird (aequivalent dazu:
    die Varianz INNERHALB jeder der beiden Klassen minimal wird).

    Rueckgabe: der optimale Schwellenwert im selben Wertebereich wie
    das Eingabebild (z.B. [0,1] fuer ein normiertes Grauwertbild)."""
    histo, kanten = np.histogram(bild, bins=anzahl_bins, range=(bild.min(), bild.max()))
    p = histo.astype(np.float64) / histo.sum()
    grauwerte = (kanten[:-1] + kanten[1:]) / 2  # Bin-Mittelpunkte als repraesentativer Grauwert

    beste_varianz = -1.0
    bester_schwellenwert = grauwerte[0]

    for k in range(1, anzahl_bins):
        omega0 = p[:k].sum()   # Anteil der Pixel in der "dunklen" Klasse
        omega1 = p[k:].sum()   # Anteil der Pixel in der "hellen" Klasse
        if omega0 == 0 or omega1 == 0:
            continue

        mu0 = np.sum(p[:k] * grauwerte[:k]) / omega0
        mu1 = np.sum(p[k:] * grauwerte[k:]) / omega1

        # Varianz ZWISCHEN den Klassen: je weiter die beiden
        # Klassenmittelwerte auseinander liegen (gewichtet mit ihren
        # Anteilen), desto besser trennt dieser Schwellenwert
        varianz_zwischen = omega0 * omega1 * (mu0 - mu1) ** 2

        if varianz_zwischen > beste_varianz:
            beste_varianz = varianz_zwischen
            bester_schwellenwert = grauwerte[k]

    return bester_schwellenwert


def li_schwellenwert(bild: np.ndarray, iterationen: int = 20) -> float:
    """Li-Verfahren (Minimum Cross Entropy Thresholding): sucht den
    Schwellenwert, der den Informationsverlust beim Ersetzen jedes
    Pixels durch seinen Klassenmittelwert minimiert - anders als Otsu
    (Varianz-Kriterium) beruht das Kriterium hier auf der
    Kreuzentropie. Wird iterativ berechnet, bis der Schwellenwert
    konvergiert."""
    T = bild.mean()
    for _ in range(iterationen):
        dunkel = bild[bild <= T]
        hell = bild[bild > T]
        if len(dunkel) == 0 or len(hell) == 0:
            break
        mu_dunkel = dunkel.mean()
        mu_hell = hell.mean()
        if mu_dunkel <= 0 or mu_hell <= 0:
            break
        T_neu = (mu_hell - mu_dunkel) / (np.log(mu_hell) - np.log(mu_dunkel))
        if abs(T_neu - T) < 1e-6:
            T = T_neu
            break
        T = T_neu
    return T


def _lokaler_mittelwert_und_std(bild: np.ndarray, fenstergroesse: int):
    """Berechnet lokalen Mittelwert und lokale Standardabweichung in
    einem gleitenden Fenster - die gemeinsame Grundlage von Niblack
    und Sauvola. Nutzt denselben Faltungs-Trick wie Kapitel 10, nur
    mit einem gleichverteilten (Box-)Kern statt einem Gauss-Kern."""
    r = fenstergroesse // 2
    gepolstert = np.pad(bild.astype(np.float64), r, mode="edge")
    kern = np.ones((fenstergroesse, fenstergroesse)) / fenstergroesse ** 2

    def falten(b):
        ergebnis = np.zeros_like(bild, dtype=np.float64)
        for i in range(fenstergroesse):
            for j in range(fenstergroesse):
                ergebnis += kern[i, j] * gepolstert[i:i + bild.shape[0], j:j + bild.shape[1]]
        return ergebnis

    mittelwert = falten(gepolstert[r:-r, r:-r] if r > 0 else bild)
    quadratmittel = falten((gepolstert[r:-r, r:-r] if r > 0 else bild) ** 2)
    varianz = np.clip(quadratmittel - mittelwert ** 2, 0, None)
    return mittelwert, np.sqrt(varianz)


def niblack_schwellenwert(bild: np.ndarray, fenstergroesse: int = 15, k: float = -0.2) -> np.ndarray:
    """Niblack-Verfahren: lokal-adaptiver Schwellenwert
    T(x,y) = Mittelwert(x,y) + k * Standardabweichung(x,y). Reagiert
    auf lokalen Kontrast statt eines einzigen globalen Werts - wichtig
    bei ungleichmaessiger Beleuchtung (vgl. Hintergrundkorrektur in
    Kapitel 10). Negatives k (typisch -0.2) macht die Schwelle in
    kontrastreichen Regionen strenger."""
    mittelwert, std = _lokaler_mittelwert_und_std(bild, fenstergroesse)
    return mittelwert + k * std


def sauvola_schwellenwert(bild: np.ndarray, fenstergroesse: int = 15,
                           k: float = 0.5, R: float = 0.5) -> np.ndarray:
    """Sauvola-Verfahren: verfeinert Niblack fuer Textdokumente mit
    ungleichmaessigem Hintergrund (z.B. Scans, vergilbtes Papier).
    T(x,y) = Mittelwert(x,y) * (1 + k * (Standardabweichung(x,y)/R - 1)).
    R ist die erwartete maximale Standardabweichung des Bildes
    (bei einem auf [0,1] normierten Bild typisch R=0.5); dadurch
    bleibt die Schwelle in nahezu konstanten Regionen (Papierhintergrund)
    nah am lokalen Mittelwert, in kontrastreichen Regionen (Textkanten)
    sinkt sie ab."""
    mittelwert, std = _lokaler_mittelwert_und_std(bild, fenstergroesse)
    return mittelwert * (1 + k * (std / R - 1))


def multi_otsu_schwellenwert(bild: np.ndarray, anzahl_bins: int = 64):
    """Verallgemeinert Otsu auf drei Klassen (zwei Schwellenwerte
    T1 < T2): sucht die beiden Schwellen, die die Varianz ZWISCHEN
    allen drei Klassen maximieren. Nuetzlich, wenn ein Bild klar drei
    Helligkeitsgruppen enthaelt (z.B. Hintergrund/Schatten/Objekt)
    statt nur zwei."""
    histo, kanten = np.histogram(bild, bins=anzahl_bins, range=(bild.min(), bild.max()))
    p = histo.astype(np.float64) / histo.sum()
    grauwerte = (kanten[:-1] + kanten[1:]) / 2

    beste_varianz = -1.0
    beste_ts = (grauwerte[anzahl_bins // 3], grauwerte[2 * anzahl_bins // 3])

    for k1 in range(1, anzahl_bins - 1):
        omega0 = p[:k1].sum()
        if omega0 == 0:
            continue
        mu0 = np.sum(p[:k1] * grauwerte[:k1]) / omega0
        for k2 in range(k1 + 1, anzahl_bins):
            omega1 = p[k1:k2].sum()
            omega2 = p[k2:].sum()
            if omega1 == 0 or omega2 == 0:
                continue
            mu1 = np.sum(p[k1:k2] * grauwerte[k1:k2]) / omega1
            mu2 = np.sum(p[k2:] * grauwerte[k2:]) / omega2

            varianz_zwischen = (omega0 * mu0 ** 2 + omega1 * mu1 ** 2 + omega2 * mu2 ** 2)
            if varianz_zwischen > beste_varianz:
                beste_varianz = varianz_zwischen
                beste_ts = (grauwerte[k1], grauwerte[k2])

    return beste_ts


# ------------------------------------------------------------------
# Bereichsoperationen mit Werterhalt (stueckweise stetige
# Transformationen, im Gegensatz zu obigen Schwellenwertoperationen
# wird hier NICHT binarisiert -- der Grauwert bleibt teilweise erhalten)
# ------------------------------------------------------------------

def bereich_ausblenden(bild: np.ndarray, m: float, M: float) -> np.ndarray:
    """Alle Pixel mit Grauwert in [m, M] werden auf 1 (weiss) gesetzt,
    alle anderen behalten ihren urspruenglichen Grauwert -- z.B. um
    einen bestimmten Helligkeitsbereich bewusst "auszubrennen"."""
    return np.where((bild >= m) & (bild <= M), 1.0, bild)


def bereich_isolieren(bild: np.ndarray, m: float, M: float) -> np.ndarray:
    """Die Umkehrung von bereich_ausblenden: nur Pixel mit Grauwert in
    [m, M] behalten ihren urspruenglichen Wert, alle anderen werden auf
    0 (schwarz) gesetzt -- isoliert gezielt einen mittleren
    Grauwertbereich, ohne das Ergebnis zu binarisieren."""
    return np.where((bild >= m) & (bild <= M), bild, 0.0)


# ------------------------------------------------------------------
# Logische Verknuepfung von Binaermasken (AND / OR / XOR / NOT)
# ------------------------------------------------------------------

def maske_und(maske_a: np.ndarray, maske_b: np.ndarray) -> np.ndarray:
    """UND-Verknuepfung zweier Binaermasken: ein Pixel wird nur dann
    weiss (1), wenn es in BEIDEN Masken weiss ist -- die Schnittmenge
    zweier Segmentierungen."""
    return np.logical_and(maske_a, maske_b).astype(np.float64)


def maske_oder(maske_a: np.ndarray, maske_b: np.ndarray) -> np.ndarray:
    """ODER-Verknuepfung zweier Binaermasken: ein Pixel wird weiss,
    wenn es in MINDESTENS EINER der beiden Masken weiss ist -- die
    Vereinigungsmenge zweier Segmentierungen."""
    return np.logical_or(maske_a, maske_b).astype(np.float64)


def maske_xor(maske_a: np.ndarray, maske_b: np.ndarray) -> np.ndarray:
    """Exklusiv-ODER zweier Binaermasken: ein Pixel wird weiss, wenn es
    in GENAU EINER der beiden Masken weiss ist -- zeigt also exakt die
    Unterschiede zwischen zwei Segmentierungen (dort, wo sie sich NICHT
    einig sind)."""
    return np.logical_xor(maske_a, maske_b).astype(np.float64)


def maske_nicht(maske: np.ndarray) -> np.ndarray:
    """Negiert eine Binaermaske (entspricht dem Komplement 1-x, hier
    aber als eigene, sprechende Funktion fuer binaere 0/1-Masken)."""
    return np.logical_not(maske).astype(np.float64)


def demo():
    bild = testbild_grau(256)

    # --- Diagramm: die Kennlinien der arithmetischen Punktoperationen ---
    x = np.linspace(0, 1, 200)
    fig0, achsen0 = plt.subplots(1, 3, figsize=(9.5, 3.2))

    achsen0[0].plot(x, np.clip(x + 0.25, 0, 1), label="+0.25 (heller)")
    achsen0[0].plot(x, np.clip(x - 0.25, 0, 1), label="-0.25 (dunkler)")
    achsen0[0].set_title("Addition / Subtraktion", fontsize=9)

    achsen0[1].plot(x, np.clip(x * 1.6, 0, 1), label="x1.6 (mehr Kontrast)")
    achsen0[1].plot(x, np.clip(x * 0.6, 0, 1), label="x0.6 (weniger Kontrast)")
    achsen0[1].set_title("Multiplikation / Division", fontsize=9)

    achsen0[2].plot(x, 1.0 - x, color="darkred", label="1 - x")
    achsen0[2].set_title("Komplement (Negativ)", fontsize=9)

    for a in achsen0:
        a.plot([0, 1], [0, 1], "k:", linewidth=0.8, label="unveraendert (y=x)")
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        a.set_xlabel("alter Wert")
        a.legend(fontsize=6, loc="best")
    achsen0[0].set_ylabel("neuer Wert")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel05_funktionen.png"), dpi=120)

    # --- Arithmetische Punktoperationen auf dem Testbild ---
    varianten = {
        "Original": bild,
        "+0.25 (heller)": helligkeit_addieren(bild, 0.25),
        "-0.25 (dunkler)": helligkeit_addieren(bild, -0.25),
        "x1.6 (Kontrast+)": kontrast_multiplizieren(bild, 1.6),
        "x0.6 (Kontrast-)": kontrast_multiplizieren(bild, 0.6),
        "Komplement": komplement(bild),
    }
    fig1, achsen1 = plt.subplots(1, 6, figsize=(14, 2.6))
    for ax, (titel, b) in zip(achsen1, varianten.items()):
        ax.imshow(b, cmap="gray", vmin=0, vmax=1)
        ax.set_title(titel, fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel05_arithmetik.png"), dpi=120)

    # --- Kontrastspreizung ---
    bild_flau = 0.25 + 0.4 * bild  # kuenstlich kontrastarm machen
    gestreckt = kontrastspreizung(bild_flau, a=0.25, b=0.65, c=0.0, d=1.0)

    fig2, achsen2 = plt.subplots(2, 2, figsize=(7.5, 6))
    achsen2[0, 0].imshow(bild_flau, cmap="gray", vmin=0, vmax=1)
    achsen2[0, 0].set_title("Kontrastarmes Bild")
    achsen2[0, 0].axis("off")
    achsen2[0, 1].imshow(gestreckt, cmap="gray", vmin=0, vmax=1)
    achsen2[0, 1].set_title("Nach Kontrastspreizung [0.25,0.65]->[0,1]")
    achsen2[0, 1].axis("off")
    achsen2[1, 0].hist(bild_flau.ravel(), bins=64, range=(0, 1), color="steelblue")
    achsen2[1, 0].set_title("Histogramm vorher", fontsize=9)
    achsen2[1, 1].hist(gestreckt.ravel(), bins=64, range=(0, 1), color="steelblue")
    achsen2[1, 1].set_title("Histogramm nachher", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel05_kontrastspreizung.png"), dpi=120)

    # --- Histogrammausgleich ---
    bild_uint8 = zu_uint8(bild_flau)
    ausgeglichen_uint8, lut = histogramm_ausgleich(bild_uint8)
    ausgeglichen = zu_double(ausgeglichen_uint8)

    fig3, achsen3 = plt.subplots(2, 2, figsize=(7.5, 6))
    achsen3[0, 0].imshow(bild_flau, cmap="gray", vmin=0, vmax=1)
    achsen3[0, 0].set_title("Original (kontrastarm)")
    achsen3[0, 0].axis("off")
    achsen3[0, 1].imshow(ausgeglichen, cmap="gray", vmin=0, vmax=1)
    achsen3[0, 1].set_title("Nach Histogrammausgleich")
    achsen3[0, 1].axis("off")
    achsen3[1, 0].hist(bild_uint8.ravel(), bins=64, range=(0, 255), color="steelblue")
    achsen3[1, 0].set_title("Histogramm vorher", fontsize=9)
    achsen3[1, 1].hist(ausgeglichen_uint8.ravel(), bins=64, range=(0, 255), color="steelblue")
    achsen3[1, 1].set_title("Histogramm nachher (flacher)", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel05_equalization.png"), dpi=120)

    # --- Schwellenwertoperationen ---
    T = 0.5
    maske = schwellenwert_einzeln(bild, T)
    maskiert = bild * maske  # Ulm-Vorlage: dunkle Bereiche auf 0 reduzieren
    doppelt = schwellenwert_doppelt(bild, 0.35, 0.65)

    fig4, achsen4 = plt.subplots(1, 4, figsize=(11, 3))
    achsen4[0].imshow(bild, cmap="gray", vmin=0, vmax=1)
    achsen4[0].set_title("Original")
    achsen4[1].imshow(maske, cmap="gray", vmin=0, vmax=1)
    achsen4[1].set_title(f"Einzel-Schwelle T={T}\n(Maske)")
    achsen4[2].imshow(maskiert, cmap="gray", vmin=0, vmax=1)
    achsen4[2].set_title("Bild * Maske\n(dunkle Bereiche -> 0)")
    achsen4[3].imshow(doppelt, cmap="gray", vmin=0, vmax=1)
    achsen4[3].set_title("Doppel-Schwelle\n[0.35, 0.65]")
    for a in achsen4:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel05_schwellenwert.png"), dpi=120)

    weiss_anteil = maske.mean()
    print(f"Anteil weisser Pixel bei T={T}: {weiss_anteil:.3f}")
    print(f"Anteil weisser Pixel bei Doppelschwelle [0.35,0.65]: {doppelt.mean():.3f}")

    # --- Otsu: automatische Schwellwertbestimmung ---
    otsu_T = otsu_schwellenwert(bild)
    maske_otsu = schwellenwert_einzeln(bild, otsu_T)
    print(f"\nOtsu-Schwellenwert (automatisch bestimmt): {otsu_T:.4f}")
    print(f"Anteil weisser Pixel bei Otsu-Schwelle: {maske_otsu.mean():.3f}")

    fig_otsu, achsen_otsu = plt.subplots(1, 3, figsize=(9, 3.2))
    achsen_otsu[0].imshow(bild, cmap="gray", vmin=0, vmax=1)
    achsen_otsu[0].set_title("Original")
    achsen_otsu[1].hist(bild.ravel(), bins=256, color="steelblue")
    achsen_otsu[1].axvline(otsu_T, color="red", linewidth=1.5)
    achsen_otsu[1].set_title(f"Histogramm mit\nOtsu-Schwelle ({otsu_T:.3f})", fontsize=9)
    achsen_otsu[1].set_xlabel("Grauwert")
    achsen_otsu[2].imshow(maske_otsu, cmap="gray", vmin=0, vmax=1)
    achsen_otsu[2].set_title("Binarisiert mit\nOtsu-Schwelle", fontsize=9)
    achsen_otsu[0].axis("off")
    achsen_otsu[2].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel05_otsu.png"), dpi=120)

    # --- Bereichsoperationen mit Werterhalt ---
    m, M = 0.35, 0.65
    ausgeblendet = bereich_ausblenden(bild, m, M)
    isoliert = bereich_isolieren(bild, m, M)

    fig5, achsen5 = plt.subplots(1, 3, figsize=(9, 3.2))
    achsen5[0].imshow(bild, cmap="gray", vmin=0, vmax=1)
    achsen5[0].set_title("Original")
    achsen5[1].imshow(ausgeblendet, cmap="gray", vmin=0, vmax=1)
    achsen5[1].set_title(f"Bereich [{m},{M}]\nauf Weiss gesetzt")
    achsen5[2].imshow(isoliert, cmap="gray", vmin=0, vmax=1)
    achsen5[2].set_title(f"Nur Bereich [{m},{M}]\nbleibt erhalten")
    for a in achsen5:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel05_bereichsoperationen.png"), dpi=120)

    # --- Logische Verknuepfung zweier Binaermasken ---
    maske_a = schwellenwert_doppelt(bild, 0.30, 0.65)   # z.B. "Objekt A"
    maske_b = schwellenwert_doppelt(bild, 0.50, 0.80)   # z.B. "Objekt B" (ueberlappend)

    und = maske_und(maske_a, maske_b)
    oder = maske_oder(maske_a, maske_b)
    xor = maske_xor(maske_a, maske_b)

    fig6, achsen6 = plt.subplots(1, 5, figsize=(13, 2.8))
    for a, b, titel in zip(
        achsen6,
        [maske_a, maske_b, und, oder, xor],
        ["Maske A\n[0.30,0.65]", "Maske B\n[0.50,0.80]", "A UND B", "A ODER B", "A XOR B"],
    ):
        a.imshow(b, cmap="gray", vmin=0, vmax=1)
        a.set_title(titel, fontsize=8)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel05_logische_masken.png"), dpi=120)

    # --- Weitere Schwellwertverfahren: Li, Niblack, Sauvola, Multi-Otsu ---
    T_li = li_schwellenwert(bild)
    T_niblack = niblack_schwellenwert(bild, fenstergroesse=15, k=-0.2)
    T_sauvola = sauvola_schwellenwert(bild, fenstergroesse=15, k=0.5, R=0.5)
    T1_multi, T2_multi = multi_otsu_schwellenwert(bild)

    binaer_li = (bild > T_li).astype(float)
    binaer_niblack = (bild > T_niblack).astype(float)
    binaer_sauvola = (bild > T_sauvola).astype(float)
    klassen_multi = np.digitize(bild, [T1_multi, T2_multi]).astype(float) / 2

    print(f"Li-Schwellenwert: {T_li:.3f}")
    print(f"Multi-Otsu-Schwellenwerte: {T1_multi:.3f}, {T2_multi:.3f}")

    fig7, achsen7 = plt.subplots(1, 5, figsize=(14, 3.2))
    for a, b, titel in zip(
        achsen7,
        [bild, binaer_li, binaer_niblack, binaer_sauvola, klassen_multi],
        ["Original", f"Li\n(T={T_li:.2f})", "Niblack\n(lokal)", "Sauvola\n(lokal)", "Multi-Otsu\n(3 Klassen)"],
    ):
        a.imshow(b, cmap="gray")
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel05_weitere_schwellwerte.png"), dpi=120)

    print("Kapitel 5 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
