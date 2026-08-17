"""
Kapitel 10 - Faltung und Filterung im Ortsbereich
===================================================
Die diskrete 2D-Faltung ist die Grundoperation praktisch aller
Ortsbereichsfilter: Weichzeichnen, Kantenerkennung, Schaerfen. Ein
kleines Filterfenster (der "Kern"/"Kernel") wird ueber jeden Pixel der
Bildmatrix geschoben; das Ergebnis ist die gewichtete Summe der
Nachbarschaft.

Formel fuer ein Bild I und einen Kern H der Groesse (2a+1) x (2b+1):

    out[z, s] = sum_{i=-a..a} sum_{j=-b..b} I[z-i, s-j] * H[i+a, j+b]

Dieses Kapitel implementiert die Faltung bewusst als einfache
verschachtelte Schleife (nachvollziehbar, wenn auch langsam) und
verwendet sie fuer drei klassische Filter: Mittelwertfilter (Rauschen
reduzieren), Gauss-Filter (weicheres Weichzeichnen) und einen
Sobel-Kantenfilter.
"""
import sys
import os
import math
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def falte_1d_zeilen(bild: np.ndarray, kern_1d: np.ndarray) -> np.ndarray:
    """Faltet nur entlang der Zeilen (horizontal) mit einem 1D-Kernel."""
    a = len(kern_1d) // 2
    gepolstert = np.pad(bild, ((0, 0), (a, a)), mode="constant")
    Z, S = bild.shape
    ergebnis = np.zeros_like(bild, dtype=np.float64)
    for s in range(S):
        ausschnitt = gepolstert[:, s:s + len(kern_1d)]
        ergebnis[:, s] = ausschnitt @ kern_1d[::-1]
    return ergebnis


def falte_1d_spalten(bild: np.ndarray, kern_1d: np.ndarray) -> np.ndarray:
    """Faltet nur entlang der Spalten (vertikal) mit einem 1D-Kernel."""
    return falte_1d_zeilen(bild.T, kern_1d).T


def falte_separierbar(bild: np.ndarray, kern_zeile: np.ndarray, kern_spalte: np.ndarray) -> np.ndarray:
    """Fuehrt eine 2D-Faltung als zwei nacheinander ausgefuehrte
    1D-Faltungen aus -- moeglich immer dann, wenn sich der 2D-Kernel
    als aeusseres Produkt kern_spalte x kern_zeile schreiben laesst
    (eine sogenannte separierbare Filtermaske). Bei einem NxN-Kernel
    braucht man dafuer nur noch 2*N statt N*N Multiplikationen pro
    Pixel -- bei einem 5x5-Kernel also 10 statt 25."""
    zwischenergebnis = falte_1d_zeilen(bild, kern_zeile)
    return falte_1d_spalten(zwischenergebnis, kern_spalte)


def falte_2d(bild: np.ndarray, kern: np.ndarray) -> np.ndarray:
    """Diskrete 2D-Faltung mit Nullrand (zero padding), Ausgabegroesse
    entspricht der Eingabegroesse ("same"-Modus). Der Kern wird vor der
    Faltung um 180 Grad gedreht (mathematische Definition der Faltung,
    im Unterschied zur reinen Kreuzkorrelation)."""
    kern_gedreht = kern[::-1, ::-1]
    kh, kw = kern.shape
    pad_h, pad_w = kh // 2, kw // 2

    gepolstert = np.pad(bild, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant")
    out = np.zeros_like(bild, dtype=np.float64)

    Z, S = bild.shape
    for z in range(Z):
        for s in range(S):
            ausschnitt = gepolstert[z:z + kh, s:s + kw]
            out[z, s] = np.sum(ausschnitt * kern_gedreht)
    return out


def mittelwertfilter(groesse: int = 3) -> np.ndarray:
    """Erzeugt einen Mittelwert-Kern der Groesse groesse x groesse
    (alle Gewichte gleich, Summe = 1) -- glaettet Rauschen, verwischt
    aber auch Kanten."""
    return np.ones((groesse, groesse)) / (groesse * groesse)


def gauss_kern(groesse: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Erzeugt einen diskreten Gauss-Kern -- staerkeres Gewicht auf dem
    Zentrum, sanft abfallend nach aussen. Glaettet Rauschen bei
    besserem Kantenerhalt als der einfache Mittelwertfilter."""
    a = groesse // 2
    y, x = np.mgrid[-a:a + 1, -a:a + 1]
    kern = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return kern / kern.sum()


def gauss_kern_binomial(ordnung: int = 1) -> np.ndarray:
    """Diskrete Approximation eines Gauss-Kerns rein aus
    Binomialkoeffizienten -- ganz ohne Exponentialfunktion, wie sie
    gauss_kern() verwendet. Die Idee: Die Zeile 'ordnung' des
    Pascal'schen Dreiecks (dieselben Binomialkoeffizienten, die schon
    in Kapitel 4 bei der Varianz-Herleitung ueber den binomischen
    Lehrsatz auftauchten) ergibt, mit sich selbst als aeusseres Produkt
    verknuepft, einen kleinen, symmetrischen Gauss-aehnlichen Kern.

    ordnung=1 liefert den klassischen 3x3-Kern [1 2 1; 2 4 2; 1 2 1]/16,
    wie er als einfacher Weichzeichner verbreitet ist."""
    # Binomialkoeffizienten der Zeile (ordnung*2) des Pascal'schen
    # Dreiecks, z.B. ordnung=1 -> [1, 2, 1] (Zeile 2: (a+b)^2)
    zeile = np.array([math.comb(2 * ordnung, k) for k in range(2 * ordnung + 1)],
                      dtype=np.float64)
    kern = np.outer(zeile, zeile)
    return kern / kern.sum()


def sobel_kanten(bild: np.ndarray) -> np.ndarray:
    """Sobel-Kantenfilter: kombiniert horizontale und vertikale
    Ableitungskerne zu einem Kantenstaerke-Bild (Gradientenbetrag)."""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

    gx = falte_2d(bild, sobel_x)
    gy = falte_2d(bild, sobel_y)
    betrag = np.sqrt(gx ** 2 + gy ** 2)
    return betrag / (betrag.max() + 1e-12)


def hintergrund_entfernen(bild: np.ndarray, groesse: int = 15, sigma: float = 8.0) -> np.ndarray:
    """Entfernt einen langsam veraenderlichen Hintergrund (z.B. einen
    Beleuchtungsgradienten) durch Subtraktion einer stark
    weichgezeichneten Version des Bildes vom Original: Ein grosser
    Gauss-Kern erfasst nur die groben, langsamen Helligkeitsschwankungen
    -- zieht man diese ab, bleiben nur noch die feinen, eigentlich
    interessanten Strukturen uebrig. Das Ergebnis wird anschliessend
    wieder auf [0,1] normiert."""
    grober_hintergrund = falte_2d(bild, gauss_kern(groesse, sigma))
    ergebnis = bild - grober_hintergrund
    ergebnis = ergebnis - ergebnis.min()
    if ergebnis.max() > 0:
        ergebnis = ergebnis / ergebnis.max()
    return ergebnis, grober_hintergrund


def laplace_kern() -> np.ndarray:
    """Der klassische 3x3-Laplace-Kernel: die Summe der zweiten
    Ableitung in x- und y-Richtung. Im Gegensatz zu Sobel/Prewitt ist
    der Laplace-Filter richtungsunabhaengig (isotrop) -- er reagiert
    auf Kanten in JEDER Richtung gleich stark, nicht nur horizontal
    oder vertikal."""
    return np.array([
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0],
    ], dtype=np.float64)


def bild_schaerfen(bild: np.ndarray, beta: float = 1.0) -> np.ndarray:
    """Bildschaerfung mit dem Laplace-Filter: I_scharf = I + beta*Laplace(I).
    An Kanten (wo der Laplace-Wert stark von 0 abweicht) wird der
    Kontrast dadurch verstaerkt, in gleichmaessigen Flaechen (Laplace
    nahe 0) aendert sich praktisch nichts. beta steuert die Staerke."""
    kanten = falte_2d(bild, laplace_kern())
    geschaerft = bild + beta * kanten
    return np.clip(geschaerft, 0.0, 1.0)


def unsharp_masking(bild: np.ndarray, groesse: int = 5, sigma: float = 1.5,
                     betrag: float = 1.5) -> np.ndarray:
    """Unsharp Masking, das klassische Schaerfungsverfahren aus der
    analogen Fotografie (dort ueberlagerte man ein unscharfes Negativ
    mit dem Original): Man zieht eine weichgezeichnete ("unscharfe")
    Version des Bildes vom Original ab, um eine Maske der hochfrequenten
    Details zu erhalten, und addiert diese Maske verstaerkt zurueck:

        Ergebnis = Original + betrag * (Original - Weichgezeichnet)

    Anders als der reine Laplace-Filter (der nur die zweite Ableitung
    addiert) laesst sich hier ueber sigma zusaetzlich steuern, WELCHE
    Detailgroessen verstaerkt werden - ein groesseres sigma verstaerkt
    auch groessere Strukturen, nicht nur einzelne Pixel-Kanten."""
    weichgezeichnet = falte_2d(bild, gauss_kern(groesse, sigma))
    maske = bild - weichgezeichnet
    return np.clip(bild + betrag * maske, 0.0, 1.0)


def roberts_kanten(bild: np.ndarray) -> np.ndarray:
    """Roberts-Cross-Operator: der historisch aelteste Kantenoperator
    (Roberts, 1963), nutzt zwei winzige 2x2-Kerne entlang der
    Diagonalen statt 3x3-Nachbarschaften wie Sobel/Prewitt. Dadurch
    extrem schnell zu berechnen, aber auch deutlich rauschempfindlicher,
    da nur zwei benachbarte Pixel je Richtung einfliessen."""
    gx = np.array([[1, 0], [0, -1]], dtype=np.float64)
    gy = np.array([[0, 1], [-1, 0]], dtype=np.float64)
    ix = falte_2d(bild, gx)
    iy = falte_2d(bild, gy)
    betrag = np.sqrt(ix ** 2 + iy ** 2)
    return betrag / (betrag.max() + 1e-12)


def scharr_kanten(bild: np.ndarray) -> np.ndarray:
    """Scharr-Operator: wie Sobel ein 3x3-Gradientenkern, aber mit
    Gewichten, die speziell so optimiert sind, dass die Rotationssymmetrie
    des Gradienten (Genauigkeit der geschaetzten Kantenrichtung, nicht
    nur der Staerke) deutlich besser ist als bei Sobel - besonders
    relevant, wenn man die Gradientenrichtung selbst weiterverarbeitet
    (z.B. fuer den Kompass-Gradienten in Kapitel 26)."""
    scharr_x = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=np.float64)
    scharr_y = np.array([[-3, -10, -3], [0, 0, 0], [3, 10, 3]], dtype=np.float64)
    gx = falte_2d(bild, scharr_x)
    gy = falte_2d(bild, scharr_y)
    betrag = np.sqrt(gx ** 2 + gy ** 2)
    return betrag / (betrag.max() + 1e-12)


def farid_kanten(bild: np.ndarray) -> np.ndarray:
    """Farid-Simoncelli-Operator: ein 5x5-Ableitungskern, dessen
    Koeffizienten (anders als bei Sobel/Scharr von Hand geraten)
    numerisch optimiert wurden, um Ableitung und Interpolation
    moeglichst genau gleichzeitig zu approximieren. Wir verwenden die
    veroeffentlichten 5-Tap-Koeffizienten von Farid und Simoncelli (2004)."""
    # 5-Tap Praefilter (Tiefpass) und Ableitungsfilter, separierbar
    p = np.array([0.037659, 0.249153, 0.426375, 0.249153, 0.037659])
    d = np.array([0.109604, 0.276691, 0.0, -0.276691, -0.109604])

    gx = falte_separierbar(bild, kern_zeile=d, kern_spalte=p)
    gy = falte_separierbar(bild, kern_zeile=p, kern_spalte=d)
    betrag = np.sqrt(gx ** 2 + gy ** 2)
    return betrag / (betrag.max() + 1e-12)


def gabor_kern(groesse: int = 15, sigma: float = 3.0, theta: float = 0.0,
               wellenlaenge: float = 8.0, gamma: float = 0.5) -> np.ndarray:
    """Gabor-Filter: eine Gauss-Einhuellende multipliziert mit einer
    Kosinus-Schwingung fester Orientierung theta und Wellenlaenge -
    reagiert stark auf Kanten/Texturen genau dieser Orientierung und
    Feinheit, aehnlich den orientierungsselektiven Zellen im
    menschlichen visuellen Kortex. Ein Satz von Gabor-Filtern bei
    verschiedenen Orientierungen und Skalen ist eine klassische
    Grundlage der Texturanalyse (vgl. Kapitel 37)."""
    r = groesse // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)

    einhuellende = np.exp(-(x_theta ** 2 + gamma ** 2 * y_theta ** 2) / (2 * sigma ** 2))
    schwingung = np.cos(2 * np.pi * x_theta / wellenlaenge)
    return einhuellende * schwingung


def demo():
    bild = testbild_grau(128)  # kleinere Groesse, da die Schleifenfaltung sonst langsam ist

    geglaettet_mittel = falte_2d(bild, mittelwertfilter(5))
    geglaettet_gauss = falte_2d(bild, gauss_kern(5, sigma=1.2))
    kanten = sobel_kanten(bild)

    fig, achsen = plt.subplots(1, 4, figsize=(12, 3))
    for a, b, titel in zip(
        achsen,
        [bild, geglaettet_mittel, geglaettet_gauss, kanten],
        ["Original", "Mittelwertfilter 5x5", "Gauss-Filter", "Sobel-Kanten"],
    ):
        a.imshow(b, cmap="gray")
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel10_ausgabe.png"), dpi=120)

    # --- Binomial-Gauss-Kern (Pascal'sches Dreieck) vs. kontinuierlicher Gauss-Kern ---
    kern_binomial = gauss_kern_binomial(ordnung=1)
    kern_kontinuierlich = gauss_kern(3, sigma=1.0)
    print("Binomial-Gauss-Kern (3x3):\n", kern_binomial * 16, "/ 16")
    print("Summe Binomial-Kern:", kern_binomial.sum())

    geglaettet_binomial = falte_2d(bild, kern_binomial)

    fig2, achsen2 = plt.subplots(1, 3, figsize=(9, 3))
    achsen2[0].imshow(bild, cmap="gray")
    achsen2[0].set_title("Original", fontsize=9)
    achsen2[1].imshow(geglaettet_binomial, cmap="gray")
    achsen2[1].set_title("Binomial-Gauss-Kern\n[1 2 1; 2 4 2; 1 2 1]/16", fontsize=9)
    bild_kern = achsen2[2].imshow(kern_binomial, cmap="viridis")
    achsen2[2].set_title("Der Kern selbst\n(als Bild)", fontsize=9)
    for i in range(3):
        for j in range(3):
            achsen2[2].text(j, i, f"{kern_binomial[i, j]:.3f}", ha="center", va="center",
                             color="white", fontsize=8)
    for a in achsen2[:2]:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel10_binomial.png"), dpi=120)

    # --- Hintergrundkorrektur: Beleuchtungsgradienten entfernen ---
    gradient = np.tile(np.linspace(0.0, 0.4, bild.shape[1]), (bild.shape[0], 1))
    bild_mit_gradient = np.clip(0.6 * bild + gradient, 0.0, 1.0)

    korrigiert, hintergrund_geschaetzt = hintergrund_entfernen(bild_mit_gradient, groesse=15, sigma=8.0)

    fig3, achsen3 = plt.subplots(1, 3, figsize=(9, 3))
    for a, b, titel in zip(
        achsen3,
        [bild_mit_gradient, hintergrund_geschaetzt, korrigiert],
        ["Mit Beleuchtungsgradient", "Geschätzter Hintergrund\n(stark geglättet)", "Nach Hintergrundkorrektur"],
    ):
        a.imshow(b, cmap="gray")
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel10_hintergrundkorrektur.png"), dpi=120)

    # --- Separierbare Faltung: Gleichheit mit 2D-Faltung nachweisen ---
    kern_1d = np.array([1.0, 2.0, 1.0]) / 4.0
    kern_2d_gauss3 = np.outer(kern_1d, kern_1d)

    ergebnis_2d = falte_2d(bild, kern_2d_gauss3)
    ergebnis_separiert = falte_separierbar(bild, kern_1d, kern_1d)
    max_abweichung = np.abs(ergebnis_2d - ergebnis_separiert).max()
    print(f"Max. Abweichung 2D- vs. separierte Faltung: {max_abweichung:.2e} (sollte ~0 sein)")

    # --- Laplace-Filter: Kantendetektion und Schaerfung ---
    laplace_kanten = falte_2d(bild, laplace_kern())
    geschaerft_leicht = bild_schaerfen(bild, beta=1.0)
    geschaerft_stark = bild_schaerfen(bild, beta=3.0)

    fig4, achsen4 = plt.subplots(1, 4, figsize=(12, 3))
    for a, b, titel in zip(
        achsen4,
        [bild, laplace_kanten, geschaerft_leicht, geschaerft_stark],
        ["Original", "Laplace-Kanten", "Geschärft (β=1.0)", "Geschärft (β=3.0)"],
    ):
        a.imshow(b, cmap="gray")
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel10_laplace.png"), dpi=120)

    # --- Unsharp Masking ---
    unsharp = unsharp_masking(bild, groesse=5, sigma=1.5, betrag=1.5)
    fig5, achsen5 = plt.subplots(1, 2, figsize=(7, 3.5))
    achsen5[0].imshow(bild, cmap="gray")
    achsen5[0].set_title("Original")
    achsen5[1].imshow(unsharp, cmap="gray")
    achsen5[1].set_title("Unsharp Masking")
    for a in achsen5:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel10_unsharp.png"), dpi=120)

    # --- Weitere Kantenoperatoren: Roberts, Scharr, Farid ---
    roberts = roberts_kanten(bild)
    scharr = scharr_kanten(bild)
    farid = farid_kanten(bild)
    sobel = sobel_kanten(bild)

    fig6, achsen6 = plt.subplots(1, 4, figsize=(12, 3.2))
    for a, b, titel in zip(achsen6, [sobel, roberts, scharr, farid],
                            ["Sobel (Referenz)", "Roberts-Cross", "Scharr", "Farid-Simoncelli"]):
        a.imshow(b, cmap="gray")
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel10_weitere_kantenoperatoren.png"), dpi=120)

    # --- Gabor-Filter bei vier Orientierungen ---
    orientierungen = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    fig7, achsen7 = plt.subplots(1, 4, figsize=(12, 3.2))
    for a, theta in zip(achsen7, orientierungen):
        kern = gabor_kern(groesse=25, sigma=4.0, theta=theta, wellenlaenge=10.0)
        antwort = falte_2d(bild, kern)
        a.imshow(antwort, cmap="gray")
        a.set_title(f"Gabor θ={np.degrees(theta):.0f}°", fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel10_gabor.png"), dpi=120)

    print("Kapitel 10 Demo abgeschlossen, Grafik gespeichert.")


if __name__ == "__main__":
    demo()
