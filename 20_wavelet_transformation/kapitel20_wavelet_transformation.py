"""
Kapitel 20 - Wavelet-Transformation
=====================================
Waehrend die Fourier-Transformation (Kapitel 13) ein Bild komplett in
Frequenzanteile zerlegt, aber jede Ortsinformation verliert, kombiniert
die Wavelet-Transformation beides: sie zerlegt ein Bild gleichzeitig
nach Frequenz UND Position. Das Ergebnis eines Transformationsschritts
sind vier gleich grosse Teilbilder (Teilbaender):

    LL (oben links)   = grob geglaettetes Bild (Approximation)
    HL (oben rechts)  = horizontale Details (vertikale Kanten)
    LH (unten links)  = vertikale Details (horizontale Kanten)
    HH (unten rechts) = diagonale Details

Wendet man denselben Schritt wiederholt nur auf den LL-Teil an, entsteht
eine Bildpyramide mit abnehmender Aufloesung -- das Grundprinzip
moderner Bild-/Videokompression (z. B. JPEG2000).

Als einfachste Wavelet-Basis verwenden wir die Haar-Wavelet-Transformation
(Mittelwert/Differenz benachbarter Pixelpaare), umgesetzt getrennt fuer
Zeilen und Spalten (separierbare 2D-Transformation).
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def haar_1d(vektor: np.ndarray):
    """Ein Schritt Haar-Wavelet auf einem 1D-Vektor gerader Laenge:
    Mittelwert und Differenz je benachbartem Elementpaar."""
    gerade = vektor[0::2]
    ungerade = vektor[1::2]
    mittelwert = (gerade + ungerade) / 2.0
    differenz = (gerade - ungerade) / 2.0
    return mittelwert, differenz


def haar_1d_invers(mittelwert: np.ndarray, differenz: np.ndarray) -> np.ndarray:
    """Kehrt haar_1d() exakt um."""
    gerade = mittelwert + differenz
    ungerade = mittelwert - differenz
    out = np.empty(2 * len(mittelwert))
    out[0::2] = gerade
    out[1::2] = ungerade
    return out


def wavelet_schritt(bild: np.ndarray) -> np.ndarray:
    """Ein Schritt der 2D-Haar-Wavelet-Transformation: zuerst alle
    Zeilen transformieren (Mittelwertspalten links, Differenzspalten
    rechts), danach dasselbe auf die Spalten anwenden. Ergebnis: vier
    Quadranten LL/HL/LH/HH derselben Gesamtgroesse wie das Eingabebild."""
    Z, S = bild.shape
    zwischenschritt = np.zeros_like(bild, dtype=np.float64)

    # Schritt 1: entlang jeder Zeile transformieren
    for z in range(Z):
        m, d = haar_1d(bild[z, :])
        zwischenschritt[z, :S // 2] = m
        zwischenschritt[z, S // 2:] = d

    out = np.zeros_like(bild, dtype=np.float64)
    # Schritt 2: entlang jeder Spalte transformieren
    for s in range(S):
        m, d = haar_1d(zwischenschritt[:, s])
        out[:Z // 2, s] = m
        out[Z // 2:, s] = d

    return out


def wavelet_schritt_invers(transformiert: np.ndarray) -> np.ndarray:
    """Kehrt wavelet_schritt() exakt um."""
    Z, S = transformiert.shape
    zwischenschritt = np.zeros_like(transformiert, dtype=np.float64)

    for s in range(S):
        m = transformiert[:Z // 2, s]
        d = transformiert[Z // 2:, s]
        zwischenschritt[:, s] = haar_1d_invers(m, d)

    out = np.zeros_like(transformiert, dtype=np.float64)
    for z in range(Z):
        m = zwischenschritt[z, :S // 2]
        d = zwischenschritt[z, S // 2:]
        out[z, :] = haar_1d_invers(m, d)

    return out


def wavelet_pyramide(bild: np.ndarray, stufen: int = None) -> np.ndarray:
    """Wendet wavelet_schritt() wiederholt auf den LL-Quadranten
    (oben links) an -- die Groesse des bearbeiteten Bereichs halbiert
    sich mit jeder Stufe. Ohne Angabe von 'stufen' wird so lange
    weitergemacht, bis der LL-Bereich kleiner als 2x2 waere."""
    Z, S = bild.shape
    out = bild.copy().astype(np.float64)
    z, s = Z, S
    stufe = 0
    while z >= 2 and s >= 2 and (stufen is None or stufe < stufen):
        out[:z, :s] = wavelet_schritt(out[:z, :s])
        z //= 2
        s //= 2
        stufe += 1
    return out


def wavelet_pyramide_invers(transformiert: np.ndarray, stufen: int) -> np.ndarray:
    """Kehrt wavelet_pyramide() fuer eine bekannte Stufenzahl exakt um."""
    Z, S = transformiert.shape
    out = transformiert.copy()

    groessen = []
    z, s = Z, S
    for _ in range(stufen):
        groessen.append((z, s))
        z //= 2
        s //= 2

    for z, s in reversed(groessen):
        out[:z, :s] = wavelet_schritt_invers(out[:z, :s])
    return out


# ------------------------------------------------------------------
# Klassische Gauß- und Laplace-Pyramide (Burt & Adelson, 1983)
# ------------------------------------------------------------------
# Historisch aelter als die Wavelet-Pyramide und nach einem anderen
# Prinzip aufgebaut: statt einer orthogonalen Filterbank (Haar) wird
# hier abwechselnd weichgezeichnet und dezimiert (Downsampling).

def _gauss_5tap() -> np.ndarray:
    """Der klassische 5-Tap-Binomialkern aus Burt & Adelson, separierbar."""
    kern_1d = np.array([1, 4, 6, 4, 1], dtype=np.float64) / 16
    return np.outer(kern_1d, kern_1d)


def _falten_2d(bild: np.ndarray, kern: np.ndarray) -> np.ndarray:
    kz, ks = kern.shape
    rz, rs = kz // 2, ks // 2
    gepolstert = np.pad(bild, ((rz, rz), (rs, rs)), mode="edge")
    ergebnis = np.zeros_like(bild, dtype=np.float64)
    for i in range(kz):
        for j in range(ks):
            ergebnis += kern[i, j] * gepolstert[i:i + bild.shape[0], j:j + bild.shape[1]]
    return ergebnis


def gauss_pyramide(bild: np.ndarray, stufen: int = 4) -> list:
    """Baut die klassische Gauss-Pyramide: jede Stufe entsteht aus der
    vorigen durch Weichzeichnen (5-Tap-Binomialkern) gefolgt von
    Dezimierung (jedes zweite Pixel wird uebernommen, vgl. Kapitel 7).
    Jede Stufe ist damit halb so gross wie die vorherige - anders als
    bei der Wavelet-Pyramide, wo NUR der LL-Quadrant weiter verkleinert
    wird, aber die vier Teilbaender selbst nicht verlustbehaftet
    unterabgetastet werden."""
    pyramide = [bild.astype(np.float64)]
    aktuell = bild.astype(np.float64)
    for _ in range(stufen - 1):
        geglaettet = _falten_2d(aktuell, _gauss_5tap())
        aktuell = geglaettet[::2, ::2]
        pyramide.append(aktuell)
    return pyramide


def laplace_pyramide(bild: np.ndarray, stufen: int = 4) -> list:
    """Baut die Laplace-Pyramide aus der Gauss-Pyramide: jede Stufe
    (bis auf die letzte) enthaelt die Differenz zwischen der
    Gauss-Ebene und einer wieder hochskalierten Version der naechst
    gröberen Gauss-Ebene - also genau die Details, die beim
    Downsampling verloren gehen. Aus der Laplace-Pyramide laesst sich
    das Originalbild verlustfrei rekonstruieren, indem man von der
    groebsten Ebene beginnend jede Differenzebene wieder addiert."""
    gauss = gauss_pyramide(bild, stufen)
    laplace = []
    for i in range(len(gauss) - 1):
        feine_ebene = gauss[i]
        groebere_hochskaliert = np.zeros_like(feine_ebene)
        groebere_hochskaliert[::2, ::2] = gauss[i + 1]
        groebere_hochskaliert = _falten_2d(groebere_hochskaliert, _gauss_5tap() * 4)
        laplace.append(feine_ebene - groebere_hochskaliert)
    laplace.append(gauss[-1])  # groebste Ebene bleibt unveraendert (kein Detail mehr abzuziehen)
    return laplace


def demo():
    bild = testbild_grau(256)

    einzelschritt = wavelet_schritt(bild)
    pyramide = wavelet_pyramide(bild, stufen=4)
    rekonstruiert_pyramide = wavelet_pyramide_invers(pyramide, stufen=4)

    max_abweichung = np.max(np.abs(bild - rekonstruiert_pyramide))
    print(f"Maximale Abweichung nach Pyramiden-Hin-/Ruecktransformation: {max_abweichung:.2e}")

    fig, achsen = plt.subplots(1, 3, figsize=(9, 3.2))
    achsen[0].imshow(bild, cmap="gray")
    achsen[0].set_title("Original")
    achsen[1].imshow(einzelschritt, cmap="gray")
    achsen[1].set_title("1 Wavelet-Schritt\n(LL/HL/LH/HH)")
    achsen[2].imshow(np.log(1 + np.abs(pyramide)), cmap="gray")
    achsen[2].set_title("4-stufige Pyramide\n(log skaliert)")
    for a in achsen:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel20_ausgabe.png"), dpi=120)
    print("Kapitel 20 Demo abgeschlossen, Grafik gespeichert.")

    # --- Klassische Gauss- und Laplace-Pyramide ---
    gauss = gauss_pyramide(bild, stufen=4)
    laplace = laplace_pyramide(bild, stufen=4)

    fig2, achsen2 = plt.subplots(2, 4, figsize=(11, 6))
    for i, (g, l) in enumerate(zip(gauss, laplace)):
        achsen2[0, i].imshow(g, cmap="gray")
        achsen2[0, i].set_title(f"Gauss-Ebene {i}\n{g.shape[0]}x{g.shape[1]}", fontsize=9)
        achsen2[1, i].imshow(l, cmap="gray")
        achsen2[1, i].set_title(f"Laplace-Ebene {i}\n(Details)", fontsize=9)
    for zeile in achsen2:
        for a in zeile:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel20_gauss_laplace_pyramide.png"), dpi=120)

    rekon = laplace[-1]
    for i in range(len(laplace) - 2, -1, -1):
        hoch = np.zeros_like(laplace[i])
        hoch[::2, ::2] = rekon
        hoch = _falten_2d(hoch, _gauss_5tap() * 4)
        rekon = laplace[i] + hoch
    print(f"Laplace-Pyramide: max. Rekonstruktionsfehler = {np.abs(rekon - bild).max():.2e}")


if __name__ == "__main__":
    demo()
