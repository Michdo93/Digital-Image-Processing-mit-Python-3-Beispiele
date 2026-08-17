"""
Kapitel 7 - Geometrische Transformationen
===========================================
Geometrische Transformationen veraendern die Position der Pixel einer
Bildmatrix: Rotation, Skalierung, Scherung. Alle Funktionen hier nutzen
die sogenannte RUECKWAERTSABBILDUNG: Fuer jeden Zielpixel wird berechnet,
an welcher Position im Quellbild der passende Wert steht. Das vermeidet
Loecher im Ergebnisbild, wie sie bei einer Vorwaertsabbildung entstehen
wuerden (bei der man vom Quell- zum Zielpixel rechnet).
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def rotieren(bild: np.ndarray, phi: float = -np.pi / 4) -> np.ndarray:
    """Rotiert eine Bildmatrix um ihren Mittelpunkt (plus Skalierung um
    1/sqrt(2), damit das rotierte Bild vollstaendig sichtbar bleibt),
    mittels Rueckwaertstransformation und Nearest-Neighbour-Zuordnung."""
    Z, S = bild.shape
    out = np.zeros_like(bild)

    t1 = np.array([[np.cos(phi), -np.sin(phi), 0],
                   [np.sin(phi), np.cos(phi), 0],
                   [0, 0, 1]])
    t2 = np.array([[1 / np.sqrt(2), 0, 0],
                   [0, 1 / np.sqrt(2), 0],
                   [0, 0, 1]])
    T = t1 @ t2

    for z in range(Z):
        for s in range(S):
            xk = (s + 1) - 0.5 - S / 2
            yk = (Z - (z + 1) + 0.5) - Z / 2

            xk2 = T[0, 0] * xk + T[0, 1] * yk + T[0, 2]
            yk2 = T[1, 0] * xk + T[1, 1] * yk + T[1, 2]

            xk2 += S / 2
            yk2 += Z / 2

            s2 = int(round(xk2 + 0.5)) - 1
            z2 = int(round(Z - yk2 + 0.5)) - 1

            if 0 <= z2 < Z and 0 <= s2 < S:
                out[z2, s2] = bild[z, s]
    return out


def skalieren_scheren_nearest(bild: np.ndarray, groesse: int = 256) -> np.ndarray:
    """Kombinierte Skalierung/Scherung um den Punkt (64,64), mit
    Rueckwaertstransformation und Nearest-Neighbour-Zuordnung (harte
    Kanten, kein Glaetten)."""
    J = K = groesse
    out = np.zeros((J, K))
    a = 1 / (2 * np.sqrt(2))

    for j in range(J):
        for k in range(K):
            x1 = (k + 1) - 0.5
            y1 = J + 0.5 - (j + 1)

            x2 = a * x1 - a * y1 + 64
            y2 = a * x1 + a * y1 + 64

            kn = int(round(x2 + 0.5)) - 1
            jn = int(round(J + 0.5 - y2)) - 1

            if 0 <= kn < K and 0 <= jn < J:
                out[j, k] = bild[jn, kn]
    return out


def skalieren_scheren_bilinear(bild: np.ndarray, groesse: int = 256) -> np.ndarray:
    """Dieselbe Transformation wie skalieren_scheren_nearest(), aber mit
    bilinearer Interpolation zwischen den vier naechstgelegenen Pixeln
    statt Nearest-Neighbour -- glaettet die entstehenden Kanten."""
    J = K = groesse
    out = np.zeros((J, K))
    a = 1 / (2 * np.sqrt(2))

    for j in range(J):
        for k in range(K):
            x1 = (k + 1) - 0.5
            y1 = J + 0.5 - (j + 1)

            x2 = a * x1 - a * y1 + 64
            y2 = a * x1 + a * y1 + 64

            x2 += 0.5
            y2 = J + 0.5 - y2

            u = int(np.floor(x2)) - 1
            v = int(np.floor(y2)) - 1

            u_ratio = x2 - (u + 1)
            v_ratio = y2 - (v + 1)
            u_opp = 1 - u_ratio
            v_opp = 1 - v_ratio

            if 0 <= u < K - 1 and 0 <= v < J - 1 and 0 <= u + 1 < K and 0 <= v + 1 < J:
                out[j, k] = (
                    (bild[v, u] * u_opp + bild[v, u + 1] * u_ratio) * v_opp
                    + (bild[v + 1, u] * u_opp + bild[v + 1, u + 1] * u_ratio) * v_ratio
                )
    return out


def homographie_aus_punkten(quellpunkte: np.ndarray, zielpunkte: np.ndarray) -> np.ndarray:
    """Berechnet die 3x3-Homographie-Matrix H, die vier Quellpunkte auf
    vier Zielpunkte abbildet (perspektivische Transformation, 8 Freiheitsgrade).
    Im Gegensatz zur affinen Transformation (Kapitel 7, Rotation/Skalierung)
    bleiben bei einer Homographie Geraden zwar gerade, aber Parallelen
    muessen sich nicht mehr parallel bleiben - genau das braucht man,
    um z.B. ein schraeg fotografiertes Dokument zu entzerren."""
    A = []
    for (x, y), (xz, yz) in zip(quellpunkte, zielpunkte):
        A.append([x, y, 1, 0, 0, 0, -x * xz, -y * xz, -xz])
        A.append([0, 0, 0, x, y, 1, -x * yz, -y * yz, -yz])
    A = np.array(A)
    _, _, VT = np.linalg.svd(A)
    h = VT[-1]  # kleinster Singulaerwert -> Loesung des homogenen Systems
    return h.reshape(3, 3) / h[-1]


def perspektivische_transformation(bild: np.ndarray, quellpunkte: np.ndarray,
                                    zielpunkte: np.ndarray) -> np.ndarray:
    """Wendet eine perspektivische Transformation per Rueckwaertsabbildung an:
    H wird aus Quell- und Zielpunkten bestimmt, dann fuer jeden Zielpixel
    die inverse Homographie ausgewertet, um die Quellposition zu finden."""
    H = homographie_aus_punkten(quellpunkte, zielpunkte)
    H_inv = np.linalg.inv(H)
    Z, S = bild.shape
    ausgabe = np.zeros_like(bild)

    yy, xx = np.mgrid[0:Z, 0:S]
    koords = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    quelle = H_inv @ koords
    quelle = quelle[:2] / quelle[2]  # Division durch die homogene Koordinate

    xq = np.round(quelle[0]).astype(int).reshape(Z, S)
    yq = np.round(quelle[1]).astype(int).reshape(Z, S)
    gueltig = (xq >= 0) & (xq < S) & (yq >= 0) & (yq < Z)
    ausgabe[gueltig] = bild[yq[gueltig], xq[gueltig]]
    return ausgabe


def piecewise_affine_transformation(bild: np.ndarray, biegung: float = 30.0) -> np.ndarray:
    """Einfache stueckweise affine Transformation: Das Bild wird an der
    Mittellinie in eine obere und eine untere Haelfte geteilt, die
    JEWEILS eine eigene (leichte Scherungs-)Transformation erhalten.
    Anders als eine einzige globale affine Transformation koennen sich
    so z.B. Bildhaelften gegeneinander verbiegen - der Grundgedanke
    hinter Gitternetz-Verzerrungen, wie sie z.B. bei der Entzerrung von
    gescannten Buchseiten ("Buchbiegung") verwendet werden."""
    Z, S = bild.shape
    ausgabe = np.zeros_like(bild)
    mitte = Z // 2

    for teil, (z_start, z_ende, richtung) in enumerate([(0, mitte, 1), (mitte, Z, -1)]):
        hoehe = z_ende - z_start
        yy, xx = np.mgrid[0:hoehe, 0:S]
        # lineare Scherung, deren Staerke zum Rand der Bildhaelfte hin zunimmt
        verschiebung = richtung * biegung * (yy / max(hoehe - 1, 1))
        xq = np.clip(np.round(xx + verschiebung).astype(int), 0, S - 1)
        ausgabe[z_start:z_ende, :] = bild[z_start:z_ende][np.arange(hoehe)[:, None], xq]
    return ausgabe


def polynom_transformation(bild: np.ndarray, k1: float = 0.15) -> np.ndarray:
    """Radiale Polynom-Transformation zweiten Grades (klassische
    Tonnen-/Kissenverzeichnung, wie sie reale Kameraobjektive erzeugen,
    vgl. Kapitel 1). Jeder Punkt wird abhaengig von seinem Abstand r
    zum Bildmittelpunkt radial verschoben: r_neu = r * (1 + k1 * r^2).
    Positives k1 erzeugt eine Kissen-, negatives eine Tonnenverzeichnung."""
    Z, S = bild.shape
    cy, cx = Z / 2, S / 2
    yy, xx = np.mgrid[0:Z, 0:S]
    dx, dy = (xx - cx) / cx, (yy - cy) / cy
    r = np.sqrt(dx ** 2 + dy ** 2)

    faktor = 1 + k1 * r ** 2
    xq = cx + dx * faktor * cx
    yq = cy + dy * faktor * cy

    xq_i = np.round(xq).astype(int)
    yq_i = np.round(yq).astype(int)
    gueltig = (xq_i >= 0) & (xq_i < S) & (yq_i >= 0) & (yq_i < Z)
    ausgabe = np.zeros_like(bild)
    ausgabe[gueltig] = bild[yq_i[gueltig], xq_i[gueltig]]
    return ausgabe


def swirl_transformation(bild: np.ndarray, staerke: float = 3.0, radius: float = 100.0) -> np.ndarray:
    """Swirl-Transformation: verdreht das Bild um seinen Mittelpunkt mit
    einem Winkel, der mit wachsendem Abstand zum Zentrum abnimmt -
    Punkte nahe der Mitte werden stark gedreht, Punkte am Rand kaum.
    Rein dekorativ/illustrativ, zeigt aber gut, wie eine
    ortsabhaengige (statt globale) Rotation aussieht."""
    Z, S = bild.shape
    cy, cx = Z / 2, S / 2
    yy, xx = np.mgrid[0:Z, 0:S]
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx ** 2 + dy ** 2)
    winkel = staerke * np.exp(-r / radius)

    cos_w, sin_w = np.cos(winkel), np.sin(winkel)
    xq = cx + dx * cos_w - dy * sin_w
    yq = cy + dx * sin_w + dy * cos_w

    xq_i = np.round(xq).astype(int)
    yq_i = np.round(yq).astype(int)
    gueltig = (xq_i >= 0) & (xq_i < S) & (yq_i >= 0) & (yq_i < Z)
    ausgabe = np.zeros_like(bild)
    ausgabe[gueltig] = bild[yq_i[gueltig], xq_i[gueltig]]
    return ausgabe


def verkleinern_dezimieren(bild: np.ndarray, faktor: int = 2) -> np.ndarray:
    """Verkleinert die raeumliche Aufloesung durch reines Weglassen von
    Zeilen und Spalten (Dezimierung) -- KEINE Mittelung, KEINE
    Interpolation. Es wird einfach jede faktor-te Zeile und Spalte
    behalten, alle dazwischen liegenden Werte fallen weg. Bei faktor=2
    bleiben genau die Matrixelemente mit geradem Zeilen- und
    Spaltenindex uebrig -- das Bild wird halbiert."""
    return bild[::faktor, ::faktor]


def vergroessern_replizieren(bild: np.ndarray, faktor: int = 2) -> np.ndarray:
    """Vergroessert die raeumliche Aufloesung durch reines Wiederholen
    von Pixeln (Pixel-Replikation) -- KEINE Mittelung, KEINE
    Interpolation. Jeder Pixel wird faktor x faktor mal kopiert, sodass
    ein Bild mit derselben Aufloesung wie das Original entsteht, aber
    nur mit der halben Detailschaerfe in jede Richtung."""
    return np.repeat(np.repeat(bild, faktor, axis=0), faktor, axis=1)


def demo():
    bild = testbild_grau(256)
    rotiert = rotieren(bild)
    skaliert_nn = skalieren_scheren_nearest(bild)
    skaliert_bilinear = skalieren_scheren_bilinear(bild)

    fig, achsen = plt.subplots(1, 4, figsize=(12, 3))
    for a, b, titel in zip(
        achsen,
        [bild, rotiert, skaliert_nn, skaliert_bilinear],
        ["Original", "Rotation", "Skalierung (Nearest)", "Skalierung (bilinear)"],
    ):
        a.imshow(b, cmap="gray", vmin=0, vmax=1)
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel07_ausgabe.png"), dpi=120)
    print("Kapitel 7 Demo abgeschlossen, Grafik gespeichert.")

    # --- Raeumliche Aufloesung ohne Interpolation: Dezimieren/Replizieren ---
    verkleinert = verkleinern_dezimieren(bild, faktor=2)
    vergroessert = vergroessern_replizieren(bild, faktor=2)

    fig2, achsen2 = plt.subplots(1, 3, figsize=(9, 3))
    for a, b, titel in zip(
        achsen2,
        [bild, verkleinert, vergroessert],
        [f"Original {bild.shape[0]}x{bild.shape[1]}",
         f"Dezimiert {verkleinert.shape[0]}x{verkleinert.shape[1]}",
         f"Repliziert {vergroessert.shape[0]}x{vergroessert.shape[1]}"],
    ):
        a.imshow(b, cmap="gray", vmin=0, vmax=1)
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel07_ausgabe_aufloesung.png"), dpi=120)
    print("Aufloesung ohne Interpolation: Dezimieren/Replizieren-Grafik gespeichert.")

    # --- Perspektivische, stueckweise affine, Polynom- und Swirl-Transformation ---
    Z, S = bild.shape
    quellpunkte = np.array([[0, 0], [S - 1, 0], [S - 1, Z - 1], [0, Z - 1]], dtype=float)
    zielpunkte = np.array([[30, 15], [S - 40, 0], [S - 1, Z - 1], [0, Z - 40]], dtype=float)
    perspektiv = perspektivische_transformation(bild, quellpunkte, zielpunkte)
    piecewise = piecewise_affine_transformation(bild, biegung=25.0)
    kissen = polynom_transformation(bild, k1=0.2)
    tonne = polynom_transformation(bild, k1=-0.2)
    swirl = swirl_transformation(bild, staerke=3.0, radius=100.0)

    fig3, achsen3 = plt.subplots(1, 5, figsize=(15, 3.2))
    for a, b, titel in zip(
        achsen3,
        [perspektiv, piecewise, kissen, tonne, swirl],
        ["Perspektivisch\n(Homographie)", "Piecewise Affine\n(Bildhälften)",
         "Polynom\n(Kissenverzeichnung)", "Polynom\n(Tonnenverzeichnung)", "Swirl"],
    ):
        a.imshow(b, cmap="gray", vmin=0, vmax=1)
        a.set_title(titel, fontsize=8)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel07_weitere_transformationen.png"), dpi=120)
    print("Weitere Transformationen (perspektivisch/piecewise/polynom/swirl) gespeichert.")


if __name__ == "__main__":
    demo()
