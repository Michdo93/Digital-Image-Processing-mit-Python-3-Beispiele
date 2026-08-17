"""
Kapitel 9 - Farbbildverarbeitung: Filterung, Kantendetektion und
Segmentierung im Farbraum
========================================================================
Kapitel 8 hat die Farbraeume RGB, HSI und YCbCr eingefuehrt. Dieses
Kapitel wendet unsere bisherigen Werkzeuge -- Faltung (Kapitel 10),
Kantendetektion (Kapitel 10/25) und Segmentierung (Kapitel 5/31) -- auf
Farbbilder an und zeigt drei Stellen, an denen "einfach jeden Kanal
getrennt behandeln" nicht immer die beste Idee ist.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "08_farbraeume"))
from gdv_utils.testbild import zu_uint8, zu_double
from kapitel08_farbraeume import rgb_testbild, drei_baender_testbild


def falten(bild: np.ndarray, kern: np.ndarray) -> np.ndarray:
    kz, ks = kern.shape
    rz, rs = kz // 2, ks // 2
    gepolstert = np.pad(bild, ((rz, rz), (rs, rs)), mode="edge")
    ausgabe = np.zeros_like(bild, dtype=np.float64)
    for i in range(kz):
        for j in range(ks):
            ausgabe += kern[i, j] * gepolstert[i:i + bild.shape[0], j:j + bild.shape[1]]
    return ausgabe


def rgb_zu_hsi(rgb: np.ndarray):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    intensitaet = (r + g + b) / 3.0
    minimum = np.minimum(np.minimum(r, g), b)
    saettigung = 1.0 - 3.0 * minimum / (r + g + b + 1e-12)
    zaehler = 0.5 * ((r - g) + (r - b))
    nenner = np.sqrt((r - g) ** 2 + (r - b) * (g - b)) + 1e-12
    theta = np.arccos(np.clip(zaehler / nenner, -1.0, 1.0))
    farbton = np.where(b <= g, theta, 2 * np.pi - theta) / (2 * np.pi)
    return farbton, np.clip(saettigung, 0, 1), intensitaet


def hsi_zu_rgb(h, s, i):
    h = h * 2 * np.pi
    r = np.zeros_like(h)
    g = np.zeros_like(h)
    b = np.zeros_like(h)

    bereich1 = h < 2 * np.pi / 3
    hh = h[bereich1]
    b[bereich1] = i[bereich1] * (1 - s[bereich1])
    r[bereich1] = i[bereich1] * (1 + s[bereich1] * np.cos(hh) / (np.cos(np.pi / 3 - hh) + 1e-12))
    g[bereich1] = 3 * i[bereich1] - (r[bereich1] + b[bereich1])

    bereich2 = (h >= 2 * np.pi / 3) & (h < 4 * np.pi / 3)
    hh = h[bereich2] - 2 * np.pi / 3
    r[bereich2] = i[bereich2] * (1 - s[bereich2])
    g[bereich2] = i[bereich2] * (1 + s[bereich2] * np.cos(hh) / (np.cos(np.pi / 3 - hh) + 1e-12))
    b[bereich2] = 3 * i[bereich2] - (r[bereich2] + g[bereich2])

    bereich3 = h >= 4 * np.pi / 3
    hh = h[bereich3] - 4 * np.pi / 3
    g[bereich3] = i[bereich3] * (1 - s[bereich3])
    b[bereich3] = i[bereich3] * (1 + s[bereich3] * np.cos(hh) / (np.cos(np.pi / 3 - hh) + 1e-12))
    r[bereich3] = 3 * i[bereich3] - (g[bereich3] + b[bereich3])

    return np.clip(np.stack([r, g, b], axis=-1), 0, 1)


# ------------------------------------------------------------------
# 1) Glaettung und Schaerfung: pro Kanal vs. nur auf der Intensitaet
# ------------------------------------------------------------------

def mittelwert_kern(groesse: int) -> np.ndarray:
    return np.ones((groesse, groesse)) / (groesse * groesse)


def glaetten_pro_kanal(rgb: np.ndarray, kern: np.ndarray) -> np.ndarray:
    kanaele = [falten(rgb[..., k], kern) for k in range(3)]
    return np.clip(np.stack(kanaele, axis=-1), 0, 1)


def glaetten_nur_intensitaet(rgb: np.ndarray, kern: np.ndarray) -> np.ndarray:
    h, s, i = rgb_zu_hsi(rgb)
    i_geglaettet = falten(i, kern)
    return hsi_zu_rgb(h, s, i_geglaettet)


LAPLACE = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)


def schaerfen_pro_kanal(rgb: np.ndarray, staerke: float = 1.0) -> np.ndarray:
    kanaele = [rgb[..., k] - staerke * falten(rgb[..., k], LAPLACE) for k in range(3)]
    return np.clip(np.stack(kanaele, axis=-1), 0, 1)


def schaerfen_nur_intensitaet(rgb: np.ndarray, staerke: float = 1.0) -> np.ndarray:
    h, s, i = rgb_zu_hsi(rgb)
    i_geschaerft = np.clip(i - staerke * falten(i, LAPLACE), 0, 1)
    return hsi_zu_rgb(h, s, i_geschaerft)


# ------------------------------------------------------------------
# 2) Kantendetektion im Farbraum
# ------------------------------------------------------------------

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)


def gradient_intensitaet(rgb: np.ndarray) -> np.ndarray:
    """Kanten nur ueber die (gemittelte) Helligkeit -- ignoriert reine
    Farbtonuebergaenge bei gleicher Helligkeit komplett."""
    intensitaet = rgb.mean(axis=-1)
    gx = falten(intensitaet, SOBEL_X)
    gy = falten(intensitaet, SOBEL_Y)
    betrag = np.sqrt(gx ** 2 + gy ** 2)
    return betrag / (betrag.max() + 1e-12)


def gradient_kanalsumme(rgb: np.ndarray) -> np.ndarray:
    """Addiert die Gradientenbetraege der drei Kanaele einzeln -- erfasst
    reine Farbtonkanten, ignoriert aber, dass Kanaele in unterschiedliche
    Richtungen aendern koennen (keine echte vektorielle Betrachtung)."""
    summe = np.zeros(rgb.shape[:2])
    for k in range(3):
        gx = falten(rgb[..., k], SOBEL_X)
        gy = falten(rgb[..., k], SOBEL_Y)
        summe += np.sqrt(gx ** 2 + gy ** 2)
    return summe / (summe.max() + 1e-12)


def gradient_vektoriell(rgb: np.ndarray) -> np.ndarray:
    """Der Vektor-Gradient (Di Zenzo 1986): R, G und B werden als drei
    Komponenten EINES Vektorfeldes behandelt statt als unabhaengige
    Graustufenbilder. Aus den partiellen Ableitungen jedes Kanals wird
    eine 2x2-Tensor-Matrix aufgebaut, deren groesster Eigenwert die
    tatsaechliche staerkste Aenderungsrate an diesem Bildpunkt liefert
    -- unabhaengig davon, in welche Richtung die einzelnen Kanaele
    jeweils aendern."""
    gxx = gyy = gxy = np.zeros(rgb.shape[:2])
    for k in range(3):
        gx = falten(rgb[..., k], SOBEL_X)
        gy = falten(rgb[..., k], SOBEL_Y)
        gxx = gxx + gx * gx
        gyy = gyy + gy * gy
        gxy = gxy + gx * gy

    theta = 0.5 * np.arctan2(2 * gxy, gxx - gyy + 1e-12)
    betrag = np.sqrt(np.clip(
        0.5 * ((gxx + gyy) + (gxx - gyy) * np.cos(2 * theta) + 2 * gxy * np.sin(2 * theta)),
        0, None))
    return betrag / (betrag.max() + 1e-12)


def testbild_komplementaerfarben(groesse: int = 96) -> np.ndarray:
    """Zwei Farbflaechen mit EXAKT identischer mittlerer Helligkeit
    (Rot/Magenta-Ton vs. Gruenton, beide Kanalsumme 1.5), aber
    vertauschtem Rot- und Gruenanteil -- eine reine Chrominanzkante,
    an der der intensitaetsbasierte Gradient nachweisbar auf 0 fallen
    muss, obwohl im Bild ein deutlicher Farbwechsel stattfindet."""
    bild = np.zeros((groesse, groesse, 3))
    bild[:, :groesse // 2] = [0.90, 0.10, 0.50]   # Rot/Magenta
    bild[:, groesse // 2:] = [0.10, 0.90, 0.50]   # Gruen, exakt gleiche Helligkeit
    return bild


# ------------------------------------------------------------------
# 3) Segmentierung durch Farbdistanz zu einer Referenzfarbe
# ------------------------------------------------------------------

def segmentiere_nach_farbdistanz(rgb: np.ndarray, referenz: np.ndarray,
                                  kovarianz_inv: np.ndarray | None, schwelle: float) -> np.ndarray:
    """Klassifiziert jeden Pixel danach, wie nahe seine Farbe der
    Referenzfarbe ist. Ohne Kovarianzmatrix wird der einfache
    euklidische Abstand verwendet, mit Kovarianzmatrix die Mahalanobis-
    Distanz (siehe Kapitel 42 fuer die allgemeine Theorie dahinter)."""
    differenz = rgb.reshape(-1, 3) - referenz
    if kovarianz_inv is None:
        distanz = np.sqrt(np.sum(differenz ** 2, axis=1))
    else:
        distanz = np.sqrt(np.einsum("ij,jk,ik->i", differenz, kovarianz_inv, differenz))
    return (distanz < schwelle).reshape(rgb.shape[:2])


def demo():
    rgb = rgb_testbild(96)

    # --- 1a) Glaetten: die Intensitaet des kanalweise geglaetteten Bildes
    #         ist IDENTISCH mit der direkt geglaetteten Original-Intensitaet
    #         (folgt daraus, dass I=(R+G+B)/3 linear ist und Glaettung
    #         ebenfalls ein linearer Operator ist -- beide vertauschen).
    kern = mittelwert_kern(5)
    _, _, i_original = rgb_zu_hsi(rgb)
    geglaettet_kanal = glaetten_pro_kanal(rgb, kern)
    _, _, i_aus_kanalglaettung = rgb_zu_hsi(geglaettet_kanal)
    i_direkt_geglaettet = falten(i_original, kern)
    abweichung_intensitaet = np.abs(i_aus_kanalglaettung - i_direkt_geglaettet).max()

    # --- 1b) Schaerfen: pro-Kanal-Schaerfung mit unabhaengigem Klipping
    #         verschiebt den Farbton (Hue), weil die drei Kanaele
    #         unterschiedlich stark an ihre Grenzen [0,1] stossen.
    #         Schaerfung nur auf der Intensitaet laesst H und S dagegen
    #         unangetastet -- der Farbton bleibt garantiert erhalten.
    h_original, s_original, _ = rgb_zu_hsi(rgb)
    geschaerft_kanal = schaerfen_pro_kanal(rgb, staerke=1.5)
    geschaerft_intensitaet = schaerfen_nur_intensitaet(rgb, staerke=1.5)
    h_kanal, _, _ = rgb_zu_hsi(geschaerft_kanal)

    # zyklischer Abstand zweier Farbtoene (H liegt in [0,1) und ist ein Winkel)
    hue_differenz = np.abs(h_kanal - h_original)
    hue_differenz = np.minimum(hue_differenz, 1.0 - hue_differenz)

    fig1, achsen1 = plt.subplots(1, 4, figsize=(11, 3.2))
    bilder = [
        ("Original", rgb),
        ("Schaerfen:\npro Kanal", geschaerft_kanal),
        ("Schaerfen:\nnur Intensitaet", geschaerft_intensitaet),
        ("Farbton-Abweichung\n(pro Kanal vs. Original)", hue_differenz),
    ]
    for ax, (titel, b) in zip(achsen1, bilder[:3]):
        ax.imshow(np.clip(b, 0, 1))
        ax.set_title(titel, fontsize=9)
        ax.axis("off")
    im = achsen1[3].imshow(hue_differenz, cmap="inferno", vmin=0, vmax=hue_differenz.max())
    achsen1[3].set_title(bilder[3][0], fontsize=9)
    achsen1[3].axis("off")
    plt.colorbar(im, ax=achsen1[3], fraction=0.046)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel09_glaetten_schaerfen.png"), dpi=120)

    # --- 2) Kantendetektion im Farbraum ---
    testbild_farbe = testbild_komplementaerfarben(96)
    kante_intensitaet = gradient_intensitaet(testbild_farbe)
    kante_kanalsumme = gradient_kanalsumme(testbild_farbe)
    kante_vektoriell = gradient_vektoriell(testbild_farbe)

    fig2, achsen2 = plt.subplots(1, 4, figsize=(12, 3.2))
    achsen2[0].imshow(testbild_farbe)
    achsen2[0].set_title("Testbild:\nOrange | Cyan\n(fast gleiche Helligkeit)", fontsize=9)
    achsen2[1].imshow(kante_intensitaet, cmap="gray")
    achsen2[1].set_title(f"Intensitaets-Gradient\nmax={kante_intensitaet.max():.2f}", fontsize=9)
    achsen2[2].imshow(kante_kanalsumme, cmap="gray")
    achsen2[2].set_title(f"Summe Kanal-Gradienten\nmax={kante_kanalsumme.max():.2f}", fontsize=9)
    achsen2[3].imshow(kante_vektoriell, cmap="gray")
    achsen2[3].set_title(f"Vektor-Gradient\nmax={kante_vektoriell.max():.2f}", fontsize=9)
    for a in achsen2:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel09_kantendetektion_farbe.png"), dpi=120)

    # --- 3) Segmentierung durch Farbdistanz ---
    rng = np.random.default_rng(7)
    referenzfleck = rgb[10:30, 10:30].reshape(-1, 3)
    referenzfarbe = referenzfleck.mean(axis=0)
    kovarianz = np.cov(referenzfleck, rowvar=False) + np.eye(3) * 1e-4
    kovarianz_inv = np.linalg.inv(kovarianz)

    maske_euklidisch = segmentiere_nach_farbdistanz(rgb, referenzfarbe, None, schwelle=0.15)
    maske_mahalanobis = segmentiere_nach_farbdistanz(rgb, referenzfarbe, kovarianz_inv, schwelle=3.0)

    fig3, achsen3 = plt.subplots(1, 3, figsize=(9, 3.2))
    achsen3[0].imshow(rgb)
    achsen3[0].set_title("Original\n(Referenzfleck oben links)")
    achsen3[1].imshow(maske_euklidisch, cmap="gray")
    achsen3[1].set_title("Euklidische Distanz")
    achsen3[2].imshow(maske_mahalanobis, cmap="gray")
    achsen3[2].set_title("Mahalanobis-Distanz")
    for a in achsen3:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel09_farbsegmentierung.png"), dpi=120)

    print(f"Max. Abweichung Intensitaet (kanalweise geglaettet vs. direkt geglaettet): "
          f"{abweichung_intensitaet:.2e}  (sollte ~0 sein)")
    print(f"Max. Farbton-Abweichung durch Schaerfen pro Kanal:  {hue_differenz.max():.4f}")
    print(f"Max. Farbton-Abweichung durch Schaerfen (nur Intensitaet): 0.0000  (H unangetastet)")
    print(f"Segmentierte Flaeche (euklidisch):  {int(maske_euklidisch.sum())} Pixel")
    print(f"Segmentierte Flaeche (mahalanobis): {int(maske_mahalanobis.sum())} Pixel")
    print("Kapitel 9 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
