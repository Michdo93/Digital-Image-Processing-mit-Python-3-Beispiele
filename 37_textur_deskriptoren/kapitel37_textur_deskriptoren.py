"""
Kapitel 37 - Texturanalyse und Fourier-Deskriptoren
======================================================
Zwei Wege, ein Objekt oder eine Bildregion durch wenige aussagekraeftige
Zahlen (Merkmale) statt durch alle Pixel zu beschreiben: statistische
Texturmerkmale fuer Flaechen, und Fourier-Deskriptoren fuer die Form
einer Kontur. Beide Merkmalsarten sind die Grundlage klassischer
Mustererkennung, z. B. um zwei Objekte anhand weniger Zahlen zu
vergleichen statt Pixel fuer Pixel.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau

# Die Kettenkode-Konturverfolgung aus Kapitel 35 wird hier
# wiederverwendet, um aus einem Binaerbild eine Punktfolge zu
# gewinnen, die anschliessend per Fourier-Deskriptoren beschrieben wird.
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "35_vektorisierung"))
from kapitel35_vektorisierung import freeman_kettenkode  # noqa: E402


def graustufen_co_matrix(bild: np.ndarray, stufen: int = 8, dz: int = 0, ds: int = 1) -> np.ndarray:
    """Berechnet eine vereinfachte Grauwert-Co-Occurrence-Matrix (GLCM):
    Das Bild wird zunaechst auf `stufen` Graustufen quantisiert. Danach
    wird fuer jedes Pixelpaar (Pixel, Nachbar in Richtung dz/ds)
    gezaehlt, wie oft welche Kombination von Graustufen gemeinsam
    auftritt. Haeufige Nachbarschaften gleicher Graustufen bedeuten
    grobe/glatte Textur, breit gestreute Kombinationen bedeuten feine/
    unruhige Textur."""
    quantisiert = np.clip((bild * stufen).astype(int), 0, stufen - 1)
    Z, S = quantisiert.shape
    matrix = np.zeros((stufen, stufen), dtype=np.float64)

    for z in range(Z):
        for s in range(S):
            nz, ns = z + dz, s + ds
            if 0 <= nz < Z and 0 <= ns < S:
                a = quantisiert[z, s]
                b = quantisiert[nz, ns]
                matrix[a, b] += 1

    matrix /= matrix.sum() + 1e-12
    return matrix


def textur_merkmale(co_matrix: np.ndarray) -> dict:
    """Leitet aus der Co-Occurrence-Matrix drei klassische statistische
    Texturmerkmale ab:
    - Energie (Uniformitaet): hoch bei wenigen, dominanten Grauwert-
      Kombinationen (glatte, gleichfoermige Textur).
    - Kontrast: hoch, wenn haeufig sehr unterschiedliche Graustufen
      benachbart sind (raue, kontrastreiche Textur).
    - Homogenitaet: hoch, wenn benachbarte Pixel meist aehnliche
      Graustufen haben."""
    stufen = co_matrix.shape[0]
    i_werte, j_werte = np.mgrid[0:stufen, 0:stufen]

    energie = float(np.sum(co_matrix ** 2))
    kontrast = float(np.sum((i_werte - j_werte) ** 2 * co_matrix))
    homogenitaet = float(np.sum(co_matrix / (1.0 + np.abs(i_werte - j_werte))))

    return {"energie": energie, "kontrast": kontrast, "homogenitaet": homogenitaet}


def lbp_bild(bild: np.ndarray, radius: int = 1) -> np.ndarray:
    """Local Binary Pattern (LBP): Fuer jeden Pixel werden die 8
    Nachbarn im gegebenen Radius mit dem Zentrumswert verglichen. Jeder
    Nachbar liefert ein Bit (1, wenn er >= Zentrum ist, sonst 0); die
    acht Bits werden im Uhrzeigersinn zu einer Zahl zwischen 0 und 255
    zusammengesetzt. Anders als die GLCM (die Grauwertpaare in
    absoluten Stufen vergleicht) ist LBP dadurch von Natur aus robust
    gegenueber monotonen Helligkeitsaenderungen -- nur die relative
    Reihenfolge (heller/dunkler als das Zentrum) zaehlt."""
    Z, S = bild.shape
    versaetze = [(-radius, -radius), (-radius, 0), (-radius, radius),
                 (0, radius), (radius, radius), (radius, 0),
                 (radius, -radius), (0, -radius)]
    gepolstert = np.pad(bild, radius, mode="edge")
    ergebnis = np.zeros((Z, S), dtype=np.uint8)
    zentrum = gepolstert[radius:radius + Z, radius:radius + S]

    for bit, (dz, ds) in enumerate(versaetze):
        nachbar = gepolstert[radius + dz:radius + dz + Z, radius + ds:radius + ds + S]
        ergebnis |= ((nachbar >= zentrum).astype(np.uint8) << bit)
    return ergebnis


def lbp_histogramm(lbp: np.ndarray, bins: int = 256) -> np.ndarray:
    """Fasst ein LBP-Bild zu einem normierten Histogramm der 256
    moeglichen Muster zusammen - DAS eigentliche Texturmerkmal, das man
    anschliessend vergleicht (z. B. per euklidischer Distanz oder
    Chi-Quadrat-Abstand zwischen zwei Histogrammen)."""
    histogramm, _ = np.histogram(lbp, bins=bins, range=(0, bins))
    return histogramm / histogramm.sum()


def fourier_deskriptoren(kontur: list, anzahl_koeffizienten: int = 10) -> np.ndarray:
    """Fasst eine Konturpunktfolge (z. B. aus dem Freeman-Kettenkode
    in Kapitel 35) als Folge komplexer Zahlen auf: jeder Punkt
    (z, s) wird zu z + i*s. Die 1D-Fourier-Transformation dieser Folge
    liefert die Fourier-Deskriptoren -- die Koeffizienten mit
    niedrigem Index beschreiben die grobe Form der Kontur, hoehere
    Indizes zunehmend feinere Details. Die ersten paar Koeffizienten
    reichen daher oft schon aus, um zwei Formen zu vergleichen."""
    punkte = np.array(kontur, dtype=np.float64)
    komplexe_folge = punkte[:, 0] + 1j * punkte[:, 1]
    spektrum = np.fft.fft(komplexe_folge)
    betraege = np.abs(spektrum)

    # Normierung: Koeffizient 0 (Mittelpunkt/Lage) wird entfernt,
    # Koeffizient 1 (Groesse) dient als Bezugsgroesse -- macht die
    # Deskriptoren unabhaengig von Position und Groesse der Kontur.
    if betraege[1] > 1e-12:
        betraege = betraege / betraege[1]
    return betraege[1:anzahl_koeffizienten + 1]


def demo():
    bild = testbild_grau(64)

    matrix_glatt = graustufen_co_matrix(bild, stufen=8, dz=0, ds=1)
    merkmale_glatt = textur_merkmale(matrix_glatt)

    rng = np.random.default_rng(0)
    bild_rau = np.clip(bild + rng.normal(0, 0.25, bild.shape), 0.0, 1.0)
    matrix_rau = graustufen_co_matrix(bild_rau, stufen=8, dz=0, ds=1)
    merkmale_rau = textur_merkmale(matrix_rau)

    print("Texturmerkmale Original:      ", {k: round(v, 4) for k, v in merkmale_glatt.items()})
    print("Texturmerkmale mit Rauschen:  ", {k: round(v, 4) for k, v in merkmale_rau.items()})

    n = 96
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    kreis = ((x - n / 2) ** 2 + (y - n / 2) ** 2) <= (n * 0.3) ** 2
    quadrat = (np.abs(x - n / 2) <= n * 0.25) & (np.abs(y - n / 2) <= n * 0.25)

    _, kontur_kreis = freeman_kettenkode(kreis.astype(np.uint8))
    _, kontur_quadrat = freeman_kettenkode(quadrat.astype(np.uint8))

    deskr_kreis = fourier_deskriptoren(kontur_kreis)
    deskr_quadrat = fourier_deskriptoren(kontur_quadrat)

    fig, achsen = plt.subplots(2, 2, figsize=(9, 8))
    achsen[0, 0].imshow(matrix_glatt, cmap="viridis")
    achsen[0, 0].set_title("Co-Occurrence-Matrix\n(Original)")
    achsen[0, 1].imshow(matrix_rau, cmap="viridis")
    achsen[0, 1].set_title("Co-Occurrence-Matrix\n(verrauscht)")
    achsen[1, 0].imshow(kreis, cmap="gray")
    achsen[1, 0].set_title("Objekt: Kreis")
    achsen[1, 1].bar(np.arange(1, len(deskr_kreis) + 1) - 0.15, deskr_kreis, width=0.3, label="Kreis")
    achsen[1, 1].bar(np.arange(1, len(deskr_quadrat) + 1) + 0.15, deskr_quadrat, width=0.3, label="Quadrat")
    achsen[1, 1].set_title("Fourier-Deskriptoren\n(normiert)")
    achsen[1, 1].legend(fontsize=8)

    achsen[0, 0].axis("off")
    achsen[0, 1].axis("off")
    achsen[1, 0].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel37_textur_deskriptoren.png"), dpi=120)
    print("Kapitel 37 Demo abgeschlossen, Grafik gespeichert.")

    # --- Local Binary Pattern (LBP) ---
    bild_glatt = testbild_grau(128)
    rng = np.random.default_rng(3)
    bild_texturiert = np.clip(bild_glatt + rng.normal(0, 0.05, bild_glatt.shape), 0, 1)

    lbp_glatt = lbp_bild(bild_glatt, radius=1)
    lbp_texturiert = lbp_bild(bild_texturiert, radius=1)
    hist_glatt = lbp_histogramm(lbp_glatt)
    hist_texturiert = lbp_histogramm(lbp_texturiert)

    fig2, achsen2 = plt.subplots(2, 2, figsize=(9, 7))
    achsen2[0, 0].imshow(bild_glatt, cmap="gray")
    achsen2[0, 0].set_title("Original")
    achsen2[0, 1].imshow(lbp_glatt, cmap="gray")
    achsen2[0, 1].set_title("LBP-Bild")
    achsen2[1, 0].imshow(lbp_texturiert, cmap="gray")
    achsen2[1, 0].set_title("LBP-Bild (leicht verrauscht)")
    achsen2[1, 1].plot(hist_glatt, label="Original", alpha=0.7)
    achsen2[1, 1].plot(hist_texturiert, label="Verrauscht", alpha=0.7)
    achsen2[1, 1].set_title("LBP-Histogramme im Vergleich")
    achsen2[1, 1].legend(fontsize=8)
    achsen2[1, 1].set_xlabel("LBP-Muster (0-255)")
    for ax in [achsen2[0, 0], achsen2[0, 1], achsen2[1, 0]]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel37_lbp.png"), dpi=120)
    print("LBP-Grafik gespeichert.")


if __name__ == "__main__":
    demo()
