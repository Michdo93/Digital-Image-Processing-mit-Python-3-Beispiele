"""
Kapitel 19 - S-Transformation (Lifting-Scheme)
=================================================
Die S-Transformation ist eine ganzzahlige, verlustfrei umkehrbare
Variante der Haar-Wavelet-Transformation, umgesetzt ueber das
sogenannte "Lifting-Scheme": statt einer Matrixmultiplikation wird die
Transformation als Folge einfacher Additions-/Subtraktions- und
Rundungsschritte berechnet. Das hat einen grossen Vorteil: die
Transformation ist exakt umkehrbar, auch wenn zwischendurch gerundet
wird (wichtig fuer verlustfreie Bildkompression).

Grundidee (angewendet auf benachbarte Zeilenpaare):
    h = zeile_ungerade - zeile_gerade                  (Detail/Differenz)
    l = zeile_gerade + floor(h/2)                       (Mittelwert/Approx.)
Die Ruecktransformation macht beide Schritte exakt rueckgaengig.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau, zu_uint8, zu_double


def s_transformation(bild: np.ndarray) -> np.ndarray:
    """Vorwaerts-S-Transformation entlang der Zeilen (Zeilenanzahl muss
    gerade sein). Erwartet ein double-Bild [0,1], rechnet intern auf
    die Skala [0,255].

    Ausgabe: obere Haelfte = 'l' (Approximation/Tiefpassanteil),
             untere Haelfte = 'h'+128 (Detail/Hochpassanteil,
             auf positive Werte verschoben fuer die Darstellung).
    """
    skaliert = np.round(bild * 255.0)
    gerade = skaliert[0::2, :]    # entspricht c2n
    ungerade = skaliert[1::2, :]  # entspricht c2n1

    h = ungerade - gerade
    l = gerade + np.floor(h / 2)

    out = np.concatenate([l, h + 128], axis=0)
    return out / 255.0


def s_transformation_invers(transformiert: np.ndarray) -> np.ndarray:
    """Exakte Umkehrung von s_transformation()."""
    skaliert = np.round(transformiert * 255.0)
    n = skaliert.shape[0] // 2
    l = skaliert[:n, :]
    h = skaliert[n:, :] - 128

    gerade = l - np.floor(h / 2)
    ungerade = h + gerade

    out = np.zeros((2 * n, skaliert.shape[1]))
    out[0::2, :] = gerade
    out[1::2, :] = ungerade
    return out / 255.0


def demo():
    bild_kontinuierlich = testbild_grau(256)
    # Die S-Transformation ist fuer quantisierte (uint8-)Pixelwerte definiert;
    # deshalb hier vorab exakt auf ganzzahlige Grauwerte runden.
    bild = zu_double(zu_uint8(bild_kontinuierlich))

    transformiert = s_transformation(bild)
    rekonstruiert = s_transformation_invers(transformiert)

    max_abweichung = np.max(np.abs(bild - rekonstruiert))
    print(f"Maximale Abweichung nach Hin- und Ruecktransformation: {max_abweichung:.2e}")

    l_teil = transformiert[:128, :]
    h_teil = transformiert[128:, :]

    fig, achsen = plt.subplots(1, 4, figsize=(12, 3.2))
    for a, b, titel in zip(
        achsen,
        [bild, l_teil, h_teil, rekonstruiert],
        ["Original", "L (Approximation)", "H (Detail, +128 verschoben)", "Rekonstruiert"],
    ):
        a.imshow(b, cmap="gray")
        a.set_title(titel, fontsize=8)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel19_ausgabe.png"), dpi=120)
    print("Kapitel 19 Demo abgeschlossen, Grafik gespeichert.")


if __name__ == "__main__":
    demo()
