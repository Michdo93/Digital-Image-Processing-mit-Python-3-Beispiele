"""
Kapitel 3 - Bilder als Matrizen
================================
Ein Bild ist eine Matrix: ein Grauwertbild eine 2D-Matrix (Zeilen x
Spalten), ein Farbbild eine 3D-Matrix (Zeilen x Spalten x 3 Farbkanaele).
Dieses Kapitel zeigt, wie ein Bild ueberhaupt zu dieser Matrix wird
(Abtastung und Quantisierung), wie man zwischen Wertebereichen
umrechnet, ein Farbbild in ein Grauwertbild umwandelt und die Matrix
bitweise in ihre sogenannten Bitebenen zerlegt -- alles nur mit
numpy + matplotlib.

Zwei gebraeuchliche Wertebereiche fuer Bildmatrizen:
    uint8  -> ganze Zahlen von 0 bis 255
    double -> Gleitkommazahlen von 0.0 bis 1.0
Fuer die korrekte Darstellung und Weiterverarbeitung muss der Datentyp
immer zum gewaehlten Wertebereich passen.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau, zu_uint8, zu_double


def abtasten_und_quantisieren(analogsignal: np.ndarray, abtastpunkte: int,
                               anzahl_stufen: int) -> np.ndarray:
    """Bildet den zweifachen Diskretisierungsschritt nach, mit dem aus
    einem (hier: bereits fein aufgeloesten) Signal ein digitales Bild
    entsteht:

    1. Abtastung (Diskretisierung der Zeit/Position): Nur an endlich
       vielen, fest getakteten Stellen wird ueberhaupt ein Wert erfasst.
    2. Quantisierung (Diskretisierung der Amplitude): Der erfasste Wert
       wird auf eine von endlich vielen erlaubten Stufen gerundet, weil
       nur eine endliche Anzahl an Bitkombinationen zur Verfuegung
       steht. Bei einer n-Bit-Codierung gibt es genau 2^n Stufen.

    Je mehr Bit pro Abtastwert verwendet werden, desto feiner die
    Quantisierung und desto geringer das entstehende
    Quantisierungsrauschen (der Rundungsfehler gegenueber dem
    Originalwert).
    """
    positionen = np.linspace(0, len(analogsignal) - 1, abtastpunkte).astype(int)
    abgetastet = analogsignal[positionen]

    stufen = np.linspace(analogsignal.min(), analogsignal.max(), anzahl_stufen)
    indizes = np.argmin(np.abs(abgetastet[:, None] - stufen[None, :]), axis=1)
    quantisiert = stufen[indizes]
    return quantisiert


def bitebene_extrahieren(bild_uint8: np.ndarray, ebene: int) -> np.ndarray:
    """Extrahiert eine einzelne Bitebene (0 = niedrigstwertiges Bit,
    7 = hoechstwertiges/most significant Bit) aus einem uint8-Bild.

    Ein Grauwertbild mit 8 Bit pro Pixel besteht aus genau 8 solcher
    Bitebenen -- jede Bitebene ist fuer sich genommen ein Binaerbild
    (nur 0 oder 1 je Pixel)."""
    return (bild_uint8 >> ebene) & 1


def aus_bitebenen_rekonstruieren(bild_uint8: np.ndarray, anzahl_ebenen: int) -> np.ndarray:
    """Rekonstruiert ein Naeherungsbild nur aus den 'anzahl_ebenen'
    hoechstwertigen Bitebenen (die uebrigen, niedrigstwertigen Ebenen
    werden auf 0 gesetzt). Zeigt, dass die oberen Bitebenen den
    groessten Teil der sichtbaren Bildinformation tragen."""
    maske = (0xFF << (8 - anzahl_ebenen)) & 0xFF
    return bild_uint8 & maske


def rgb2gray(bild_rgb: np.ndarray) -> np.ndarray:
    """Wandelt ein RGB-Farbbild in ein Grauwertbild um: gewichtete Summe
    der drei Farbkanaele nach ITU-R BT.601 (Standard-Luminanzformel)."""
    r, g, b = bild_rgb[..., 0], bild_rgb[..., 1], bild_rgb[..., 2]
    return 0.2989 * r + 0.5870 * g + 0.1140 * b


def bild_als_landschaft(bild: np.ndarray, schritt: int = 4):
    """Bereitet ein Grauwertbild fuer eine 3D-Oberflaechendarstellung
    vor: Zeilen-/Spaltenindex werden zu einem Koordinatengitter
    (np.meshgrid), der Grauwert selbst wird zur Hoehe ueber diesem
    Gitter. So wird sichtbar, dass ein Bild nichts anderes ist als eine
    Matrix von Zahlenwerten -- hier einfach als Landschaft statt als
    Fläche aus Pixeln dargestellt.

    'schritt' duennt das Gitter aus (nur jeder schritt-te Pixel), da
    ein 256x256-Bild sonst als 3D-Flaeche sehr unuebersichtlich wird.

    Rueckgabe: (X, Y, Z) -- passend fuer ax.plot_surface(X, Y, Z, ...).
    """
    ausgeduennt = bild[::schritt, ::schritt]
    zeilen, spalten = ausgeduennt.shape
    X, Y = np.meshgrid(np.arange(spalten), np.arange(zeilen))
    Z = ausgeduennt
    return X, Y, Z


def bild_laden_als_double(pfad: str) -> np.ndarray:
    """Laedt eine Bilddatei und liefert sie als double-Matrix in [0,1]."""
    roh = plt.imread(pfad)
    if roh.dtype == np.uint8:
        return zu_double(roh)
    # matplotlib liefert PNG z.B. schon als float [0,1]
    return roh.astype(np.float64)


def druckgroesse_cm(pixel_breite: int, pixel_hoehe: int, dpi: float):
    """Berechnet die physische Druckgroesse einer Pixelmatrix bei
    gegebener Aufloesung in DPI (Dots/Pixels Per Inch). Dieselbe
    Matrix ist bei hoeherem DPI-Wert kleiner (mehr Pixel pro Zoll
    Papier), bei niedrigerem DPI-Wert groesser (aber grobkoerniger)."""
    breite_zoll = pixel_breite / dpi
    hoehe_zoll = pixel_hoehe / dpi
    return breite_zoll * 2.54, hoehe_zoll * 2.54


def iso_praeferenzkurve(schaerfe: np.ndarray, koernigkeit_gewicht: float = 0.35) -> np.ndarray:
    """Schematisches Modell einer ISO-Praeferenzkurve: die subjektiv
    empfundene Bildqualitaet steigt zunaechst mit der Schaerfe
    (Kantenueberhoehung macht Bilder auf den ersten Blick attraktiver),
    faellt aber bei zu starker Schaerfung wieder ab, weil Rauschen und
    Ueberschwinger (vgl. Unsharp-Masking, Kapitel 10) mitverstaerkt
    werden. Das Modell ist bewusst schematisch (kein reales
    Nutzerstudien-Datenset), zeigt aber die charakteristische Form
    solcher Kurven: ein Optimum bei moderater, nicht bei maximaler
    Schaerfe."""
    nutzen = 1 - (schaerfe - 0.4) ** 2 * 3       # Praeferenz durch Schaerfegewinn
    koernigkeits_strafe = koernigkeit_gewicht * schaerfe ** 2  # mitverstaerktes Rauschen
    return np.clip(nutzen - koernigkeits_strafe, 0, None)


def demo():
    # --- Abtastung und Quantisierung an einem 1D-Beispielsignal ---
    t = np.linspace(0, 2 * np.pi, 2000)
    analogsignal = np.sin(t)

    grob_4bit = abtasten_und_quantisieren(analogsignal, abtastpunkte=40, anzahl_stufen=2 ** 4)
    fein_8bit = abtasten_und_quantisieren(analogsignal, abtastpunkte=40, anzahl_stufen=2 ** 8)

    print(f"4-Bit-Quantisierung: {2**4} Stufen, mittlerer Quantisierungsfehler "
          f"{np.mean(np.abs(grob_4bit - analogsignal[np.linspace(0, len(analogsignal)-1, 40).astype(int)])):.4f}")
    print(f"8-Bit-Quantisierung: {2**8} Stufen, mittlerer Quantisierungsfehler "
          f"{np.mean(np.abs(fein_8bit - analogsignal[np.linspace(0, len(analogsignal)-1, 40).astype(int)])):.4f}")

    # --- Testbild laden, Bitebenen zerlegen ---
    grau = testbild_grau(256)
    grau_uint8 = zu_uint8(grau)

    rgb = np.stack([grau, np.roll(grau, 10, axis=0), np.roll(grau, -10, axis=1)], axis=-1)
    grau_aus_rgb = rgb2gray(rgb)

    fig1, achsen1 = plt.subplots(1, 3, figsize=(9, 3))
    achsen1[0].imshow(grau, cmap="gray", vmin=0, vmax=1)
    achsen1[0].set_title("Testbild (double)")
    achsen1[1].imshow(rgb)
    achsen1[1].set_title("RGB (aus Testbild abgeleitet)")
    achsen1[2].imshow(grau_aus_rgb, cmap="gray", vmin=0, vmax=1)
    achsen1[2].set_title("rgb2gray()")
    for a in achsen1:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel03_ausgabe.png"), dpi=120)

    # Alle 8 Bitebenen sichtbar machen
    fig2, achsen2 = plt.subplots(1, 8, figsize=(16, 2.2))
    for ebene in range(7, -1, -1):
        achsen2[7 - ebene].imshow(bitebene_extrahieren(grau_uint8, ebene), cmap="gray")
        achsen2[7 - ebene].set_title(f"Bit {ebene}", fontsize=9)
        achsen2[7 - ebene].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel03_bitebenen.png"), dpi=120)

    # Vorher/Nachher: Rekonstruktion aus reduzierter Bitanzahl
    fig3, achsen3 = plt.subplots(1, 4, figsize=(12, 3.2))
    achsen3[0].imshow(grau_uint8, cmap="gray", vmin=0, vmax=255)
    achsen3[0].set_title("Original (8 Bit)")
    for i, anzahl in enumerate([1, 2, 4], start=1):
        rekonstruiert = aus_bitebenen_rekonstruieren(grau_uint8, anzahl)
        mse = np.mean((grau_uint8.astype(float) - rekonstruiert.astype(float)) ** 2)
        achsen3[i].imshow(rekonstruiert, cmap="gray", vmin=0, vmax=255)
        achsen3[i].set_title(f"nur {anzahl} Bitebene(n)\nMSE={mse:.1f}", fontsize=8)
    for a in achsen3:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel03_bitebenen_vergleich.png"), dpi=120)

    print("Wertebereich Testbild:", grau.min(), "-", grau.max(), "dtype:", grau.dtype)
    print("uint8-Version min/max:", zu_uint8(grau).min(), zu_uint8(grau).max())

    # --- Bild als 3D-Landschaft: Grauwert = Hoehe ---
    X, Y, Z = bild_als_landschaft(grau, schritt=4)

    fig4 = plt.figure(figsize=(9, 4))
    ax_bild = fig4.add_subplot(1, 2, 1)
    ax_bild.imshow(grau, cmap="gray", vmin=0, vmax=1)
    ax_bild.set_title("Testbild (2D)")
    ax_bild.axis("off")

    ax_3d = fig4.add_subplot(1, 2, 2, projection="3d")
    ax_3d.plot_surface(X, Y, Z, cmap="inferno", linewidth=0, antialiased=True)
    ax_3d.set_title("Dasselbe Bild als 3D-Landschaft\n(Grauwert = Höhe)")
    ax_3d.set_zlabel("Grauwert")
    ax_3d.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel03_landschaft.png"), dpi=120)

    # --- Pixel-Dichte / Ausgabeaufloesung (DPI) ---
    breite_px, hoehe_px = grau.shape[1], grau.shape[0]
    dpi_werte = [72, 150, 300, 600]
    groessen = [druckgroesse_cm(breite_px, hoehe_px, dpi) for dpi in dpi_werte]
    for dpi, (b_cm, h_cm) in zip(dpi_werte, groessen):
        print(f"Bei {dpi} DPI: {b_cm:.1f} x {h_cm:.1f} cm Druckgroesse")

    fig5, achsen5 = plt.subplots(1, len(dpi_werte), figsize=(10, 3))
    for ax, dpi, (b_cm, h_cm) in zip(achsen5, dpi_werte, groessen):
        ax.imshow(grau, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{dpi} DPI\n{b_cm:.1f}x{h_cm:.1f} cm", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel03_dpi.png"), dpi=120)

    # --- ISO-Praeferenzkurve (schematisch) ---
    schaerfe = np.linspace(0, 1, 200)
    praeferenz = iso_praeferenzkurve(schaerfe)
    optimum = schaerfe[np.argmax(praeferenz)]

    fig6 = plt.figure(figsize=(6, 4))
    plt.plot(schaerfe, praeferenz, color="tab:purple")
    plt.axvline(optimum, color="gray", linestyle="--", linewidth=1)
    plt.text(optimum + 0.02, praeferenz.max() * 0.5, f"Optimum bei\nSchärfe={optimum:.2f}")
    plt.xlabel("Kantenüberhöhung (Schärfe)")
    plt.ylabel("Subjektiv empfundene Bildqualität (schematisch)")
    plt.title("ISO-Präferenzkurve (schematisches Modell)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel03_iso_praeferenz.png"), dpi=120)


if __name__ == "__main__":
    demo()
