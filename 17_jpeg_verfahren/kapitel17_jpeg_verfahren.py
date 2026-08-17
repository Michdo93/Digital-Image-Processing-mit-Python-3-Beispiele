"""
Kapitel 17 - Das JPEG-Verfahren (vereinfacht)
========================================================================
Dieses letzte Kapitel baut eine vollständige, verlustbehaftete
Kompressions-Pipeline für Fotos nach dem klassischen JPEG-Prinzip --
und führt dabei mehrere frühere Kapitel zusammen: die diskrete
Kosinus-Transformation (verwandt mit der Fourier-Transformation aus
Kapitel 13), Quantisierung (Kapitel 19), Lauflängen- und
Huffman-Kodierung (Kapitel 22).

Der Einfachheit halber beschränken wir uns auf Graustufenbilder -- die
zusätzliche Farbraumumrechnung (RGB nach YCbCr) und das Subsampling der
Farbkanäle aus dem vollen JPEG-Standard lassen wir hier weg, da unser
Buch durchgehend mit Graustufenbildern arbeitet. Das Kernprinzip --
Block-DCT, Quantisierung, Zickzack-Auslesen, Entropiekodierung -- bleibt
identisch.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "22_bewegtbildcodierung"))
from kapitel22_entropiekodierung import huffman_code  # Huffman-Baum aus Kapitel 22
from gdv_utils.testbild import testbild_grau, zu_uint8


# ------------------------------------------------------------------
# Schritt 1: Diskrete Kosinus-Transformation (DCT) für 8x8-Blöcke
# ------------------------------------------------------------------

def dct_basis_matrix(groesse: int = 8) -> np.ndarray:
    """Erzeugt die orthonormale DCT-II-Basismatrix C der Größe
    groesse x groesse. Die 2D-DCT eines Blocks B ergibt sich dann
    einfach als C @ B @ C.T, die inverse Transformation als
    C.T @ D @ C (da C orthonormal ist, gilt C^{-1} = C.T)."""
    n = groesse
    C = np.zeros((n, n))
    for k in range(n):
        alpha = np.sqrt(1.0 / n) if k == 0 else np.sqrt(2.0 / n)
        for m in range(n):
            C[k, m] = alpha * np.cos((2 * m + 1) * k * np.pi / (2 * n))
    return C


_C8 = dct_basis_matrix(8)


def dct_2d(block: np.ndarray) -> np.ndarray:
    return _C8 @ block @ _C8.T


def idct_2d(block: np.ndarray) -> np.ndarray:
    return _C8.T @ block @ _C8


# ------------------------------------------------------------------
# Schritt 2: Quantisierung (die klassische JPEG-Luminanz-Tabelle)
# ------------------------------------------------------------------

JPEG_QUANTISIERUNG = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float64)


def quantisierungstabelle(qualitaet: int) -> np.ndarray:
    """Skaliert die Standard-Quantisierungstabelle je nach gewünschter
    Qualität (1 = sehr grob/stark komprimiert, 100 = kaum Verlust)."""
    qualitaet = np.clip(qualitaet, 1, 100)
    if qualitaet < 50:
        skala = 5000.0 / qualitaet
    else:
        skala = 200.0 - 2 * qualitaet
    tabelle = np.floor((JPEG_QUANTISIERUNG * skala + 50) / 100)
    return np.clip(tabelle, 1, 255)


# ------------------------------------------------------------------
# Schritt 3: Zickzack-Auslesen (sortiert Koeffizienten nach Frequenz)
# ------------------------------------------------------------------

def zickzack_indizes(groesse: int = 8) -> list:
    """Erzeugt die Diagonalen-Reihenfolge, in der ein 8x8-Block
    ausgelesen wird -- niedrige Frequenzen (oben links) zuerst, hohe
    Frequenzen (unten rechts) zuletzt. Aufeinanderfolgende Werte sind
    dadurch meist sehr aehnlich (oft Null), was die anschliessende
    Lauflaengenkodierung deutlich effizienter macht."""
    indizes = [(i, j) for i in range(groesse) for j in range(groesse)]
    indizes.sort(key=lambda ij: (ij[0] + ij[1], ij[1] if (ij[0] + ij[1]) % 2 else -ij[1]))
    return indizes


_ZICKZACK = zickzack_indizes(8)


def zickzack_auslesen(block: np.ndarray) -> np.ndarray:
    return np.array([block[i, j] for (i, j) in _ZICKZACK])


def zickzack_einlesen(werte: np.ndarray) -> np.ndarray:
    block = np.zeros((8, 8))
    for wert, (i, j) in zip(werte, _ZICKZACK):
        block[i, j] = wert
    return block


# ------------------------------------------------------------------
# Schritt 4: Lauflängen- + Huffman-Kodierung der AC-Koeffizienten
# ------------------------------------------------------------------

def lauflaenge_kodieren(zickzack_werte: np.ndarray) -> list:
    """Kodiert die (meist vielen Null-)AC-Koeffizienten als Liste von
    (Anzahl_Nullen_davor, Wert)-Paaren -- ein Paar (0, 0) markiert das
    Ende des Blocks (End-of-Block, EOB)."""
    paare = []
    nullen = 0
    for wert in zickzack_werte:
        if wert == 0:
            nullen += 1
        else:
            paare.append((nullen, int(wert)))
            nullen = 0
    paare.append((0, 0))  # End-of-Block
    return paare


def lauflaenge_dekodieren(paare: list, laenge: int = 63) -> np.ndarray:
    werte = []
    for (nullen, wert) in paare:
        if (nullen, wert) == (0, 0) and len(werte) > 0:
            break
        werte.extend([0] * nullen)
        werte.append(wert)
    werte.extend([0] * (laenge - len(werte)))
    return np.array(werte[:laenge])


# ------------------------------------------------------------------
# Gesamte Pipeline: Bild -> komprimierte Darstellung -> Bild
# ------------------------------------------------------------------

def bild_in_bloecke(bild_uint8: np.ndarray) -> tuple:
    """Zerlegt ein (auf ein Vielfaches von 8 aufgefülltes) Bild in eine
    Liste von 8x8-Blöcken, level-verschoben um -128 (JPEG-Konvention:
    Werte um 0 zentrieren, bevor die DCT angewendet wird)."""
    Z, S = bild_uint8.shape
    Zp = int(np.ceil(Z / 8) * 8)
    Sp = int(np.ceil(S / 8) * 8)
    gepolstert = np.zeros((Zp, Sp), dtype=np.float64)
    gepolstert[:Z, :S] = bild_uint8
    bloecke = []
    for z in range(0, Zp, 8):
        for s in range(0, Sp, 8):
            bloecke.append(gepolstert[z:z + 8, s:s + 8] - 128.0)
    return bloecke, (Z, S, Zp, Sp)


def jpeg_kodieren(bild_uint8: np.ndarray, qualitaet: int = 50) -> dict:
    """Führt die komplette Kodier-Pipeline aus: DCT -> Quantisierung ->
    Zickzack -> Lauflängenkodierung -> Huffman-Kodierung von DC-Deltas
    und AC-(Lauf,Wert)-Symbolen."""
    q_tabelle = quantisierungstabelle(qualitaet)
    bloecke, geometrie = bild_in_bloecke(bild_uint8)

    dc_werte = []
    ac_paare_liste = []
    for block in bloecke:
        koeffizienten = dct_2d(block)
        quantisiert = np.round(koeffizienten / q_tabelle)
        zz = zickzack_auslesen(quantisiert)
        dc_werte.append(int(zz[0]))
        ac_paare_liste.append(lauflaenge_kodieren(zz[1:]))

    # DC-Werte werden nur als Differenz zum vorherigen Block gespeichert
    # (benachbarte Bloecke haben meist sehr aehnliche Helligkeit)
    dc_deltas = [dc_werte[0]] + [b - a for a, b in zip(dc_werte, dc_werte[1:])]

    dc_haeufigkeiten = _haeufigkeiten(dc_deltas)
    dc_codes = huffman_code(dc_haeufigkeiten)

    alle_ac_symbole = [paar for paare in ac_paare_liste for paar in paare]
    ac_haeufigkeiten = _haeufigkeiten(alle_ac_symbole)
    ac_codes = huffman_code(ac_haeufigkeiten)

    dc_bits = sum(len(dc_codes[d]) for d in dc_deltas)
    ac_bits = sum(len(ac_codes[p]) for paare in ac_paare_liste for p in paare)

    return {
        "dc_deltas": dc_deltas, "ac_paare_liste": ac_paare_liste,
        "dc_codes": dc_codes, "ac_codes": ac_codes,
        "geometrie": geometrie, "q_tabelle": q_tabelle,
        "gesamtbits": dc_bits + ac_bits,
    }


def _haeufigkeiten(werte: list) -> dict:
    einzigartig = {}
    for w in werte:
        einzigartig[w] = einzigartig.get(w, 0) + 1
    return einzigartig


def jpeg_dekodieren(kodiert: dict) -> np.ndarray:
    """Kehrt die komplette Pipeline um: DC-Deltas aufsummieren, AC-Paare
    zurueck in Koeffizienten, Dequantisierung, inverse DCT, Bloecke
    wieder zu einem Bild zusammensetzen."""
    q_tabelle = kodiert["q_tabelle"]
    Z, S, Zp, Sp = kodiert["geometrie"]

    dc_werte = np.cumsum(kodiert["dc_deltas"])
    bild = np.zeros((Zp, Sp))
    index = 0
    for z in range(0, Zp, 8):
        for s in range(0, Sp, 8):
            zz = np.zeros(64)
            zz[0] = dc_werte[index]
            zz[1:] = lauflaenge_dekodieren(kodiert["ac_paare_liste"][index])
            quantisiert = zickzack_einlesen(zz)
            koeffizienten = quantisiert * q_tabelle
            block = idct_2d(koeffizienten) + 128.0
            bild[z:z + 8, s:s + 8] = block
            index += 1

    return np.clip(bild[:Z, :S], 0, 255).astype(np.uint8)


def psnr(original: np.ndarray, rekonstruiert: np.ndarray) -> float:
    """Peak-Signal-to-Noise-Ratio in dB -- Standardmass fuer den
    sichtbaren Qualitaetsverlust bei verlustbehafteter Kompression."""
    mse = np.mean((original.astype(np.float64) - rekonstruiert.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10((255.0 ** 2) / mse))


def demo():
    bild = zu_uint8(testbild_grau(128))

    qualitaeten = [10, 50, 90]
    fig, achsen = plt.subplots(1, len(qualitaeten) + 1, figsize=(12, 3.4))
    achsen[0].imshow(bild, cmap="gray", vmin=0, vmax=255)
    achsen[0].set_title("Original\n(8 Bit/Pixel)")
    achsen[0].axis("off")

    for ax, q in zip(achsen[1:], qualitaeten):
        kodiert = jpeg_kodieren(bild, qualitaet=q)
        rekonstruiert = jpeg_dekodieren(kodiert)
        kompression = (bild.size * 8) / kodiert["gesamtbits"]
        guete = psnr(bild, rekonstruiert)

        ax.imshow(rekonstruiert, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"Qualität {q}\n{kompression:.1f}x, {guete:.1f} dB PSNR", fontsize=9)
        ax.axis("off")

        print(f"Qualität {q}: Kompressionsfaktor {kompression:.2f}x, PSNR {guete:.2f} dB")

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel17_jpeg_qualitaetsstufen.png"), dpi=120)

    # --- Einzelner Block: DCT-Koeffizienten und Zickzack-Reihenfolge ---
    bloecke, _ = bild_in_bloecke(bild)
    beispiel_block = bloecke[len(bloecke) // 2]
    koeffizienten = dct_2d(beispiel_block)
    q_tabelle = quantisierungstabelle(50)
    quantisiert = np.round(koeffizienten / q_tabelle)

    fig2, achsen2 = plt.subplots(1, 3, figsize=(9.5, 3.3))
    achsen2[0].imshow(beispiel_block + 128, cmap="gray", vmin=0, vmax=255)
    achsen2[0].set_title("8x8-Block\n(Original)")
    im1 = achsen2[1].imshow(np.log1p(np.abs(koeffizienten)), cmap="viridis")
    achsen2[1].set_title("DCT-Koeffizienten\n(log-skaliert, DC oben links)")
    achsen2[2].imshow(quantisiert, cmap="viridis")
    achsen2[2].set_title("Nach Quantisierung\n(Qualität 50)")
    for a in achsen2:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel17_dct_block.png"), dpi=120)

    anteil_nullen = float((quantisiert == 0).sum()) / quantisiert.size
    print(f"Anteil Null-Koeffizienten in diesem Block nach Quantisierung: {anteil_nullen:.1%}")
    print("Kapitel 17 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
