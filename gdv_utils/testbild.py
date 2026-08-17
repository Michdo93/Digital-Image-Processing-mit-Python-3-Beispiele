"""
gdv_utils.testbild
-------------------
Stellt allen Kapiteln zwei einheitliche Testbilder zur Verfuegung.

Testbild 1 -- testbild_synthetisch(): ein rein synthetisches Bild
(Helligkeitsrampe + Kreis + Schachbrettmuster). Es braucht keine
Bilddatei, ist bei jedem Aufruf exakt reproduzierbar und liefert
gezielt scharfe Kanten sowie ein bekanntes Frequenzmuster -- ideal fuer
Kapitel, in denen es auf klar nachvollziehbare Kanten/Frequenzen
ankommt (z.B. Fourier-Transformation, Kap. 8).

Testbild 2 -- testbild_grau(): "ILena.jpg" aus dem Ordner testbilder/,
eine 2007 unter CC BY-SA nachgestellte, komplett frei lizenzierte
Neuaufnahme des klassischen Lena-Testbilds (Fotograf: Roberto
Bittencourt, Modell: Ila Fox), erhaeltlich unter:

    https://commons.wikimedia.org/wiki/File:ILena.jpg

Ist die Datei (aus welchem Grund auch immer) nicht vorhanden, greift
testbild_grau() automatisch und ohne Fehlermeldung auf Testbild 1
(testbild_synthetisch()) zurueck, damit das Repo auch ganz ohne
Download vollstaendig lauffaehig bleibt. Mehr zum Hintergrund in
docs/00_testbilder_und_lena.md.

Werte liegen als float64 im Bereich [0, 1] vor (Konvention "double"
statt uint8 [0,255]).
"""
from __future__ import annotations
import os
import numpy as np

_TESTBILD_ORDNER = os.path.join(os.path.dirname(__file__), "..", "testbilder")
_TESTBILD_DATEI = os.path.join(_TESTBILD_ORDNER, "ILena.jpg")


def _zu_graustufen(bild_rgb_oder_grau: np.ndarray) -> np.ndarray:
    """Wandelt ein geladenes Bild (RGB oder bereits Graustufen) in ein
    double-Graustufenbild [0,1] um, per gewichteter Summe (ITU-R BT.601)."""
    bild = bild_rgb_oder_grau
    if bild.dtype == np.uint8:
        bild = bild.astype(np.float64) / 255.0
    else:
        bild = bild.astype(np.float64)
        if bild.max() > 1.0:
            bild = bild / 255.0
    if bild.ndim == 3:
        r, g, b = bild[..., 0], bild[..., 1], bild[..., 2]
        bild = 0.2989 * r + 0.5870 * g + 0.1140 * b
    return np.clip(bild, 0.0, 1.0)


def _quadratisch_zuschneiden(bild: np.ndarray) -> np.ndarray:
    """Schneidet ein Bild mittig auf ein Quadrat zu."""
    Z, S = bild.shape
    seite = min(Z, S)
    z0 = (Z - seite) // 2
    s0 = (S - seite) // 2
    return bild[z0:z0 + seite, s0:s0 + seite]


def _nearest_neighbour_resize(bild: np.ndarray, groesse: int) -> np.ndarray:
    """Skaliert ein quadratisches Bild per Nearest-Neighbour auf
    groesse x groesse -- ohne scipy/PIL, nur numpy-Indizierung."""
    Z, S = bild.shape
    idx_z = np.clip((np.arange(groesse) * Z / groesse).astype(int), 0, Z - 1)
    idx_s = np.clip((np.arange(groesse) * S / groesse).astype(int), 0, S - 1)
    return bild[np.ix_(idx_z, idx_s)]


def _versuche_echtes_testbild(groesse: int):
    """Versucht, testbilder/ILena.jpg zu laden. Gibt None zurueck, wenn
    die Datei (noch) nicht heruntergeladen wurde."""
    if not os.path.isfile(_TESTBILD_DATEI):
        return None
    try:
        import matplotlib.pyplot as plt
        roh = plt.imread(_TESTBILD_DATEI)
    except Exception:
        return None
    grau = _zu_graustufen(roh)
    grau = _quadratisch_zuschneiden(grau)
    return _nearest_neighbour_resize(grau, groesse)


def testbild_synthetisch(groesse: int = 256) -> np.ndarray:
    """Testbild 1: ein rein synthetisches Ersatzbild mit Kreis,
    Helligkeitsrampe und Schachbrettmuster (Kanten + Frequenzinhalt),
    ganz ohne externe Bilddatei -- immer verfuegbar, immer identisch."""
    n = groesse
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)

    rampe = x / (n - 1)
    cx, cy, r = n / 2, n / 2, n / 4
    kreis = ((x - cx) ** 2 + (y - cy) ** 2) <= r ** 2
    block = 16
    schachbrett = ((x // block).astype(int) + (y // block).astype(int)) % 2

    bild = 0.5 * rampe + 0.3 * schachbrett
    bild[kreis] = 0.9
    return np.clip(bild, 0.0, 1.0)


def testbild_grau(groesse: int = 256) -> np.ndarray:
    """Testbild 2 (Standard-Testbild dieses Buchs): laedt
    testbilder/ILena.jpg, falls vorhanden (siehe Moduldoku), und liefert
    es als Grauwertmatrix [0,1], Groesse x Groesse. Andernfalls Fallback
    auf Testbild 1 (testbild_synthetisch())."""
    echtes_bild = _versuche_echtes_testbild(groesse)
    if echtes_bild is not None:
        return echtes_bild
    return testbild_synthetisch(groesse)


def testbild_paar(groesse: int = 256, verschiebung: int = 8):
    """Erzeugt ein stereoskopisches Bildpaar (linkes/rechtes Bild) durch
    horizontale Verschiebung des Standard-Testbilds."""
    basis = testbild_grau(groesse)
    links = basis.copy()
    rechts = np.roll(basis, shift=verschiebung, axis=1)
    return links, rechts


def zu_uint8(bild: np.ndarray) -> np.ndarray:
    """double [0,1] -> uint8 [0,255]."""
    return np.clip(np.round(bild * 255), 0, 255).astype(np.uint8)


def zu_double(bild: np.ndarray) -> np.ndarray:
    """uint8 [0,255] -> double [0,1]."""
    return bild.astype(np.float64) / 255.0
