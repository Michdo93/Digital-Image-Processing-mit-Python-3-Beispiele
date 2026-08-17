"""
Kapitel 30 - Erweiterte Morphologie
========================================================================
Kapitel 29 hat Erosion, Dilatation, Opening und Closing auf Binaerbildern
eingefuehrt. Dieses Kapitel ergaenzt vier fortgeschrittene Bausteine:

1. Die Hit-or-Miss-Transformation: erkennt eine EXAKTE Form (Vorder-
   UND Hintergrund gleichzeitig), z.B. isolierte Einzelpixel oder Ecken.
2. Top-Hat/Bottom-Hat: heben kleine helle bzw. dunkle Strukturen hervor,
   klassisch zur Korrektur ungleichmaessiger Beleuchtung.
3. Morphologische Rekonstruktion: eine kontrollierte, iterierte Dilatation,
   die nie ueber eine Maske hinauswaechst -- Grundlage fuer Loecher-
   Fuellung und das Entfernen von Objekten am Bildrand.
4. Grauwert-Morphologie: dieselben Erosion-/Dilatation-Funktionen aus
   Kapitel 29 wirken unveraendert auch auf Grauwertbilder.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "29_morphologie_partikelanalyse"))
from gdv_utils.testbild import testbild_grau, testbild_synthetisch
from kapitel29_morphologie_partikelanalyse import erosion, dilatation, opening, closing


# ------------------------------------------------------------------
# 1) Hit-or-Miss-Transformation
# ------------------------------------------------------------------

def hit_or_miss(bild_bin: np.ndarray, maske_vordergrund: np.ndarray, maske_hintergrund: np.ndarray) -> np.ndarray:
    """Erkennt exakt die durch maske_vordergrund/maske_hintergrund
    beschriebene Form: ein Pixel wird 1, wenn ALLE 1-Positionen der
    Vordergrundmaske im Bild ebenfalls 1 sind UND ALLE 1-Positionen der
    Hintergrundmaske im Bild 0 sind. Anders als Erosion allein
    beruecksichtigt Hit-or-Miss gleichzeitig Vorder- UND Hintergrund und
    kann so viel spezifischere Muster (z.B. Ecken, Endpunkte, isolierte
    Pixel) erkennen als eine einfache Erosion."""
    Z, S = bild_bin.shape
    kz, ks = maske_vordergrund.shape
    az, as_ = kz // 2, ks // 2
    gepolstert = np.pad(bild_bin, ((az, az), (as_, as_)), mode="constant", constant_values=0)
    ergebnis = np.zeros_like(bild_bin)

    vg_positionen = np.argwhere(maske_vordergrund == 1)
    hg_positionen = np.argwhere(maske_hintergrund == 1)

    for z in range(Z):
        for s in range(S):
            fenster = gepolstert[z:z + kz, s:s + ks]
            passt_vordergrund = all(fenster[i, j] == 1 for i, j in vg_positionen)
            passt_hintergrund = all(fenster[i, j] == 0 for i, j in hg_positionen)
            ergebnis[z, s] = 1 if (passt_vordergrund and passt_hintergrund) else 0
    return ergebnis


def testfigur_ecken(groesse: int = 64) -> np.ndarray:
    """Ein Rechteck mit vier rechten Ecken, ideal zum Testen der
    Ecken-erkennenden Hit-or-Miss-Maske."""
    bild = np.zeros((groesse, groesse), dtype=np.uint8)
    bild[15:50, 15:50] = 1
    return bild


# ------------------------------------------------------------------
# 2) Top-Hat und Bottom-Hat
# ------------------------------------------------------------------

def top_hat(bild: np.ndarray, groesse: int = 9) -> np.ndarray:
    """Original minus Opening: hebt kleine HELLE Strukturen hervor, die
    kleiner als das Strukturelement sind (Opening entfernt sie, die
    Differenz zum Original zeigt also genau diese Strukturen), und
    entfernt gleichzeitig grossflaechige, langsam variierende
    Helligkeitsunterschiede (z.B. ungleichmaessige Beleuchtung)."""
    return bild - opening(bild, groesse)


def bottom_hat(bild: np.ndarray, groesse: int = 9) -> np.ndarray:
    """Closing minus Original: hebt kleine DUNKLE Strukturen hervor."""
    return closing(bild, groesse) - bild


def testbild_ungleichmaessige_beleuchtung(groesse: int = 96) -> np.ndarray:
    """Testbild-Objekte (kleine helle Kreise) ueberlagert mit einem
    langsamen Beleuchtungsgradienten -- typisches Szenario, in dem
    ein einfacher globaler Schwellenwert (Kapitel 5) versagen wuerde."""
    y, x = np.mgrid[0:groesse, 0:groesse].astype(np.float64)
    gradient = 0.5 * (x / groesse)  # von 0 (links) auf 0.5 (rechts) ansteigend
    bild = gradient.copy()

    rng = np.random.default_rng(1)
    for _ in range(12):
        cx, cy = rng.uniform(10, groesse - 10, size=2)
        r = rng.uniform(3, 5)
        kreis = (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2
        bild[kreis] = np.clip(bild[kreis] + 0.35, 0, 1)
    return bild


# ------------------------------------------------------------------
# 3) Morphologische Rekonstruktion
# ------------------------------------------------------------------

def geodaetische_dilatation(marker: np.ndarray, maske: np.ndarray, groesse: int = 3) -> np.ndarray:
    """Ein Dilatationsschritt, der niemals ueber die Maske hinauswaechst
    -- das UND mit der Maske nach jeder normalen Dilatation begrenzt
    das Wachstum kuenstlich."""
    return np.minimum(dilatation(marker, groesse), maske)


def morphologische_rekonstruktion(marker: np.ndarray, maske: np.ndarray, max_iter: int = 200) -> np.ndarray:
    """Wiederholt die geodaetische Dilatation, bis sich nichts mehr
    aendert (Fixpunkt) -- der Marker waechst so weit wie moeglich
    innerhalb der durch die Maske vorgegebenen Grenzen."""
    ergebnis = marker.copy()
    for _ in range(max_iter):
        neu = geodaetische_dilatation(ergebnis, maske)
        if np.array_equal(neu, ergebnis):
            break
        ergebnis = neu
    return ergebnis


def opening_durch_rekonstruktion(bild_bin: np.ndarray, groesse: int = 3) -> np.ndarray:
    """Wie normales Opening, aber die Objektform bleibt exakt erhalten
    (nur komplett entfernte Objekte verschwinden) -- der Marker
    (Erosion) waechst per Rekonstruktion wieder bis zur vollen
    Originalgrenze der ueberlebenden Objekte, statt wie beim normalen
    Opening pauschal mit einer zweiten Dilatation nachbehandelt zu
    werden."""
    marker = erosion(bild_bin, groesse)
    return morphologische_rekonstruktion(marker, bild_bin)


def loecher_fuellen(bild_bin: np.ndarray) -> np.ndarray:
    """Fuellt alle vollstaendig umschlossenen Loecher in Objekten:
    Der Marker ist das Komplement des Bildes, aber nur am Bildrand
    gesetzt (Loecher im Bildinneren bleiben zunaechst 0). Die
    Rekonstruktion dieses Randmarkers gegen das Komplement des Bildes
    breitet sich vom Rand aus ueber den GESAMTEN Hintergrund aus, kann
    aber nicht durch die Objektgrenzen in ein umschlossenes Loch
    hineinwachsen. Das Komplement des Ergebnisses ist daher das
    Originalbild mit gefuellten Loechern."""
    komplement = 1 - bild_bin
    marker = np.zeros_like(bild_bin)
    marker[0, :], marker[-1, :] = komplement[0, :], komplement[-1, :]
    marker[:, 0], marker[:, -1] = komplement[:, 0], komplement[:, -1]

    rekonstruiert = morphologische_rekonstruktion(marker, komplement)
    return 1 - rekonstruiert


def rand_objekte_entfernen(bild_bin: np.ndarray) -> np.ndarray:
    """Entfernt alle Objekte, die den Bildrand beruehren: Der Marker
    enthaelt nur die Randpixel des Originalbildes, die Rekonstruktion
    gegen das Originalbild laesst dann genau die Objekte 'nachwachsen',
    die den Rand beruehren. Die Differenz Original minus Ergebnis
    entfernt diese Randobjekte."""
    marker = np.zeros_like(bild_bin)
    marker[0, :], marker[-1, :] = bild_bin[0, :], bild_bin[-1, :]
    marker[:, 0], marker[:, -1] = bild_bin[:, 0], bild_bin[:, -1]

    randobjekte = morphologische_rekonstruktion(marker, bild_bin)
    return bild_bin - randobjekte


def testfigur_mit_loch_und_randobjekt(groesse: int = 80) -> np.ndarray:
    bild = np.zeros((groesse, groesse), dtype=np.uint8)
    bild[15:55, 15:55] = 1
    bild[28:42, 28:42] = 0  # Loch im Objektinneren
    bild[10:20, groesse - 8:groesse] = 1  # beruehrt den rechten Bildrand
    return bild


def demo():
    # --- 1) Hit-or-Miss: obere-linke-Ecke-Erkennung ---
    figur = testfigur_ecken(64)
    maske_vg = np.array([[0, 0, 0], [0, 1, 1], [0, 1, 1]], dtype=np.uint8)
    maske_hg = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.uint8)
    ecken_gefunden = hit_or_miss(figur, maske_vg, maske_hg)

    fig1, achsen1 = plt.subplots(1, 2, figsize=(6.5, 3.5))
    achsen1[0].imshow(figur, cmap="gray")
    achsen1[0].set_title("Testfigur")
    achsen1[1].imshow(figur, cmap="gray")
    zz, ss = np.nonzero(ecken_gefunden)
    achsen1[1].scatter(ss, zz, color="red", s=60, marker="x")
    achsen1[1].set_title(f"Hit-or-Miss:\noben-links-Ecken ({len(zz)} gefunden)")
    for a in achsen1:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel30_hit_or_miss.png"), dpi=120)

    # --- 2) Top-Hat / Bottom-Hat gegen ungleichmaessige Beleuchtung ---
    beleuchtet = testbild_ungleichmaessige_beleuchtung(96)
    korrigiert = top_hat(beleuchtet, groesse=9)

    fig2, achsen2 = plt.subplots(1, 3, figsize=(9.5, 3.5))
    achsen2[0].imshow(beleuchtet, cmap="gray")
    achsen2[0].set_title("Original\n(ungleichm. Beleuchtung)")
    achsen2[1].imshow(korrigiert, cmap="gray")
    achsen2[1].set_title("Top-Hat\n(Original - Opening)")
    achsen2[2].imshow(korrigiert > 0.2, cmap="gray")
    achsen2[2].set_title("Nach Top-Hat\nfester Schwellenwert 0.2")
    for a in achsen2:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel30_top_hat.png"), dpi=120)

    # --- 3) Morphologische Rekonstruktion: Loecher fuellen, Rand entfernen ---
    figur2 = testfigur_mit_loch_und_randobjekt(80)
    gefuellt = loecher_fuellen(figur2)
    ohne_rand = rand_objekte_entfernen(figur2)

    fig3, achsen3 = plt.subplots(1, 3, figsize=(9.5, 3.5))
    achsen3[0].imshow(figur2, cmap="gray")
    achsen3[0].set_title("Original\n(Loch + Randobjekt)")
    achsen3[1].imshow(gefuellt, cmap="gray")
    achsen3[1].set_title("Loecher gefuellt")
    achsen3[2].imshow(ohne_rand, cmap="gray")
    achsen3[2].set_title("Randobjekt entfernt")
    for a in achsen3:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel30_rekonstruktion.png"), dpi=120)

    # --- 4) Grauwert-Morphologie: dieselben Funktionen, andere Werte ---
    grau = testbild_grau(96)
    grau_erodiert = erosion(grau, groesse=5)
    grau_dilatiert = dilatation(grau, groesse=5)

    fig4, achsen4 = plt.subplots(1, 3, figsize=(9.5, 3.5))
    achsen4[0].imshow(grau, cmap="gray")
    achsen4[0].set_title("Original (Graustufen)")
    achsen4[1].imshow(grau_erodiert, cmap="gray")
    achsen4[1].set_title("Erosion\n(lokales Minimum)")
    achsen4[2].imshow(grau_dilatiert, cmap="gray")
    achsen4[2].set_title("Dilatation\n(lokales Maximum)")
    for a in achsen4:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel30_grauwert_morphologie.png"), dpi=120)

    print(f"Hit-or-Miss: {len(zz)} obere-linke Ecken gefunden (erwartet: 1)")
    print(f"Loch-Pixel vor Fuellung: {int((1 - figur2[28:42, 28:42]).sum())}, "
          f"nach Fuellung: {int((1 - gefuellt[28:42, 28:42]).sum())}")
    print(f"Objektpixel vor Randentfernung: {int(figur2.sum())}, danach: {int(ohne_rand.sum())}")
    print("Kapitel 30 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
