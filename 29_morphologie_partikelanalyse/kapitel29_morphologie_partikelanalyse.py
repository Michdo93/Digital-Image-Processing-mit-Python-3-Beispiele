"""
Kapitel 29 - Morphologische Operationen und Partikelanalyse
==============================================================
Ein per Schwellenwert erzeugtes Binaerbild (Kapitel 5) ist selten
perfekt: einzelne Rauschpixel im Hintergrund ("Salt") und kleine
Loecher im Objekt ("Pepper") sind die Regel, nicht die Ausnahme.
Morphologische Operationen reparieren genau das -- rein durch
geometrische Nachbarschaftsregeln, ganz ohne Grauwerte.

Die beiden Grundoperationen lassen sich ueberraschend einfach als
Min- bzw. Max-Filter ueber ein kleines Fenster (Strukturelement)
formulieren:

    Erosion   = Min-Filter  (ein Pixel bleibt nur 1, wenn ALLE
                Nachbarn im Fenster ebenfalls 1 sind)
    Dilatation = Max-Filter (ein Pixel wird 1, wenn MINDESTENS EIN
                Nachbar im Fenster 1 ist)

Opening (Erosion, dann Dilatation) entfernt kleine weisse
Stoerpixel. Closing (Dilatation, dann Erosion) fuellt kleine
schwarze Loecher. Im zweiten Teil des Kapitels zaehlen und
vermessen wir die so bereinigten Objekte per Connected-Component-
Labeling (Partikelanalyse).
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_synthetisch


def erosion(bild_bin: np.ndarray, groesse: int = 3) -> np.ndarray:
    """Erosion ueber ein quadratisches Strukturelement der Groesse
    groesse x groesse: ein Pixel bleibt nur dann 1, wenn ALLE Pixel im
    Fenster um es herum ebenfalls 1 sind (Min-Filter). Schrumpft weisse
    Objekte, entfernt einzelne Stoerpixel komplett."""
    a = groesse // 2
    gepolstert = np.pad(bild_bin, a, mode="constant", constant_values=0)
    Z, S = bild_bin.shape
    ergebnis = np.zeros_like(bild_bin)
    for z in range(Z):
        for s in range(S):
            fenster = gepolstert[z:z + groesse, s:s + groesse]
            ergebnis[z, s] = fenster.min()
    return ergebnis


def dilatation(bild_bin: np.ndarray, groesse: int = 3) -> np.ndarray:
    """Dilatation ueber ein quadratisches Strukturelement der Groesse
    groesse x groesse: ein Pixel wird 1, wenn MINDESTENS EIN Pixel im
    Fenster um es herum 1 ist (Max-Filter). Vergroessert weisse
    Objekte, fuellt kleine Luecken."""
    a = groesse // 2
    gepolstert = np.pad(bild_bin, a, mode="constant", constant_values=0)
    Z, S = bild_bin.shape
    ergebnis = np.zeros_like(bild_bin)
    for z in range(Z):
        for s in range(S):
            fenster = gepolstert[z:z + groesse, s:s + groesse]
            ergebnis[z, s] = fenster.max()
    return ergebnis


def opening(bild_bin: np.ndarray, groesse: int = 3) -> np.ndarray:
    """Opening = Erosion gefolgt von Dilatation. Entfernt kleine weisse
    Stoerpixel (Rauschen), ohne die Groesse groesser Objekte
    nennenswert zu veraendern."""
    return dilatation(erosion(bild_bin, groesse), groesse)


def closing(bild_bin: np.ndarray, groesse: int = 3) -> np.ndarray:
    """Closing = Dilatation gefolgt von Erosion. Fuellt kleine
    schwarze Loecher innerhalb von Objekten, ohne deren Aussenkontur
    nennenswert zu veraendern."""
    return erosion(dilatation(bild_bin, groesse), groesse)


def objekte_markieren(bild_bin: np.ndarray):
    """Connected-Component-Labeling per Flood-Fill (4er-Nachbarschaft):
    Jedes zusammenhaengende weisse Objekt bekommt eine eigene,
    fortlaufende Nummer (1, 2, 3, ...). Hintergrund bleibt 0.

    Rueckgabe: (labels, anzahl) -- labels ist eine Matrix gleicher
    Groesse wie bild_bin, anzahl die Gesamtzahl gefundener Objekte."""
    Z, S = bild_bin.shape
    labels = np.zeros((Z, S), dtype=int)
    aktuelles_label = 0

    for z in range(Z):
        for s in range(S):
            if bild_bin[z, s] == 1 and labels[z, s] == 0:
                aktuelles_label += 1
                # Flood-Fill ausgehend von (z, s): alle 4er-Nachbarn
                # mit Wert 1 bekommen dasselbe Label
                stapel = [(z, s)]
                labels[z, s] = aktuelles_label
                while stapel:
                    zz, ss = stapel.pop()
                    for dz, ds in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nz, ns = zz + dz, ss + ds
                        if (0 <= nz < Z and 0 <= ns < S
                                and bild_bin[nz, ns] == 1 and labels[nz, ns] == 0):
                            labels[nz, ns] = aktuelles_label
                            stapel.append((nz, ns))
    return labels, aktuelles_label


def objektgroessen(labels: np.ndarray, anzahl: int) -> list:
    """Zaehlt fuer jedes Label (1..anzahl) die Anzahl der Pixel --
    die Flaeche jedes einzelnen Objekts in Pixeln."""
    return [int(np.sum(labels == i)) for i in range(1, anzahl + 1)]


def footprint_scheibe(radius: int) -> np.ndarray:
    """Erzeugt ein scheibenfoermiges (kreisrundes) Strukturelement statt
    des bisherigen Quadrats - alle Pixel innerhalb von `radius` um den
    Mittelpunkt sind 1. Ein scheibenfoermiges Strukturelement behandelt
    alle Richtungen gleich (isotrop); ein Quadrat bevorzugt Ecken
    (Diagonalen sind bei einem Quadrat effektiv "weiter weg" als bei
    einer echten Scheibe)."""
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return (x ** 2 + y ** 2 <= radius ** 2).astype(np.uint8)


def footprint_kreuz(radius: int) -> np.ndarray:
    """Erzeugt ein kreuzfoermiges Strukturelement (nur die 4er-Nachbarschaft
    entlang Zeile/Spalte, keine Diagonalen) - die sparsamste gebraeuchliche
    Form, oft genutzt, wenn Diagonalverbindungen explizit NICHT als
    zusammenhaengend gelten sollen."""
    groesse = 2 * radius + 1
    fp = np.zeros((groesse, groesse), dtype=np.uint8)
    fp[radius, :] = 1
    fp[:, radius] = 1
    return fp


def erosion_footprint(bild_bin: np.ndarray, footprint: np.ndarray) -> np.ndarray:
    """Wie erosion(), aber mit einem beliebig geformten Strukturelement
    (footprint) statt eines festen Quadrats - Nullen im Footprint werden
    beim Min-Filter einfach ignoriert."""
    fz, fs = footprint.shape
    az, as_ = fz // 2, fs // 2
    gepolstert = np.pad(bild_bin, ((az, az), (as_, as_)), mode="constant", constant_values=0)
    Z, S = bild_bin.shape
    ergebnis = np.zeros_like(bild_bin)
    maske = footprint.astype(bool)
    for z in range(Z):
        for s in range(S):
            fenster = gepolstert[z:z + fz, s:s + fs]
            ergebnis[z, s] = fenster[maske].min()
    return ergebnis


def dilatation_footprint(bild_bin: np.ndarray, footprint: np.ndarray) -> np.ndarray:
    """Wie dilatation(), aber mit beliebigem Footprint (siehe erosion_footprint)."""
    fz, fs = footprint.shape
    az, as_ = fz // 2, fs // 2
    gepolstert = np.pad(bild_bin, ((az, az), (as_, as_)), mode="constant", constant_values=0)
    Z, S = bild_bin.shape
    ergebnis = np.zeros_like(bild_bin)
    maske = footprint.astype(bool)
    for z in range(Z):
        for s in range(S):
            fenster = gepolstert[z:z + fz, s:s + fs]
            ergebnis[z, s] = fenster[maske].max()
    return ergebnis


def isotopic_opening(bild_bin: np.ndarray, radius: int = 2) -> np.ndarray:
    """'Isotopic' Opening: Opening mit einer Scheibe statt einem Quadrat
    als Strukturelement - das Ergebnis behandelt alle Richtungen gleich
    (rotationsunabhaengiger) als das quadratische Opening von oben."""
    fp = footprint_scheibe(radius)
    return dilatation_footprint(erosion_footprint(bild_bin, fp), fp)


def isotopic_closing(bild_bin: np.ndarray, radius: int = 2) -> np.ndarray:
    """'Isotopic' Closing - analog zu isotopic_opening, mit Scheiben-Footprint."""
    fp = footprint_scheibe(radius)
    return erosion_footprint(dilatation_footprint(bild_bin, fp), fp)


def convex_hull_punkte(bild_bin: np.ndarray) -> np.ndarray:
    """Berechnet die konvexe Huelle aller weissen Pixel per Andrew's
    Monotone-Chain-Algorithmus (O(n log n)) und liefert die
    Eckpunkt-Koordinaten der Huelle zurueck (als (x,y)-Paare)."""
    ys, xs = np.nonzero(bild_bin)
    punkte = sorted(set(zip(xs.tolist(), ys.tolist())))
    if len(punkte) < 3:
        return np.array(punkte)

    def kreuzprodukt(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    unten = []
    for p in punkte:
        while len(unten) >= 2 and kreuzprodukt(unten[-2], unten[-1], p) <= 0:
            unten.pop()
        unten.append(p)

    oben = []
    for p in reversed(punkte):
        while len(oben) >= 2 and kreuzprodukt(oben[-2], oben[-1], p) <= 0:
            oben.pop()
        oben.append(p)

    return np.array(unten[:-1] + oben[:-1])


def convex_hull_maske(bild_bin: np.ndarray) -> np.ndarray:
    """Fuellt die konvexe Huelle als Binaermaske (statt nur der
    Eckpunkte) - nuetzlich, um sie direkt mit dem Original zu
    vergleichen oder als Fensterbereich fuer weitere Verarbeitung zu
    verwenden."""
    huelle = convex_hull_punkte(bild_bin)
    if len(huelle) < 3:
        return bild_bin.copy()
    Z, S = bild_bin.shape
    yy, xx = np.mgrid[0:Z, 0:S]
    maske = np.ones((Z, S), dtype=bool)
    n = len(huelle)
    for i in range(n):
        x1, y1 = huelle[i]
        x2, y2 = huelle[(i + 1) % n]
        seite = (x2 - x1) * (yy - y1) - (y2 - y1) * (xx - x1)
        # Referenzpunkt: Schwerpunkt der Huelle, muss auf derselben Seite liegen
        cx, cy = huelle[:, 0].mean(), huelle[:, 1].mean()
        referenz = (x2 - x1) * (cy - y1) - (y2 - y1) * (cx - x1)
        if referenz >= 0:
            maske &= (seite >= 0)
        else:
            maske &= (seite <= 0)
    return maske.astype(bild_bin.dtype)


def kleine_objekte_entfernen(bild_bin: np.ndarray, min_flaeche: int = 20) -> np.ndarray:
    """Entfernt zusammenhaengende weisse Objekte, deren Flaeche unter
    min_flaeche liegt - eine direkte, flaechenbasierte Alternative zum
    Opening: statt eines fest gewaehlten Strukturelement-Radius gibt
    man hier direkt die minimale erlaubte Objektgroesse in Pixeln an."""
    labels, anzahl = objekte_markieren(bild_bin)
    ergebnis = bild_bin.copy()
    for label in range(1, anzahl + 1):
        maske = labels == label
        if maske.sum() < min_flaeche:
            ergebnis[maske] = 0
    return ergebnis


def kleine_loecher_entfernen(bild_bin: np.ndarray, min_flaeche: int = 20) -> np.ndarray:
    """Entfernt kleine schwarze Löcher innerhalb von Objekten: invertiert
    das Bild, entfernt darauf kleine (jetzt weisse) Objekte, invertiert
    zurueck. Löcher, die mit dem Bildrand verbunden sind (= Hintergrund
    selbst), bleiben unangetastet."""
    hintergrund_invertiert = 1 - bild_bin
    labels, anzahl = objekte_markieren(hintergrund_invertiert)
    # Label(s), die den Bildrand beruehren, gehoeren zum echten Hintergrund
    rand_labels = set(labels[0, :]) | set(labels[-1, :]) | set(labels[:, 0]) | set(labels[:, -1])
    ergebnis = bild_bin.copy()
    for label in range(1, anzahl + 1):
        if label in rand_labels:
            continue
        maske = labels == label
        if maske.sum() < min_flaeche:
            ergebnis[maske] = 1  # Loch auffuellen
    return ergebnis


def flaechen_opening(bild_bin: np.ndarray, min_flaeche: int) -> np.ndarray:
    """Area Opening: Alias fuer kleine_objekte_entfernen -- entfernt
    helle Regionen unterhalb einer Flaechenschwelle."""
    return kleine_objekte_entfernen(bild_bin, min_flaeche)


def flaechen_closing(bild_bin: np.ndarray, min_flaeche: int) -> np.ndarray:
    """Area Closing: Alias fuer kleine_loecher_entfernen -- fuellt
    dunkle Regionen (Löcher) unterhalb einer Flaechenschwelle."""
    return kleine_loecher_entfernen(bild_bin, min_flaeche)


def durchmesser_opening(bild_bin: np.ndarray, min_durchmesser: int) -> np.ndarray:
    """Diameter Opening: entfernt Objekte, deren Bounding-Box-Diagonale
    (als einfache Naeherung des Objektdurchmessers) unter
    min_durchmesser liegt - im Unterschied zum Area Opening zaehlt hier
    nicht die Flaeche, sondern die raeumliche Ausdehnung. Ein langer,
    duenner Strich kann so trotz kleiner Flaeche erhalten bleiben,
    waehrend ein kompakter, aber ebenso kleiner Fleck entfernt wird."""
    labels, anzahl = objekte_markieren(bild_bin)
    ergebnis = bild_bin.copy()
    for label in range(1, anzahl + 1):
        zz, ss = np.nonzero(labels == label)
        durchmesser = np.hypot(zz.max() - zz.min(), ss.max() - ss.min())
        if durchmesser < min_durchmesser:
            ergebnis[labels == label] = 0
    return ergebnis


def lokale_maxima_minima(bild: np.ndarray, radius: int = 2):
    """Findet lokale Maxima bzw. Minima eines Grauwertbildes: ein Pixel
    ist ein lokales Maximum (Minimum), wenn es in seiner Nachbarschaft
    (Scheibe mit gegebenem Radius) den groessten (kleinsten) Wert
    besitzt. Grundlage z.B. fuer die Marker-Suche beim Watershed
    (Kapitel 32)."""
    fp = footprint_scheibe(radius)
    fz, fs = fp.shape
    az, as_ = fz // 2, fs // 2
    gepolstert = np.pad(bild, ((az, az), (as_, as_)), mode="edge")
    Z, S = bild.shape
    maxima = np.zeros((Z, S), dtype=bool)
    minima = np.zeros((Z, S), dtype=bool)
    maske = fp.astype(bool)
    for z in range(Z):
        for s in range(S):
            fenster = gepolstert[z:z + fz, s:s + fs][maske]
            wert = bild[z, s]
            maxima[z, s] = wert == fenster.max()
            minima[z, s] = wert == fenster.min()
    return maxima, minima


def region_properties_tabelle(labels: np.ndarray, anzahl: int):
    """Berechnet fuer jedes markierte Objekt Flaeche, Schwerpunkt,
    Bounding-Box und Exzentrizitaet (ueber die Hauptachsentransformation
    aus Kapitel 41) und stellt das Ergebnis als pandas-DataFrame dar -
    deutlich komfortabler auszuwerten/filtern/sortieren als eine lose
    Liste von Zahlen."""
    import pandas as pd

    zeilen = []
    for label in range(1, anzahl + 1):
        zz, ss = np.nonzero(labels == label)
        flaeche = len(zz)
        schwerpunkt_z, schwerpunkt_s = zz.mean(), ss.mean()

        zz_z = zz - schwerpunkt_z
        ss_z = ss - schwerpunkt_s
        cov = np.array([[np.mean(zz_z ** 2), np.mean(zz_z * ss_z)],
                         [np.mean(zz_z * ss_z), np.mean(ss_z ** 2)]])
        eigenwerte = np.linalg.eigvalsh(cov)
        exzentrizitaet = np.sqrt(1 - eigenwerte[0] / eigenwerte[1]) if eigenwerte[1] > 0 else 0.0

        zeilen.append({
            "label": label,
            "flaeche": flaeche,
            "schwerpunkt_zeile": round(schwerpunkt_z, 1),
            "schwerpunkt_spalte": round(schwerpunkt_s, 1),
            "bbox_hoehe": zz.max() - zz.min() + 1,
            "bbox_breite": ss.max() - ss.min() + 1,
            "exzentrizitaet": round(float(exzentrizitaet), 3),
        })
    return pd.DataFrame(zeilen)


def demo():
    # --- Synthetisches, verrauschtes Binaerbild erzeugen ---
    bild = testbild_synthetisch(128)
    kreis_bin = (bild > 0.85).astype(int)  # isoliert nur den Kreis aus Testbild 1

    rng = np.random.default_rng(42)
    verrauscht = kreis_bin.copy()

    # Salt-Rauschen: 30 einzelne weisse Stoerpixel im Hintergrund
    salz_z = rng.integers(0, 128, size=30)
    salz_s = rng.integers(0, 128, size=30)
    verrauscht[salz_z, salz_s] = 1

    # Pepper-Rauschen: 15 einzelne schwarze Loecher im Objekt
    objekt_koords = np.argwhere(kreis_bin == 1)
    pfeffer_idx = rng.choice(len(objekt_koords), size=15, replace=False)
    for idx in pfeffer_idx:
        z, s = objekt_koords[idx]
        verrauscht[z, s] = 0

    print(f"Weisse Pixel vor Bereinigung: {verrauscht.sum()}")

    # --- Opening entfernt Salt-Rauschen, Closing fuellt Pepper-Loecher ---
    geoeffnet = opening(verrauscht, groesse=3)
    geschlossen = closing(geoeffnet, groesse=3)

    print(f"Weisse Pixel nach Opening:    {geoeffnet.sum()}")
    print(f"Weisse Pixel nach Closing:    {geschlossen.sum()}")

    fig1, achsen1 = plt.subplots(1, 3, figsize=(9, 3.2))
    for a, b, titel in zip(
        achsen1,
        [verrauscht, geoeffnet, geschlossen],
        ["Verrauscht\n(Salt + Pepper)", "Nach Opening\n(Salt entfernt)",
         "Nach Closing\n(Pepper gefuellt)"],
    ):
        a.imshow(b, cmap="gray")
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel29_morphologie.png"), dpi=120)

    # --- Partikelanalyse: bereinigtes Bild in Objekte zerlegen ---
    labels, anzahl = objekte_markieren(geschlossen)
    groessen = objektgroessen(labels, anzahl)

    print(f"\nAnzahl gefundener Objekte: {anzahl}")
    print(f"Objektgroessen (Pixel):    {groessen}")

    labels_dargestellt = np.ma.masked_where(labels == 0, labels)
    cmap_labels = plt.get_cmap("tab20").copy()
    cmap_labels.set_bad(color="black")

    fig2, achsen2 = plt.subplots(1, 2, figsize=(7, 3.4))
    achsen2[0].imshow(geschlossen, cmap="gray")
    achsen2[0].set_title("Bereinigtes Binärbild")
    achsen2[1].imshow(labels_dargestellt, cmap=cmap_labels)
    achsen2[1].set_title(f"{anzahl} markierte(s) Objekt(e)")
    for a in achsen2:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel29_partikelanalyse.png"), dpi=120)

    print("Kapitel 29 Demo abgeschlossen, Grafiken gespeichert.")

    # --- Footprints: Quadrat vs. Scheibe vs. Kreuz ---
    fp_scheibe = footprint_scheibe(5)
    fp_kreuz = footprint_kreuz(5)
    fp_quadrat = np.ones((11, 11), dtype=np.uint8)

    fig3, achsen3 = plt.subplots(1, 3, figsize=(8, 3))
    for a, fp, titel in zip(achsen3, [fp_quadrat, fp_scheibe, fp_kreuz],
                             ["Quadrat", "Scheibe (isotrop)", "Kreuz"]):
        a.imshow(fp, cmap="gray")
        a.set_title(titel, fontsize=10)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel29_footprints.png"), dpi=120)

    # --- Isotopic Opening/Closing vs. quadratisches Opening/Closing ---
    iso_geoeffnet = isotopic_opening(verrauscht, radius=2)
    iso_geschlossen = isotopic_closing(verrauscht, radius=2)

    fig4, achsen4 = plt.subplots(1, 4, figsize=(11, 3.2))
    for a, b, titel in zip(
        achsen4, [geoeffnet, iso_geoeffnet, geschlossen, iso_geschlossen],
        ["Opening\n(Quadrat)", "Isotopic Opening\n(Scheibe)",
         "Closing\n(Quadrat)", "Isotopic Closing\n(Scheibe)"],
    ):
        a.imshow(b, cmap="gray")
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel29_isotopic.png"), dpi=120)

    # --- Convex Hull ---
    huelle_maske = convex_hull_maske(kreis_bin)
    huelle_punkte = convex_hull_punkte(kreis_bin)

    fig5, achse5 = plt.subplots(figsize=(4, 4))
    achse5.imshow(kreis_bin, cmap="gray")
    huelle_geschlossen = np.vstack([huelle_punkte, huelle_punkte[0]])
    achse5.plot(huelle_geschlossen[:, 0], huelle_geschlossen[:, 1], "r-", linewidth=1.5)
    achse5.set_title(f"Convex Hull ({len(huelle_punkte)} Eckpunkte)", fontsize=10)
    achse5.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel29_convex_hull.png"), dpi=120)

    # --- Flaechen-/Durchmesser-Opening und kleine Loecher entfernen ---
    klein_weg = kleine_objekte_entfernen(verrauscht, min_flaeche=10)
    loch_weg = kleine_loecher_entfernen(verrauscht, min_flaeche=10)

    fig6, achsen6 = plt.subplots(1, 3, figsize=(9, 3.2))
    for a, b, titel in zip(achsen6, [verrauscht, klein_weg, loch_weg],
                            ["Verrauscht", "Kleine Objekte\nentfernt (Area Opening)",
                             "Kleine Löcher\ngefüllt (Area Closing)"]):
        a.imshow(b, cmap="gray")
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel29_flaechen_operationen.png"), dpi=120)

    # --- Region Properties als Tabelle (pandas) ---
    labels_klein, anzahl_klein = objekte_markieren(geschlossen)
    tabelle = region_properties_tabelle(labels_klein, anzahl_klein)
    print("\nRegion-Properties-Tabelle (pandas):")
    print(tabelle.to_string(index=False))


if __name__ == "__main__":
    demo()
