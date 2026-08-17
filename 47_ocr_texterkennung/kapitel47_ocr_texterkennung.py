"""
Kapitel 47 - Optische Zeichenerkennung (OCR) als Anwendungsfall der Mustererkennung
=======================================================================================
Baut eine minimale OCR-Pipeline aus bereits bekannten Bausteinen: Otsu-
Schwellwert (Kapitel 5) zur Binarisierung, spaltenweise Luecken zur
Zeichensegmentierung, und Minimum-Distanz-Klassifikation (Kapitel 42)
gegen einfache Rasterschriftarten-Templates fuer die Erkennung.
"""
import os
import numpy as np
import matplotlib.pyplot as plt


# Sehr einfache 5x7-Pixel-Rastervorlagen fuer drei Ziffern - genug, um
# das Prinzip zu zeigen, ohne eine vollstaendige Schriftart einzubinden.
TEMPLATES = {
    "0": np.array([
        [0, 1, 1, 1, 0],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 1, 1],
        [1, 0, 1, 0, 1],
        [1, 1, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [0, 1, 1, 1, 0],
    ]),
    "1": np.array([
        [0, 0, 1, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
    ]),
    "7": np.array([
        [1, 1, 1, 1, 1],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 1, 0, 0, 0],
    ]),
}


def otsu_schwellwert(bild: np.ndarray) -> float:
    """Otsu-Verfahren (siehe Kapitel 5): findet den Schwellwert, der die
    Zwischenklassen-Varianz von Vorder- und Hintergrund maximiert."""
    histogramm, bins = np.histogram(bild, bins=256, range=(0, 1))
    gesamt = bild.size
    beste_varianz, bester_schwellwert = -1, 0
    summe_gesamt = np.dot(np.arange(256), histogramm)
    summe_hg, anzahl_hg = 0.0, 0
    for t in range(256):
        anzahl_hg += histogramm[t]
        if anzahl_hg == 0:
            continue
        anzahl_vg = gesamt - anzahl_hg
        if anzahl_vg == 0:
            break
        summe_hg += t * histogramm[t]
        mittel_hg = summe_hg / anzahl_hg
        mittel_vg = (summe_gesamt - summe_hg) / anzahl_vg
        varianz = anzahl_hg * anzahl_vg * (mittel_hg - mittel_vg) ** 2
        if varianz > beste_varianz:
            beste_varianz, bester_schwellwert = varianz, t
    return bester_schwellwert / 255


def zeichen_segmentieren(binaerbild: np.ndarray, min_breite: int = 5):
    """Sucht spaltenweise Luecken (komplett weisse Spalten) zwischen den
    Zeichen und schneidet daran das Bild in einzelne Zeichenboxen.

    Einzelne Stoerpixel im Hintergrund (z.B. durch Rauschen) koennen
    winzige Phantom-Boxen erzeugen; Boxen unter `min_breite` werden
    deshalb verworfen - ein einfacher, aber wirksamer Robustheitsschritt,
    den auch reale OCR-Pipelines einsetzen."""
    spalten_belegt = binaerbild.sum(axis=0) > 0
    boxen = []
    start = None
    for s, belegt in enumerate(spalten_belegt):
        if belegt and start is None:
            start = s
        elif not belegt and start is not None:
            boxen.append((start, s))
            start = None
    if start is not None:
        boxen.append((start, len(spalten_belegt)))
    return [(a, b) for (a, b) in boxen if (b - a) >= min_breite]


def auf_rastergroesse_bringen(ausschnitt: np.ndarray, groesse=(7, 5)) -> np.ndarray:
    """Bringt einen Zeichenausschnitt per Nearest-Neighbour auf die
    Rastergroesse der Templates (siehe Kapitel 7, Geometrische
    Transformationen)."""
    Z, S = ausschnitt.shape
    zh, zw = groesse
    z_idx = (np.arange(zh) * Z / zh).astype(int).clip(0, Z - 1)
    s_idx = (np.arange(zw) * S / zw).astype(int).clip(0, S - 1)
    return ausschnitt[np.ix_(z_idx, s_idx)]


def minimum_distanz_klassifikation(zeichen: np.ndarray, templates: dict) -> str:
    """Minimum-Distanz-Klassifikation (siehe Kapitel 42): ordnet dem
    Zeichen die Ziffer mit dem geringsten euklidischen Abstand zu."""
    beste_ziffer, beste_distanz = None, np.inf
    for ziffer, vorlage in templates.items():
        distanz = np.sqrt(((zeichen - vorlage) ** 2).sum())
        if distanz < beste_distanz:
            beste_distanz, beste_ziffer = distanz, ziffer
    return beste_ziffer


def erzeuge_testzeile(text: str, luecke: int = 2) -> np.ndarray:
    """Baut aus den Templates eine zusammenhaengende Textzeile mit
    Luecken zwischen den Zeichen, um die Segmentierung zu testen."""
    hoehe = 7
    teile = []
    for zeichen in text:
        teile.append(TEMPLATES[zeichen])
        teile.append(np.zeros((hoehe, luecke)))
    return np.hstack(teile[:-1])


if __name__ == "__main__":
    text = "107"
    zeile = erzeuge_testzeile(text)

    # Hochskalieren und leicht verrauschen, damit Otsu ueberhaupt etwas
    # zu tun hat (echte gescannte Zeichen sind nie perfekt binaer)
    faktor = 6
    graustufen = np.kron(zeile, np.ones((faktor, faktor)))
    rauschen = np.random.default_rng(0).normal(0, 0.05, graustufen.shape)
    grau_verrauscht = np.clip(graustufen * 0.9 + 0.05 + rauschen, 0, 1)

    schwelle = otsu_schwellwert(grau_verrauscht)
    binaer = (grau_verrauscht > schwelle).astype(int)

    boxen = zeichen_segmentieren(binaer)
    erkannter_text = ""
    for (start, ende) in boxen:
        ausschnitt = binaer[:, start:ende]
        genormt = auf_rastergroesse_bringen(ausschnitt)
        erkannter_text += minimum_distanz_klassifikation(genormt, TEMPLATES)

    print(f"Otsu-Schwellwert: {schwelle:.3f}")
    print(f"Erwarteter Text:  {text}")
    print(f"Erkannter Text:   {erkannter_text}")

    fig, achsen = plt.subplots(3, 1, figsize=(6, 5))
    achsen[0].imshow(grau_verrauscht, cmap="gray")
    achsen[0].set_title("Eingabe (verrauscht)")
    achsen[0].axis("off")

    achsen[1].imshow(binaer, cmap="gray")
    for (start, ende) in boxen:
        achsen[1].axvline(start, color="red", linewidth=0.8)
        achsen[1].axvline(ende, color="red", linewidth=0.8)
    achsen[1].set_title(f"Binarisiert (Otsu, Schwelle={schwelle:.2f}) mit Segmentgrenzen")
    achsen[1].axis("off")

    achsen[2].text(0.05, 0.5, f"Erkannt: {erkannter_text}", fontsize=20, family="monospace")
    achsen[2].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel47_ocr.png"), dpi=150)
    plt.close()
