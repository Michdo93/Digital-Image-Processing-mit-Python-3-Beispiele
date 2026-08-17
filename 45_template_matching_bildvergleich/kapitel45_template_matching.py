"""
Kapitel 45 - Generisches Template-Matching und Bildvergleich
================================================================
Implementiert die normierte Kreuzkorrelation (Normalized Cross-
Correlation, NCC) von Grund auf und nutzt sie fuer eine gleitende
Fenstersuche (Sliding Window), um ein kleines Template im Testbild
wiederzufinden.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def normierte_kreuzkorrelation(fenster: np.ndarray, template: np.ndarray) -> float:
    """NCC zwischen zwei gleich grossen Ausschnitten: 1.0 bedeutet
    perfekte Uebereinstimmung (bis auf einen linearen Helligkeits-
    /Kontrastfaktor), -1.0 das genaue Gegenteil."""
    f = fenster.astype(np.float64) - fenster.mean()
    t = template.astype(np.float64) - template.mean()
    zaehler = (f * t).sum()
    nenner = np.sqrt((f ** 2).sum() * (t ** 2).sum())
    return zaehler / nenner if nenner > 0 else 0.0


def template_matching(bild: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Schiebt das Template ueber jede moegliche Position im Bild und
    berechnet dort die NCC - liefert eine "NCC-Karte" derselben Groesse
    wie das Suchbild (mit Rand, an dem das Template nicht mehr passt)."""
    Z, S = bild.shape
    th, tw = template.shape
    karte = np.full((Z - th + 1, S - tw + 1), -1.0)
    for z in range(karte.shape[0]):
        for s in range(karte.shape[1]):
            fenster = bild[z:z + th, s:s + tw]
            karte[z, s] = normierte_kreuzkorrelation(fenster, template)
    return karte


if __name__ == "__main__":
    bild = testbild_grau()

    # Template = ein bekannter Ausschnitt des Bildes selbst (Position
    # bewusst bekannt, damit wir den Treffer sofort ueberpruefen koennen)
    tz, ts, th, tw = 40, 60, 32, 32
    template = bild[tz:tz + th, ts:ts + tw]

    karte = template_matching(bild, template)
    z_treffer, s_treffer = np.unravel_index(np.argmax(karte), karte.shape)

    print(f"Bekannte Position: (Zeile={tz}, Spalte={ts})")
    print(f"Gefundene Position: (Zeile={z_treffer}, Spalte={s_treffer}), NCC={karte.max():.3f}")

    fig, achsen = plt.subplots(1, 3, figsize=(13, 4.5))
    achsen[0].imshow(bild, cmap="gray")
    rect = plt.Rectangle((ts, tz), tw, th, edgecolor="red", facecolor="none", linewidth=2)
    achsen[0].add_patch(rect)
    achsen[0].set_title("Suchbild mit Template-Ausschnitt")
    achsen[0].axis("off")

    achsen[1].imshow(template, cmap="gray")
    achsen[1].set_title("Template")
    achsen[1].axis("off")

    im = achsen[2].imshow(karte, cmap="viridis")
    achsen[2].scatter([s_treffer], [z_treffer], marker="x", color="red", s=80)
    achsen[2].set_title("NCC-Karte (Treffer markiert)")
    plt.colorbar(im, ax=achsen[2], fraction=0.046)

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel45_template_matching.png"), dpi=150)
    plt.close()
