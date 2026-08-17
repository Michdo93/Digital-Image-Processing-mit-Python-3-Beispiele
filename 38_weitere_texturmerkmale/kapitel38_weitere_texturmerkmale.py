"""
Kapitel 38 - Ergänzende Texturmerkmale: Entropie und Richtungskorrelation
========================================================================
Kapitel 37 hat mit Energie, Kontrast und Homogenität schon drei
klassische, aus der Grauwert-Co-Occurrence-Matrix (GLCM) abgeleitete
Texturmerkmale eingeführt. Dieses Kapitel ergänzt zwei weitere
statistische Merkmale, die häufig zusätzlich verwendet werden:

1. Die *Entropie* -- ein Mass fuer die "Unordnung" der Grauwertkombi-
   nationen (hoch bei gleichverteilten, unregelmaessigen Texturen,
   niedrig bei wenigen dominanten Kombinationen).
2. Die richtungsbezogene *Kovarianz* und *Korrelation* -- statt nur der
   globalen Verteilung wird hier explizit der statistische Zusammenhang
   zwischen den Zeilen- und den Spaltenkoordinaten der Grauwerte
   betrachtet.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "37_textur_deskriptoren"))
from kapitel37_textur_deskriptoren import graustufen_co_matrix, textur_merkmale
from gdv_utils.testbild import testbild_grau


# ------------------------------------------------------------------
# Entropie (aus der Co-Occurrence-Matrix)
# ------------------------------------------------------------------

def entropie(co_matrix: np.ndarray) -> float:
    """Entropie = -sum(p * log(p)) über alle Einträge der (bereits auf
    Summe 1 normierten) Co-Occurrence-Matrix. Hohe Entropie bedeutet:
    viele unterschiedliche Grauwertkombinationen treten etwa gleich
    häufig auf -- eine unregelmässige, "unordentliche" Textur. Niedrige
    Entropie bedeutet: wenige Kombinationen dominieren stark."""
    p = co_matrix[co_matrix > 0]
    return float(-np.sum(p * np.log2(p)))


# ------------------------------------------------------------------
# Richtungsbezogene Kovarianz und Korrelation (direkt aus dem Bild)
# ------------------------------------------------------------------

def richtungs_statistik(bild: np.ndarray) -> dict:
    """Berechnet Mittelwert, Varianz in Zeilen- (x) und Spaltenrichtung
    (y) sowie die Kovarianz und Korrelation zwischen beiden Richtungen
    -- ein Mass dafür, ob sich Helligkeitsänderungen in Zeilen- und
    Spaltenrichtung gemeinsam (stark korreliert) oder unabhängig
    voneinander (schwach korreliert) verhalten."""
    M, N = bild.shape
    y, x = np.mgrid[0:M, 0:N].astype(np.float64)
    gesamtgewicht = bild.sum() + 1e-12

    mittelwert_x = float((x * bild).sum() / gesamtgewicht)
    mittelwert_y = float((y * bild).sum() / gesamtgewicht)

    varianz_x = float((((x - mittelwert_x) ** 2) * bild).sum() / gesamtgewicht)
    varianz_y = float((((y - mittelwert_y) ** 2) * bild).sum() / gesamtgewicht)

    kovarianz = float((((x - mittelwert_x) * (y - mittelwert_y)) * bild).sum() / gesamtgewicht)

    nenner = np.sqrt(varianz_x * varianz_y)
    korrelation = kovarianz / nenner if nenner > 1e-12 else 0.0

    return {
        "mittelwert_x": mittelwert_x, "mittelwert_y": mittelwert_y,
        "varianz_x": varianz_x, "varianz_y": varianz_y,
        "kovarianz": kovarianz, "korrelation": korrelation,
    }


# ------------------------------------------------------------------
# Testtexturen: gleichmaessiges Streifenmuster (stark strukturiert,
# hohe Zeilen/Spalten-Korrelation) vs. Zufallsrauschen (keine Korrelation)
# ------------------------------------------------------------------

def textur_streifen(groesse: int = 96, periode: int = 8) -> np.ndarray:
    y, x = np.mgrid[0:groesse, 0:groesse]
    return (0.5 + 0.5 * np.sin(2 * np.pi * (x + y) / periode))


def textur_rauschen(groesse: int = 96, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((groesse, groesse))


def textur_diagonalband(groesse: int = 96, breite: float = 8.0) -> np.ndarray:
    """Eine Textur, die nur entlang der Hauptdiagonalen (x ≈ y) hell
    ist. Punkte mit hohem Gewicht (hoher Helligkeit) haben hier fast
    immer x ≈ y -- x- und y-Koordinate sind also stark positiv
    korreliert, im Gegensatz zu den periodischen oder zufälligen
    Testtexturen."""
    y, x = np.mgrid[0:groesse, 0:groesse].astype(np.float64)
    return np.exp(-((x - y) ** 2) / (2 * breite ** 2))


def demo():
    texturen = {
        "Diagonale Streifen": textur_streifen(96),
        "Zufallsrauschen": textur_rauschen(96),
        "Diagonalband (x≈y)": textur_diagonalband(96),
    }

    fig1, achsen1 = plt.subplots(1, 3, figsize=(10, 4.2))
    for ax, (name, bild) in zip(achsen1, texturen.items()):
        co = graustufen_co_matrix(bild, stufen=16, dz=0, ds=1)
        merkmale = textur_merkmale(co)
        e = entropie(co)
        stats = richtungs_statistik(bild)

        ax.imshow(bild, cmap="gray")
        ax.set_title(
            f"{name}\nEntropie={e:.2f}\nKorrelation={stats['korrelation']:.2f}",
            fontsize=8,
        )
        ax.axis("off")

        print(f"{name}: Energie={merkmale['energie']:.4f}, "
              f"Kontrast={merkmale['kontrast']:.2f}, "
              f"Homogenitaet={merkmale['homogenitaet']:.4f}, "
              f"Entropie={e:.3f}, Korrelation={stats['korrelation']:.3f}")

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel38_texturen_uebersicht.png"), dpi=120)

    # --- Entropie in Abhaengigkeit vom Rauschanteil ---
    basis = testbild_grau(96)
    rauschanteile = np.linspace(0.0, 1.0, 6)
    entropien = []
    korrelationen = []
    rng = np.random.default_rng(0)
    for anteil in rauschanteile:
        verrauscht = np.clip((1 - anteil) * basis + anteil * rng.random(basis.shape), 0, 1)
        co = graustufen_co_matrix(verrauscht, stufen=16)
        entropien.append(entropie(co))
        korrelationen.append(richtungs_statistik(verrauscht)["korrelation"])

    fig2, ax2 = plt.subplots(figsize=(6, 3.5))
    ax2.plot(rauschanteile, entropien, "o-", label="Entropie")
    ax2_rechts = ax2.twinx()
    ax2_rechts.plot(rauschanteile, korrelationen, "s-", color="tab:orange", label="Korrelation")
    ax2.set_xlabel("Rauschanteil")
    ax2.set_ylabel("Entropie (GLCM)")
    ax2_rechts.set_ylabel("Korrelation (Zeilen/Spalten)")
    ax2.set_title("Entropie steigt, Korrelation sinkt mit wachsendem Rauschanteil")
    linien1, labels1 = ax2.get_legend_handles_labels()
    linien2, labels2 = ax2_rechts.get_legend_handles_labels()
    ax2.legend(linien1 + linien2, labels1 + labels2, fontsize=8, loc="center left")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel38_entropie_vs_rauschen.png"), dpi=120)

    print("Kapitel 38 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
