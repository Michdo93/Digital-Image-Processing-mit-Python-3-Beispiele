"""
Kapitel 42 - Minimum-Distanz-Klassifikation (Euklidisch vs. Mahalanobis)
========================================================================
Kapitel 39, 38 und 40 haben Merkmalsvektoren erzeugt (Formmerkmale,
Texturmerkmale, Hu-Momente). Dieses Kapitel schliesst die
Mustererkennungs-Kapitel ab: Ein unbekanntes Objekt wird der Klasse
zugeordnet, deren Referenz-Merkmalsvektor (Klassenmittelwert) am
naechsten liegt -- die einfachste Form eines statistischen
Klassifikators.

Kapitel 9 hat die euklidische und die Mahalanobis-Distanz bereits fuer
die Segmentierung im Farbraum verwendet. Hier verallgemeinern wir das
auf beliebige Merkmalsvektoren und mehrere Klassen gleichzeitig -- und
zeigen, warum die Wahl der Distanzfunktion bei ungleich gestreuten
Klassen einen entscheidenden Unterschied macht.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))


# ------------------------------------------------------------------
# 1) Minimum-Distanz-Klassifikator
# ------------------------------------------------------------------

def trainiere_klassen(merkmale_pro_klasse: dict):
    """merkmale_pro_klasse: {klassenname: array der Form (n_beispiele, n_merkmale)}.
    Berechnet je Klasse den Mittelwertvektor (Referenz-'Prototyp') und
    die Kovarianzmatrix (fuer die spaetere Mahalanobis-Distanz)."""
    modelle = {}
    for name, werte in merkmale_pro_klasse.items():
        mittelwert = werte.mean(axis=0)
        kovarianz = np.cov(werte, rowvar=False)
        modelle[name] = (mittelwert, kovarianz)
    return modelle


def klassifiziere_euklidisch(merkmal: np.ndarray, modelle: dict) -> str:
    """Ordnet merkmal der Klasse mit dem naechstgelegenen
    Mittelwertvektor zu -- gemessen mit der gewoehnlichen euklidischen
    Distanz. Behandelt implizit jede Richtung im Merkmalsraum gleich."""
    distanzen = {name: np.linalg.norm(merkmal - mittelwert)
                 for name, (mittelwert, _) in modelle.items()}
    return min(distanzen, key=distanzen.get)


def klassifiziere_mahalanobis(merkmal: np.ndarray, modelle: dict) -> str:
    """Wie klassifiziere_euklidisch(), aber gewichtet nach der
    tatsaechlichen Streuung (Kovarianzmatrix) jeder Klasse -- Richtungen,
    in denen eine Klasse natuerlicherweise stark streut, werden
    'grosszuegiger' behandelt als Richtungen mit geringer Streuung."""
    distanzen = {}
    for name, (mittelwert, kovarianz) in modelle.items():
        differenz = merkmal - mittelwert
        kovarianz_inv = np.linalg.inv(kovarianz + np.eye(len(mittelwert)) * 1e-9)
        distanzen[name] = float(np.sqrt(differenz @ kovarianz_inv @ differenz))
    return min(distanzen, key=distanzen.get)


# ------------------------------------------------------------------
# 2) Testdaten: zwei Klassen mit stark unterschiedlicher Streuung
# ------------------------------------------------------------------

def erzeuge_testdaten(seed: int = 0):
    """Klasse A ist kreisfoermig gestreut (gleiche Varianz in beide
    Richtungen). Klasse B ist stark laenglich gestreut (z.B. weil ihr
    Formmerkmal 'Umfang' viel staerker mit der Objektgroesse variiert
    als ihr zweites Merkmal) -- ein realistisches Szenario, wenn
    Merkmale wie in Kapitel 39/38/40 aus natuerlich variierenden
    Objekten stammen."""
    rng = np.random.default_rng(seed)
    klasse_a = rng.normal(loc=[2.0, 2.0], scale=[0.5, 0.5], size=(60, 2))

    # Klasse B: stark in eine Richtung gestreut (Korrelation zwischen
    # den beiden Merkmalen), Zentrum bewusst nicht allzu weit von A weg
    basis_b = rng.normal(loc=[5.5, 5.5], scale=[1.0, 1.0], size=(60, 2))
    dreh = np.array([[np.cos(np.pi / 4), -np.sin(np.pi / 4)],
                      [np.sin(np.pi / 4), np.cos(np.pi / 4)]])
    strecken = np.array([[3.2, 0], [0, 0.3]])
    klasse_b = basis_b @ (dreh @ strecken).T + np.array([1.5, -1.5])

    return {"Klasse A (rund gestreut)": klasse_a, "Klasse B (laenglich gestreut)": klasse_b}


def demo():
    daten = erzeuge_testdaten()
    modelle = trainiere_klassen(daten)

    # --- Testpunkt: liegt weit entlang der natuerlichen Streurichtung
    #     von Klasse B, aber naeher am Mittelwert von A als am
    #     Mittelwert von B in reiner euklidischer Distanz ---
    testpunkt = np.array([6.5, 3.0])

    ergebnis_euklidisch = klassifiziere_euklidisch(testpunkt, modelle)
    ergebnis_mahalanobis = klassifiziere_mahalanobis(testpunkt, modelle)

    # --- Entscheidungsgrenze auf einem Gitter fuer beide Verfahren
    #     einzeichnen ---
    x_gitter = np.linspace(-1, 10, 220)
    y_gitter = np.linspace(-1, 10, 220)
    XX, YY = np.meshgrid(x_gitter, y_gitter)
    gitterpunkte = np.column_stack([XX.ravel(), YY.ravel()])

    entscheidung_euklidisch = np.array([
        0 if klassifiziere_euklidisch(p, modelle).startswith("Klasse A") else 1
        for p in gitterpunkte
    ]).reshape(XX.shape)
    entscheidung_mahalanobis = np.array([
        0 if klassifiziere_mahalanobis(p, modelle).startswith("Klasse A") else 1
        for p in gitterpunkte
    ]).reshape(XX.shape)

    fig, achsen = plt.subplots(1, 2, figsize=(11, 5))
    for ax, entscheidung, titel, ergebnis in [
        (achsen[0], entscheidung_euklidisch, "Euklidische Distanz", ergebnis_euklidisch),
        (achsen[1], entscheidung_mahalanobis, "Mahalanobis-Distanz", ergebnis_mahalanobis),
    ]:
        ax.contourf(XX, YY, entscheidung, levels=[-0.5, 0.5, 1.5], colors=["#cfe8ff", "#ffd9c9"], alpha=0.6)
        for name, werte in daten.items():
            marker = "o" if name.startswith("Klasse A") else "^"
            ax.scatter(werte[:, 0], werte[:, 1], marker=marker, label=name, s=18)
            mittelwert = modelle[name][0]
            ax.scatter(*mittelwert, marker="*", s=220, edgecolor="black",
                       color="gold" if name.startswith("Klasse A") else "orange")
        ax.scatter(*testpunkt, marker="X", s=160, color="black", label="Testpunkt")
        ax.set_title(f"{titel}\nKlassifiziert als: {ergebnis}", fontsize=10)
        ax.legend(fontsize=7, loc="lower right")
        ax.set_xlim(-1, 10)
        ax.set_ylim(-1, 10)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel42_entscheidungsgrenzen.png"), dpi=120)

    # --- Kreuzvalidierung: Trefferquote beider Verfahren auf den
    #     Trainingsdaten selbst (vereinfachter Test der Konsistenz) ---
    richtig_euklidisch = richtig_mahalanobis = 0
    gesamt = 0
    for name, werte in daten.items():
        for punkt in werte:
            gesamt += 1
            if klassifiziere_euklidisch(punkt, modelle) == name:
                richtig_euklidisch += 1
            if klassifiziere_mahalanobis(punkt, modelle) == name:
                richtig_mahalanobis += 1

    print(f"Testpunkt {testpunkt}:")
    print(f"  Euklidisch klassifiziert als:  {ergebnis_euklidisch}")
    print(f"  Mahalanobis klassifiziert als: {ergebnis_mahalanobis}")
    print(f"Trefferquote auf Trainingsdaten -- euklidisch:  {richtig_euklidisch}/{gesamt}")
    print(f"Trefferquote auf Trainingsdaten -- mahalanobis: {richtig_mahalanobis}/{gesamt}")
    print("Kapitel 42 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
