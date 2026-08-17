"""
Kapitel 53 - Praxisteil: Altklausur-Aufgaben nachgerechnet
=============================================================
Dieses Kapitel loest vier reale Klausuraufgaben aus der GDV-Vorlesung
komplett in Python nach -- als Kontrolle, dass alle in den vorherigen
Kapiteln entwickelten Werkzeuge (Matrizen, Histogramme, Faltung,
Fourier) auch auf klassische Pruefungsaufgaben anwendbar sind.
"""
import sys
import os
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))


def aufgabe_1_fftshift_log():
    """Altklausur-Aufgabe: Gegeben ist die Matrixoperation
    fftshift(log2([[32,16],[512,128]])). Welche Zahlenwerte ergeben
    sich?"""
    matrix = np.array([[32, 16], [512, 128]], dtype=np.float64)
    log_matrix = np.log2(matrix)
    ergebnis = np.fft.fftshift(log_matrix)
    print("Aufgabe 1 - fftshift(log2(Matrix)):")
    print("Eingabematrix:\n", matrix)
    print("log2(Matrix):\n", log_matrix)
    print("fftshift(log2(Matrix)):\n", ergebnis)
    return ergebnis


def aufgabe_2_histogramm_2d():
    """Altklausur-Aufgabe: 2D-Histogramm zweier 4x4-Bilder A und B als
    Matrix der absoluten Haeufigkeiten, mit dem Nullpunkt links unten."""
    A = np.array([
        [0, 1, 2, 2],
        [0, 2, 1, 0],
        [1, 1, 2, 0],
        [0, 0, 0, 0],
    ])
    B = np.array([
        [1, 0, 2, 2],
        [0, 0, 1, 1],
        [2, 1, 1, 0],
        [0, 2, 2, 0],
    ])

    max_wert = int(max(A.max(), B.max())) + 1
    histogramm = np.zeros((max_wert, max_wert), dtype=int)
    for a_wert, b_wert in zip(A.flatten(), B.flatten()):
        histogramm[a_wert, b_wert] += 1

    # Nullpunkt links unten -> Zeilen umdrehen fuer die Darstellung
    histogramm_dargestellt = histogramm[::-1, :]

    print("\nAufgabe 2 - 2D-Histogramm von A und B:")
    print("A =\n", A)
    print("B =\n", B)
    print("Histogramm (Zeilenindex = Grauwert A, Nullpunkt unten links):\n", histogramm_dargestellt)
    print(f"Summe aller Eintraege: {histogramm.sum()} (muss 16 sein, 4x4-Bild)")
    return histogramm_dargestellt


def aufgabe_3_faltung_periodisch():
    """Altklausur-Aufgabe: Faltung von Bild A mit Filtermaske H fuer den
    Bildpunkt links oben, unter periodischer Randbedingung (die Matrix
    "wickelt sich" an den Raendern um -- np.roll bildet das exakt ab)."""
    A = np.array([
        [1, 1, 2],
        [2, 2, 1],
        [1, 4, 4],
    ], dtype=np.float64)
    H = np.array([
        [1, 2, 1],
        [2, 0, 2],
        [1, 2, 1],
    ], dtype=np.float64)

    # Filterkern fuer Faltung um 180 Grad drehen
    H_gedreht = H[::-1, ::-1]

    # Periodische Nachbarschaft um den Punkt (0,0) mittels np.roll:
    # roll(A, (1,1)) bringt den "unteren rechten Nachbarn" an Position (0,0),
    # sodass ein 3x3-Ausschnitt um (0,0) mit Umwicklung entsteht.
    umgebung = np.roll(np.roll(A, 1, axis=0), 1, axis=1)

    ergebnis = np.sum(umgebung * H_gedreht)

    print("\nAufgabe 3 - periodische Faltung an Bildpunkt (0,0):")
    print("A =\n", A)
    print("H =\n", H)
    print("Periodische 3x3-Umgebung um (0,0):\n", umgebung)
    print(f"Filterergebnis an Punkt (0,0): {ergebnis}")
    return ergebnis


def aufgabe_4_orthogonalitaet():
    """Altklausur-Aufgabe: Pruefen, ob zwei Uebertragungsfunktionen
    (Frequenzbereich) zu orthogonalen Filtermasken gehoeren. Da die
    (inverse) Fourier-Transformation eine unitaere (orthogonale)
    Abbildung ist, sind die Ortsbereichs-Filtermasken genau dann
    orthogonal, wenn es die Frequenzbereichs-Uebertragungsfunktionen
    selbst sind (Satz von Parseval) -- das Skalarprodukt der
    abgeflachten Matrizen muss 0 sein."""
    U1 = np.array([
        [1, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
    ], dtype=np.float64)
    U2 = np.array([
        [0, 1, 0, 0],
        [0, 1, 0, 0],
        [0, 1, 0, 0],
        [0, 1, 0, 0],
    ], dtype=np.float64)

    skalarprodukt = np.sum(U1 * U2)
    orthogonal = np.isclose(skalarprodukt, 0.0)

    print("\nAufgabe 4 - Orthogonalitaet zweier Filtermasken:")
    print("U1 =\n", U1)
    print("U2 =\n", U2)
    print(f"Skalarprodukt <U1,U2>: {skalarprodukt}")
    print(f"Orthogonal: {orthogonal}")
    return orthogonal


def demo():
    aufgabe_1_fftshift_log()
    aufgabe_2_histogramm_2d()
    aufgabe_3_faltung_periodisch()
    aufgabe_4_orthogonalitaet()


if __name__ == "__main__":
    demo()
