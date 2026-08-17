"""
Kapitel 53 - Praxisteil: Praxisbeispiele nachgerechnet
=============================================================
Dieses Kapitel loest vier reale Praxisbeispiele aus der GDV-Vorlesung
komplett in Python nach -- als Kontrolle, dass alle in den vorherigen
Kapiteln entwickelten Werkzeuge (Matrizen, Histogramme, Faltung,
Fourier) auch auf klassische Pruefungsaufgaben anwendbar sind.
"""
import sys
import os
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))


def aufgabe_1_fftshift_log():
    """Praxisbeispiel: Gegeben ist die Matrixoperation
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
    """Praxisbeispiel: 2D-Histogramm zweier 4x4-Bilder A und B als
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
    """Praxisbeispiel: Faltung von Bild A mit Filtermaske H fuer den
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
    """Praxisbeispiel: Pruefen, ob zwei Uebertragungsfunktionen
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


def aufgabe_5_lut_teilinversion():
    """Praxisbeispiel: Baue den Inhalt einer LUT, die eine
    Videoinversion nur innerhalb des Bereichs [a,b] vornimmt (mit
    a=88, b=148), waehrend alle anderen Grauwerte unveraendert bleiben
    (Identitaet). Wie lauten die LUT-Werte an den Bereichsgrenzen und
    in der Bereichsmitte?"""
    a, b = 88, 148
    eingabe = np.arange(256, dtype=np.float64)
    invertiert = a + b - eingabe
    lut = np.where((eingabe >= a) & (eingabe <= b), invertiert, eingabe)
    lut = np.clip(np.round(lut), 0, 255).astype(np.uint8)

    mitte = (a + b) // 2
    print(f"\nAufgabe 5 - Teilbereichs-Inversions-LUT [a={a}, b={b}]:")
    print(f"LUT({a}) = {lut[a]} (erwartet: {b}, die Grenzen werden vertauscht)")
    print(f"LUT({b}) = {lut[b]} (erwartet: {a})")
    print(f"LUT({mitte}) = {lut[mitte]} (Bereichsmitte bleibt in der Mitte)")
    print(f"LUT(0) = {lut[0]} (unveraendert, da 0 < a)")
    print(f"LUT(255) = {lut[255]} (unveraendert, da 255 > b)")
    return lut


def aufgabe_6_maximaler_streckfaktor():
    """Praxisbeispiel: Ein Histogramm hat nur im Bereich [a,c] Pixel
    ungleich 0 (dreieckfoermig, Maximum bei b), mit a=8, b=16, c=24.
    Wie gross ist der maximale Streckfaktor, wenn dieser Bereich
    per Kontrastspreizung auf den vollen Bereich [0,255] gestreckt
    wird -- und wie sieht das gestreckte Histogramm anschliessend aus?"""
    a, b, c = 8, 16, 24
    Max = 255

    # Dreieckfoermiges Ausgangshistogramm: linear steigend von a bis b,
    # linear fallend von b bis c, sonst 0 (nur zur Veranschaulichung).
    grauwerte = np.arange(256)
    histogramm = np.where(
        grauwerte < a, 0,
        np.where(grauwerte <= b, grauwerte - a,
                 np.where(grauwerte <= c, c - grauwerte, 0)),
    ).astype(np.float64)

    streckfaktor = Max / (c - a)
    # Kontrastspreizung [a,c] -> [0, Max]
    gestreckt = np.zeros(256, dtype=np.float64)
    innerhalb = (grauwerte >= a) & (grauwerte <= c)
    neue_position = np.round((grauwerte[innerhalb] - a) * streckfaktor).astype(int)
    for pos, wert in zip(neue_position, histogramm[innerhalb]):
        gestreckt[pos] += wert

    print(f"\nAufgabe 6 - Maximaler Streckfaktor (a={a}, b={b}, c={c}):")
    print(f"Maximaler Streckfaktor = Max / (c - a) = {Max} / {c - a} = {streckfaktor:.4f}")
    print("Das gestreckte Histogramm belegt anschliessend den vollen Bereich [0, 255].")
    return streckfaktor, histogramm, gestreckt


def demo():
    aufgabe_1_fftshift_log()
    aufgabe_2_histogramm_2d()
    aufgabe_3_faltung_periodisch()
    aufgabe_4_orthogonalitaet()
    aufgabe_5_lut_teilinversion()
    aufgabe_6_maximaler_streckfaktor()


if __name__ == "__main__":
    demo()
