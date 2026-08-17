"""
Kapitel 2 - Matrizen und wie man mit ihnen in Python arbeitet
================================================================
Grundlage der gesamten grafischen Datenverarbeitung: Ein Bild ist nichts
anderes als eine Matrix von Zahlenwerten. Bevor wir Bilder verarbeiten,
brauchen wir ein sicheres Werkzeug fuer Matrizen selbst. In Python
uebernimmt das die Bibliothek numpy.

Eine Matrix mit Z Zeilen und S Spalten wird in numpy als zweidimensionales
Array mit der Form (Z, S) dargestellt: array.shape == (Z, S).
"""
import numpy as np


def matrizen_erzeugen():
    """Grundlegende Wege, eine Matrix zu erzeugen."""
    nullmatrix = np.zeros((256, 128))       # Matrix aus lauter Nullen
    einsmatrix = np.ones((256, 128))        # Matrix aus lauter Einsen
    zufallsmatrix = np.random.rand(512, 256)  # Zufallswerte in [0, 1)

    # Matrix direkt aus Werten definieren:
    A = np.array([[1, 2, 3],
                  [4, 5, 6],
                  [7, 8, 9]])

    print("A =\n", A)
    print("Form von A (Zeilen, Spalten):", A.shape)
    print("Formen:", nullmatrix.shape, einsmatrix.shape, zufallsmatrix.shape)
    return nullmatrix, einsmatrix, zufallsmatrix, A


def teilbereiche_auswaehlen():
    """Indizierung: Teile einer Matrix auswaehlen.

    Wichtig: Python zaehlt Indizes ab 0, nicht ab 1. Der Bereich a:b
    schliesst den Startindex a ein, den Endindex b aber NICHT ein.
    """
    A = np.array([[1, 2, 3],
                  [4, 5, 6],
                  [7, 8, 9]])

    oben_links = A[0:2, 0:2]        # erste 2 Zeilen, erste 2 Spalten
    erste_zeile = A[0, :]           # komplette erste Zeile
    letzte_spalte = A[:, -1]        # komplette letzte Spalte

    print("Ausschnitt oben links:\n", oben_links)
    print("Erste Zeile:", erste_zeile)
    print("Letzte Spalte:", letzte_spalte)
    return oben_links, erste_zeile, letzte_spalte


def teilbereiche_mit_schrittweite():
    """Slicing mit Schrittweite: a:b:schritt (Python: a:b:schritt als
    dritter Doppelpunkt-Parameter, bzw. np.arange/np.linspace fuer neue
    Wertebereiche). Taucht spaeter ueberall dort wieder auf, wo
    Koordinatenraster gebraucht werden (z.B. meshgrid in Kapitel 8/13)."""
    zeilenvektor = np.arange(1, 6)              # 1 2 3 4 5 (Endwert 6 ausgeschlossen)
    mit_schrittweite = np.arange(1, 5.01, 0.5)   # 1.0, 1.5, 2.0, ..., 5.0
    linspace_variante = np.linspace(1, 5, 9)     # 9 gleichmaessige Werte von 1 bis 5

    A = np.array([[1, 2, 3, 4],
                  [5, 6, 7, 8],
                  [9, 10, 11, 12]])
    jede_zweite_spalte = A[:, ::2]     # Spalten 0, 2, 4, ...
    jede_zweite_zeile = A[::2, :]      # Zeilen 0, 2, ...
    rueckwaerts = A[:, ::-1]           # Spalten in umgekehrter Reihenfolge

    print("Zeilenvektor 1:6 ->", zeilenvektor)
    print("Mit Schrittweite 0.5 ->", mit_schrittweite)
    print("np.linspace(1,5,9) ->", linspace_variante)
    print("Jede zweite Spalte:\n", jede_zweite_spalte)
    print("Jede zweite Zeile:\n", jede_zweite_zeile)
    print("Spalten rueckwaerts:\n", rueckwaerts)
    return zeilenvektor, mit_schrittweite, linspace_variante


def extremwerte_min_max():
    """np.min/np.max koennen ueber die GESAMTE Matrix, oder gezielt nur
    ueber eine Achse (axis) reduzieren -- ein Verhalten, das spaeter in
    der Bildverarbeitung staendig implizit gebraucht wird (z.B. um den
    hellsten/dunkelsten Wert je Farbkanal oder je Bildzeile zu finden)."""
    A = np.array([[3, 7, 1],
                  [9, 2, 6],
                  [4, 8, 5]])

    global_min = np.min(A)          # kleinster Wert der gesamten Matrix
    global_max = np.max(A)          # groesster Wert der gesamten Matrix
    min_je_spalte = np.min(A, axis=0)   # kleinster Wert JE SPALTE (Zeilenvektor)
    max_je_zeile = np.max(A, axis=1)    # groesster Wert JE ZEILE (Spaltenvektor)

    print("A =\n", A)
    print("Globales Minimum:", global_min, " Globales Maximum:", global_max)
    print("Minimum je Spalte (axis=0):", min_je_spalte)
    print("Maximum je Zeile (axis=1):", max_je_zeile)
    return global_min, global_max, min_je_spalte, max_je_zeile


def matrixmultiplikation_vs_elementweise():
    """Der wichtigste Stolperstein: '*' ist in numpy ELEMENTWEISE,
    nicht die (lineare-Algebra-)Matrixmultiplikation!

    Fuer echte Matrixmultiplikation gibt es den Operator '@' bzw. np.dot().
    """
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])

    elementweise = A * B      # A[i,j] * B[i,j] fuer jedes Element
    matrixprodukt = A @ B     # klassische Matrixmultiplikation

    print("Elementweise A*B =\n", elementweise)
    print("Matrixmultiplikation A@B =\n", matrixprodukt)
    return elementweise, matrixprodukt


def schleifen_ueber_matrizen():
    """Klassische, aber langsame Variante: Schleifen ueber Zeilen/Spalten.
    In spaeteren Kapiteln ersetzen wir das zunehmend durch vektorisierte
    numpy-Operationen (deutlich schneller), aber zum Verstehen der
    zugrundeliegenden Algorithmen starten wir bewusst mit Schleifen."""
    Z, S = 4, 4
    matrix = np.zeros((Z, S))
    for zeile in range(Z):
        for spalte in range(S):
            matrix[zeile, spalte] = zeile + spalte
    print("Schleifen-Ergebnis:\n", matrix)
    return matrix


def demo():
    matrizen_erzeugen()
    teilbereiche_auswaehlen()
    teilbereiche_mit_schrittweite()
    extremwerte_min_max()
    matrixmultiplikation_vs_elementweise()
    schleifen_ueber_matrizen()


if __name__ == "__main__":
    demo()
