"""
Kapitel 13 - Fourier-Transformation
====================================
Jedes Bild laesst sich als Summe von Sinus-/Kosinus-Mustern
unterschiedlicher Frequenz und Richtung auffassen. Die (schnelle)
Fourier-Transformation (FFT) rechnet ein Bild aus dem Ortsbereich
(Pixelwerte) in den Frequenzbereich um. Dort lassen sich bestimmte
Frequenzbereiche gezielt verstaerken oder unterdruecken (Filterung),
bevor man mit der Ruecktransformation wieder ins Ortsbereichsbild
zurueckrechnet.

Die FFT selbst wird hier nicht neu implementiert (das waere ein eigenes
Buch fuer sich), sondern ueber numpy.fft bezogen -- numpy gehoert zu den
in diesem Buch erlaubten Grundbausteinen.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def fourier_spektrum(bild: np.ndarray) -> np.ndarray:
    """Berechnet das sichtbare Amplitudenspektrum eines Bildes:
    2D-FFT -> Nullfrequenz in die Bildmitte verschieben (fftshift) ->
    Logarithmus (grosse Helligkeitsunterschiede stauchen) -> auf [0,1]
    normieren."""
    spektrum = np.fft.fftshift(np.log(1 + np.abs(np.fft.fft2(bild))))
    spektrum -= spektrum.min()
    spektrum /= (spektrum.max() + 1e-12)
    return spektrum


def bandpass_maske(groesse: int, radius_innen: float, radius_aussen: float) -> np.ndarray:
    """Erzeugt eine kreisfoermige Bandpass-Maske im Frequenzbereich:
    Frequenzen zwischen radius_innen und radius_aussen (Abstand vom
    Zentrum in Pixeln) bleiben erhalten (Wert 1), alle anderen werden
    unterdrueckt (Wert 0). Damit lassen sich z. B. bestimmte
    Textur-/Detailfrequenzen isolieren -- vergleichbar mit den in der
    Bildverarbeitung gebraeuchlichen "Cortex-Filtern", die menschliche
    Sehbahn-Frequenzkanaele nachbilden."""
    y, x = np.mgrid[0:groesse, 0:groesse]
    zentrum = groesse / 2
    abstand = np.sqrt((x - zentrum) ** 2 + (y - zentrum) ** 2)
    return ((abstand >= radius_innen) & (abstand <= radius_aussen)).astype(np.float64)


def filter_im_frequenzbereich(bild: np.ndarray, maske: np.ndarray) -> np.ndarray:
    """Filtert ein Bild im Frequenzbereich: FFT -> Maske (im
    fftshift-Zentrum ausgerichtet) anwenden -> inverse FFT -> auf [0,1]
    normieren. Die Maske muss zurueckgeshiftet werden (ifftshift), da
    np.fft.fft2 die Nullfrequenz in der Ecke erwartet, nicht im Zentrum."""
    spektrum = np.fft.fft2(bild)
    maske_verschoben = np.fft.ifftshift(maske)
    gefiltertes_spektrum = spektrum * maske_verschoben
    ergebnis = np.real(np.fft.ifft2(gefiltertes_spektrum))
    ergebnis -= ergebnis.min()
    ergebnis /= (ergebnis.max() + 1e-12)
    return ergebnis


def nur_phase_erhalten(bild: np.ndarray) -> np.ndarray:
    """Behaelt die Phase der Fourier-Transformierten unveraendert bei,
    setzt aber den Betrag (die Amplitude) jedes Koeffizienten auf einen
    einzigen konstanten Wert. Zeigt, wie viel Bildinformation allein in
    der Phase steckt."""
    spektrum = np.fft.fft2(bild)
    phase = np.angle(spektrum)
    konstante_amplitude = np.ones_like(np.abs(spektrum)) * np.abs(spektrum).mean()
    neues_spektrum = konstante_amplitude * np.exp(1j * phase)
    ergebnis = np.real(np.fft.ifft2(neues_spektrum))
    ergebnis -= ergebnis.min()
    ergebnis /= (ergebnis.max() + 1e-12)
    return ergebnis


def nur_amplitude_erhalten(bild: np.ndarray, zufallsgenerator=None) -> np.ndarray:
    """Behaelt den Betrag (die Amplitude) der Fourier-Transformierten
    unveraendert bei, ersetzt aber die Phase durch gleichverteiltes
    Rauschen im Bereich [-pi, pi]. Zeigt, dass die Amplitude allein die
    Bildinformation nicht rekonstruieren kann."""
    rng = zufallsgenerator if zufallsgenerator is not None else np.random.default_rng(0)
    spektrum = np.fft.fft2(bild)
    amplitude = np.abs(spektrum)
    zufallsphase = rng.uniform(-np.pi, np.pi, size=spektrum.shape)
    neues_spektrum = amplitude * np.exp(1j * zufallsphase)
    ergebnis = np.real(np.fft.ifft2(neues_spektrum))
    ergebnis -= ergebnis.min()
    ergebnis /= (ergebnis.max() + 1e-12)
    return ergebnis


def demo_phase_vs_amplitude():
    bild = testbild_grau(256)
    nur_phase = nur_phase_erhalten(bild)
    nur_amplitude = nur_amplitude_erhalten(bild)

    fig, achsen = plt.subplots(1, 3, figsize=(10, 3.5))
    achsen[0].imshow(bild, cmap="gray")
    achsen[0].set_title("Original")
    achsen[1].imshow(nur_phase, cmap="gray")
    achsen[1].set_title("Phase erhalten,\nAmplitude konstant")
    achsen[2].imshow(nur_amplitude, cmap="gray")
    achsen[2].set_title("Amplitude erhalten,\nPhase zufaellig")

    for a in achsen:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel13_phase_amplitude.png"), dpi=120)
    print("Kapitel 13 Phase/Amplitude-Demo abgeschlossen, Grafik gespeichert.")


def hann_fenster_2d(groesse: int) -> np.ndarray:
    """2D-Hann-Fenster (erhabener Kosinus): faellt von 1 in der Mitte
    sanft auf 0 an den Raendern ab. Multipliziert man ein Bild damit,
    bevor man die FFT berechnet, verschwinden die kuenstlichen
    Diskontinuitaeten am Bildrand, die sonst als "spektrales Verschmieren"
    (spectral leakage) im Amplitudenspektrum auftauchen."""
    fenster_1d = np.hanning(groesse)
    return np.outer(fenster_1d, fenster_1d)


def hamming_fenster_2d(groesse: int) -> np.ndarray:
    """2D-Hamming-Fenster: aehnlich dem Hann-Fenster, aber mit anderen
    Koeffizienten, die den Rand nicht ganz auf 0 absinken lassen -
    dadurch ein etwas schmaleres Hauptmaximum im Spektrum, dafuer
    staerkere Nebenmaxima (ein klassischer Kompromiss der
    Fensterfunktionen: Hauptkeulenbreite vs. Nebenkeulenunterdrueckung)."""
    fenster_1d = np.hamming(groesse)
    return np.outer(fenster_1d, fenster_1d)


def blackman_fenster_2d(groesse: int) -> np.ndarray:
    """2D-Blackman-Fenster: faellt noch sanfter zum Rand hin ab als Hann
    und unterdrueckt Nebenmaxima im Spektrum am staerksten von den drei
    hier gezeigten Fenstern - auf Kosten einer etwas breiteren
    Hauptkeule (weniger Frequenzaufloesung)."""
    fenster_1d = np.blackman(groesse)
    return np.outer(fenster_1d, fenster_1d)


def demo_fensterfunktionen():
    """Zeigt das Problem des spektralen Verschmierens (spectral leakage)
    an einem synthetischen Streifenmuster, dessen Periode NICHT exakt
    zur Bildbreite passt - eine unvermeidliche Situation bei jedem
    ausgeschnittenen Bildausschnitt, der kein perfektes Vielfaches
    seiner enthaltenen Frequenzen ist."""
    groesse = 256
    x = np.arange(groesse)
    # Frequenz bewusst NICHT als exaktes Vielfaches der Bildbreite gewaehlt
    streifen = np.tile(np.sin(2 * np.pi * 10.3 * x / groesse), (groesse, 1))

    ohne_fenster = streifen
    mit_hann = streifen * hann_fenster_2d(groesse)

    spektrum_ohne = fourier_spektrum(ohne_fenster)
    spektrum_mit = fourier_spektrum(mit_hann)
    return ohne_fenster, mit_hann, spektrum_ohne, spektrum_mit


def demo():
    bild = testbild_grau(256)
    spektrum = fourier_spektrum(bild)

    tiefpass = bandpass_maske(256, 0, 20)          # nur niedrige Frequenzen
    bandpass = bandpass_maske(256, 15, 40)         # mittlerer Frequenzbereich
    hochpass = bandpass_maske(256, 60, 200)        # hohe Frequenzen (Kanten)

    bild_tiefpass = filter_im_frequenzbereich(bild, tiefpass)
    bild_bandpass = filter_im_frequenzbereich(bild, bandpass)
    bild_hochpass = filter_im_frequenzbereich(bild, hochpass)

    fig, achsen = plt.subplots(2, 3, figsize=(10, 6))
    achsen[0, 0].imshow(bild, cmap="gray")
    achsen[0, 0].set_title("Original")
    achsen[0, 1].imshow(spektrum, cmap="gray")
    achsen[0, 1].set_title("Amplitudenspektrum")
    achsen[0, 2].imshow(bandpass, cmap="gray")
    achsen[0, 2].set_title("Bandpass-Maske")

    achsen[1, 0].imshow(bild_tiefpass, cmap="gray")
    achsen[1, 0].set_title("Tiefpass gefiltert")
    achsen[1, 1].imshow(bild_bandpass, cmap="gray")
    achsen[1, 1].set_title("Bandpass gefiltert")
    achsen[1, 2].imshow(bild_hochpass, cmap="gray")
    achsen[1, 2].set_title("Hochpass gefiltert")

    for zeile in achsen:
        for a in zeile:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel13_ausgabe.png"), dpi=120)
    print("Kapitel 13 Demo abgeschlossen, Grafik gespeichert.")


def zeige_fensterfunktionen():
    ohne, mit_hann, spektrum_ohne, spektrum_mit = demo_fensterfunktionen()
    fig, achsen = plt.subplots(2, 2, figsize=(8, 8))
    achsen[0, 0].imshow(ohne, cmap="gray")
    achsen[0, 0].set_title("Streifenmuster ohne Fenster")
    achsen[0, 1].imshow(np.log1p(spektrum_ohne), cmap="viridis")
    achsen[0, 1].set_title("Spektrum ohne Fenster\n(spektrales Verschmieren)")
    achsen[1, 0].imshow(mit_hann, cmap="gray")
    achsen[1, 0].set_title("Dasselbe Muster mit Hann-Fenster")
    achsen[1, 1].imshow(np.log1p(spektrum_mit), cmap="viridis")
    achsen[1, 1].set_title("Spektrum mit Hann-Fenster\n(deutlich schärfer)")
    for zeile in achsen:
        for a in zeile:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel13_fensterfunktionen.png"), dpi=120)
    print("Fensterfunktionen-Grafik gespeichert.")


if __name__ == "__main__":
    demo()
    demo_phase_vs_amplitude()
    zeige_fensterfunktionen()
