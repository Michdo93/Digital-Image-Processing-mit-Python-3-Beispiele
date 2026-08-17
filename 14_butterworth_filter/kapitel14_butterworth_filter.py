"""
Kapitel 14 - Der Butterworth-Filter im Frequenzbereich
========================================================================
Die Bandpass-Maske aus Kapitel 13 ist ein *idealer* Filter: innerhalb
des Radius komplett durchlaessig (1), ausserhalb komplett gesperrt (0)
-- ein harter Sprung. Das entspricht nicht den physikalischen
Gegebenheiten und fuehrt bei der Ruecktransformation zu sichtbaren
Klingelartefakten (Ringing) an Kanten.

Der Butterworth-Filter loest das mit einem weichen Uebergang, dessen
Steilheit ueber die *Ordnung* n einstellbar ist:

    Tiefpass:   H(u,v) = 1 / (1 + (D(u,v) / D0)^(2n))
    Hochpass:   H(u,v) = 1 / (1 + (D0 / D(u,v))^(2n))

D(u,v) ist der Abstand vom Zentrum (der Frequenz 0), D0 die
Grenzfrequenz, an der H(u,v) = 0.5 gilt -- also 50% der maximalen
Durchlaessigkeit. Fuer n -> unendlich naehert sich der Butterworth-
Filter dem idealen Filter aus Kapitel 13 an, fuer kleine n wird der
Uebergang immer weicher.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def fourier_spektrum(bild: np.ndarray) -> np.ndarray:
    spektrum = np.fft.fftshift(np.log(1 + np.abs(np.fft.fft2(bild))))
    spektrum -= spektrum.min()
    spektrum /= (spektrum.max() + 1e-12)
    return spektrum


def abstandsfeld(groesse: int) -> np.ndarray:
    """D(u,v): Abstand jedes Frequenzpunktes vom Zentrum (Nullfrequenz),
    mit fftshift-Konvention (Zentrum = Bildmitte)."""
    y, x = np.mgrid[0:groesse, 0:groesse].astype(np.float64)
    zentrum = groesse / 2
    return np.sqrt((x - zentrum) ** 2 + (y - zentrum) ** 2)


def ideale_maske(groesse: int, d0: float, art: str = "tiefpass") -> np.ndarray:
    """Der harte, ideale Filter aus Kapitel 13 als Vergleichsbasis:
    scharfer Schnitt bei der Grenzfrequenz d0, kein Uebergangsbereich."""
    d = abstandsfeld(groesse)
    if art == "tiefpass":
        return (d <= d0).astype(np.float64)
    return (d > d0).astype(np.float64)


def butterworth_maske(groesse: int, d0: float, ordnung: int = 2, art: str = "tiefpass") -> np.ndarray:
    """Butterworth-Filtermaske im Frequenzbereich. `art` ist entweder
    "tiefpass" oder "hochpass". Groessere `ordnung` naehert sich dem
    idealen (harten) Filter an, kleinere `ordnung` ergibt einen
    weicheren, allmaehlicheren Uebergang."""
    d = abstandsfeld(groesse)
    d_sicher = np.where(d == 0, 1e-6, d)  # Division durch 0 im Zentrum vermeiden
    if art == "tiefpass":
        return 1.0 / (1.0 + (d_sicher / d0) ** (2 * ordnung))
    return 1.0 / (1.0 + (d0 / d_sicher) ** (2 * ordnung))


def filter_im_frequenzbereich(bild: np.ndarray, maske: np.ndarray) -> np.ndarray:
    spektrum = np.fft.fft2(bild)
    maske_verschoben = np.fft.ifftshift(maske)
    gefiltertes_spektrum = spektrum * maske_verschoben
    ergebnis = np.real(np.fft.ifft2(gefiltertes_spektrum))
    ergebnis -= ergebnis.min()
    ergebnis /= (ergebnis.max() + 1e-12)
    return ergebnis


def demo():
    bild = testbild_grau(128)
    groesse = bild.shape[0]
    d0 = groesse / 8  # Grenzfrequenz: 1/8 der Bildbreite vom Zentrum entfernt

    # --- 1) Idealer vs. Butterworth-Tiefpass, gleicher Radius d0 ---
    ideal_tp = ideale_maske(groesse, d0, art="tiefpass")
    butter_tp_n1 = butterworth_maske(groesse, d0, ordnung=1, art="tiefpass")
    butter_tp_n4 = butterworth_maske(groesse, d0, ordnung=4, art="tiefpass")

    bild_ideal_tp = filter_im_frequenzbereich(bild, ideal_tp)
    bild_butter_n1 = filter_im_frequenzbereich(bild, butter_tp_n1)
    bild_butter_n4 = filter_im_frequenzbereich(bild, butter_tp_n4)

    fig1, achsen1 = plt.subplots(2, 4, figsize=(12, 6.4))
    masken = [
        ("Idealer Tiefpass\n(hart, Kapitel 13)", ideal_tp, bild_ideal_tp),
        ("Butterworth n=1\n(sehr weich)", butter_tp_n1, bild_butter_n1),
        ("Butterworth n=4\n(steiler)", butter_tp_n4, bild_butter_n4),
    ]
    achsen1[0, 0].imshow(bild, cmap="gray")
    achsen1[0, 0].set_title("Original")
    achsen1[1, 0].imshow(fourier_spektrum(bild), cmap="gray")
    achsen1[1, 0].set_title("Spektrum (Original)")
    for col, (titel, maske, ergebnis) in enumerate(masken, start=1):
        achsen1[0, col].imshow(ergebnis, cmap="gray")
        achsen1[0, col].set_title(titel, fontsize=9)
        achsen1[1, col].imshow(maske, cmap="gray")
        achsen1[1, col].set_title("Filtermaske H(u,v)", fontsize=9)
    for ax in achsen1.ravel():
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel14_tiefpass_vergleich.png"), dpi=120)

    # --- 2) Profil der Uebertragungsfunktion H(u,v) entlang einer Zeile
    #        durch das Zentrum -- zeigt den weichen vs. harten Uebergang ---
    mitte = groesse // 2
    d_profil = np.arange(groesse) - mitte
    ideal_profil = ideal_tp[mitte, :]
    n1_profil = butter_tp_n1[mitte, :]
    n2_profil = butterworth_maske(groesse, d0, ordnung=2, art="tiefpass")[mitte, :]
    n4_profil = butter_tp_n4[mitte, :]

    fig2, ax2 = plt.subplots(figsize=(6, 3.5))
    ax2.plot(d_profil, ideal_profil, label="Ideal (hart)", linestyle="--", color="black")
    ax2.plot(d_profil, n1_profil, label="Butterworth n=1")
    ax2.plot(d_profil, n2_profil, label="Butterworth n=2")
    ax2.plot(d_profil, n4_profil, label="Butterworth n=4")
    ax2.axvline(d0, color="gray", linewidth=0.8)
    ax2.axvline(-d0, color="gray", linewidth=0.8)
    ax2.set_xlabel("Abstand D(u,v) vom Zentrum")
    ax2.set_ylabel("H(u,v)")
    ax2.set_title("Uebergang bei der Grenzfrequenz D0")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel14_uebertragungsfunktion.png"), dpi=120)

    # --- 3) Butterworth-Hochpass zur Kantenverstaerkung ---
    butter_hp = butterworth_maske(groesse, groesse / 16, ordnung=2, art="hochpass")
    bild_hp = filter_im_frequenzbereich(bild, butter_hp)

    fig3, achsen3 = plt.subplots(1, 2, figsize=(6.5, 3.5))
    achsen3[0].imshow(bild, cmap="gray")
    achsen3[0].set_title("Original")
    achsen3[1].imshow(bild_hp, cmap="gray")
    achsen3[1].set_title("Butterworth-Hochpass\n(n=2)")
    for a in achsen3:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel14_hochpass.png"), dpi=120)

    print(f"Grenzfrequenz D0 = {d0:.1f} Pixel vom Zentrum")
    print(f"H(D0) idealer Filter:      {ideal_tp[mitte, mitte + int(d0)]:.3f}")
    print(f"H(D0) Butterworth n=2:     {n2_profil[mitte + int(d0)]:.3f}  (sollte nahe 0.5 liegen)")
    print("Kapitel 14 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
