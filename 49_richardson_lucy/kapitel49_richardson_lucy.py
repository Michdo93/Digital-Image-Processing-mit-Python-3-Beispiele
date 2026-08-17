"""
Kapitel 49 - Iterative Bildrestaurierung (Richardson-Lucy)
========================================================================
Kapitel 48 hat zwei LINEARE Entfaltungsverfahren behandelt: die
inverse Filterung (Division im Frequenzbereich) und das Wiener-Filter
(robustere, rauschgewichtete Division). Beide berechnen das restaurierte
Bild in einem einzigen Schritt.

Das Richardson-Lucy-Verfahren (Richardson 1972, Lucy 1974) geht
iterativ vor: Ausgehend von einer Schaetzung wird wiederholt geprueft,
wie gut die AKTUELLE Schaetzung -- nach erneuter Faltung mit der PSF --
zum tatsaechlich beobachteten unscharfen Bild passt, und die Schaetzung
entsprechend korrigiert. Ein grosser Vorteil: durch eine einfache
Nichtnegativitaets-Annahme (Bildwerte koennen nicht negativ sein)
vermeidet es viele der uebertriebenen Werte, die bei linearen
Verfahren in stark verrauschten Bereichen entstehen koennen.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "48_bildrestaurierung"))
from gdv_utils.testbild import testbild_grau
from kapitel48_bildrestaurierung import bewegungsunschaerfe_psf, bild_unscharf_machen, inverse_filterung, wiener_filter


def richardson_lucy(bild_unscharf: np.ndarray, psf: np.ndarray, iterationen: int = 30) -> np.ndarray:
    """Iterative Entfaltung: Startet mit einer flachen Schaetzung und
    verbessert sie iterativ ueber das multiplikative Update

        schaetzung *= korrelation( beobachtung / (schaetzung * psf), psf )

    Die Division im Zaehler misst, wie sehr die aktuelle Schaetzung
    (nach erneuter Faltung mit der PSF) das beobachtete unscharfe Bild
    unter- bzw. ueberschaetzt; die Korrelation mit der PSF verteilt
    diese Korrektur zurueck auf die Bildpunkte, die zu dieser Unschaerfe
    beigetragen haben."""
    psf_verschoben = np.fft.ifftshift(psf)
    H = np.fft.fft2(psf_verschoben)
    H_konjugiert = np.conj(H)

    schaetzung = np.full_like(bild_unscharf, bild_unscharf.mean())
    beobachtung = np.clip(bild_unscharf, 1e-6, None)

    for _ in range(iterationen):
        faltung = np.real(np.fft.ifft2(np.fft.fft2(schaetzung) * H))
        faltung = np.clip(faltung, 1e-6, None)
        verhaeltnis = beobachtung / faltung
        korrektur = np.real(np.fft.ifft2(np.fft.fft2(verhaeltnis) * H_konjugiert))
        schaetzung = schaetzung * korrektur
        schaetzung = np.clip(schaetzung, 0.0, None)

    return np.clip(schaetzung, 0.0, 1.0)


def demo():
    original = testbild_grau(96)
    psf = bewegungsunschaerfe_psf(groesse=96, laenge=9)

    unscharf = bild_unscharf_machen(original, psf)
    rng = np.random.default_rng(2)
    unscharf_verrauscht = np.clip(unscharf + rng.normal(0, 0.01, unscharf.shape), 0, 1)

    invers = inverse_filterung(unscharf_verrauscht, psf, epsilon=1e-2)
    wiener = wiener_filter(unscharf_verrauscht, psf, rauschverhaeltnis=0.01)
    rl_30 = richardson_lucy(unscharf_verrauscht, psf, iterationen=30)

    def rms(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    fig1, achsen1 = plt.subplots(1, 5, figsize=(14, 3.2))
    bilder = [
        ("Original", original),
        ("Unscharf + Rauschen", unscharf_verrauscht),
        (f"Inverse Filterung\nRMS={rms(original, invers):.3f}", invers),
        (f"Wiener-Filter\nRMS={rms(original, wiener):.3f}", wiener),
        (f"Richardson-Lucy (30 It.)\nRMS={rms(original, rl_30):.3f}", rl_30),
    ]
    for ax, (titel, b) in zip(achsen1, bilder):
        ax.imshow(b, cmap="gray", vmin=0, vmax=1)
        ax.set_title(titel, fontsize=8.5)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel49_vergleich.png"), dpi=120)

    # --- Semikonvergenz: Fehlerverlauf ueber die Iterationen ---
    iterationsliste = [1, 2, 5, 10, 20, 30, 50, 80, 120, 180, 250]
    fehler = []
    for it in iterationsliste:
        ergebnis = richardson_lucy(unscharf_verrauscht, psf, iterationen=it)
        fehler.append(rms(original, ergebnis))

    fig2, ax2 = plt.subplots(figsize=(6.5, 4))
    ax2.plot(iterationsliste, fehler, marker="o")
    bestes_i = int(np.argmin(fehler))
    ax2.axvline(iterationsliste[bestes_i], color="gray", linestyle="--", linewidth=1)
    ax2.set_xlabel("Anzahl Iterationen")
    ax2.set_ylabel("RMS-Fehler zum Original")
    ax2.set_title("Semikonvergenz: zu viele Iterationen verstaerken Rauschen wieder")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel49_semikonvergenz.png"), dpi=120)

    print(f"RMS Inverse Filterung:        {rms(original, invers):.4f}")
    print(f"RMS Wiener-Filter:            {rms(original, wiener):.4f}")
    print(f"RMS Richardson-Lucy (30 It.): {rms(original, rl_30):.4f}")
    print(f"Bestes Richardson-Lucy-Ergebnis bei {iterationsliste[bestes_i]} Iterationen "
          f"(RMS={fehler[bestes_i]:.4f})")
    print("Kapitel 49 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
