"""
Kapitel 48 - Bildrestaurierung
================================
Aufnahmefehler wie Bewegungsunschaerfe oder ein leicht unscharf
eingestellter Fokus lassen sich als Faltung des scharfen Originalbilds
mit einer bekannten (oder geschaetzten) Unschaerfefunktion (PSF, Point
Spread Function) beschreiben. Im Frequenzbereich wird aus der Faltung
eine einfache Multiplikation -- und damit liegt eine Entfaltung
(Division im Frequenzbereich) nahe, um das Originalbild
zurueckzugewinnen.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


def bewegungsunschaerfe_psf(groesse: int, laenge: int) -> np.ndarray:
    """Erzeugt die Punktantwort (PSF) einer horizontalen
    Bewegungsunschaerfe der gegebenen Laenge: eine kurze waagerechte
    Linie aus lauter gleichen Werten, die sich zu 1 aufsummieren."""
    psf = np.zeros((groesse, groesse))
    mitte = groesse // 2
    psf[mitte, mitte:mitte + laenge] = 1.0 / laenge
    return psf


def bild_unscharf_machen(bild: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """Simuliert die Degradation: Faltung des scharfen Bildes mit der
    PSF im Frequenzbereich (zyklische Faltung ueber FFT)."""
    psf_verschoben = np.fft.ifftshift(psf)
    ergebnis = np.real(np.fft.ifft2(np.fft.fft2(bild) * np.fft.fft2(psf_verschoben)))
    return np.clip(ergebnis, 0.0, 1.0)


def inverse_filterung(bild_unscharf: np.ndarray, psf: np.ndarray, epsilon: float = 1e-3) -> np.ndarray:
    """Naive Entfaltung durch Division im Frequenzbereich: Man teilt
    das Spektrum des unscharfen Bildes einfach durch das Spektrum der
    PSF. epsilon verhindert eine Division durch (nahezu) Null bei den
    Frequenzen, an denen die PSF kaum Energie hat -- genau dort wird
    das Ergebnis aber trotzdem extrem rauschempfindlich."""
    psf_verschoben = np.fft.ifftshift(psf)
    spektrum_psf = np.fft.fft2(psf_verschoben)
    spektrum_unscharf = np.fft.fft2(bild_unscharf)
    spektrum_psf_sicher = np.where(np.abs(spektrum_psf) < epsilon, epsilon, spektrum_psf)
    spektrum_restauriert = spektrum_unscharf / spektrum_psf_sicher
    ergebnis = np.real(np.fft.ifft2(spektrum_restauriert))
    ergebnis -= ergebnis.min()
    ergebnis /= (ergebnis.max() + 1e-12)
    return ergebnis


def wiener_filter(bild_unscharf: np.ndarray, psf: np.ndarray, rauschverhaeltnis: float = 0.01) -> np.ndarray:
    """Wiener-Filter: eine robustere Entfaltung, die zusaetzlich das
    (angenommene) Rauschverhaeltnis K = Rauschleistung/Signalleistung
    beruecksichtigt. Statt durch H zu teilen, wird mit
    H* / (|H|^2 + K) multipliziert -- fuer K=0 ist das identisch zur
    inversen Filterung, fuer K>0 daempft der Nenner genau die
    Frequenzen, an denen |H| klein und damit die naive Division
    besonders rauschanfaellig ist."""
    psf_verschoben = np.fft.ifftshift(psf)
    h = np.fft.fft2(psf_verschoben)
    spektrum_unscharf = np.fft.fft2(bild_unscharf)
    wiener_kern = np.conj(h) / (np.abs(h) ** 2 + rauschverhaeltnis)
    spektrum_restauriert = spektrum_unscharf * wiener_kern
    ergebnis = np.real(np.fft.ifft2(spektrum_restauriert))
    ergebnis -= ergebnis.min()
    ergebnis /= (ergebnis.max() + 1e-12)
    return ergebnis


# ------------------------------------------------------------------
# Weitere Restaurierungsverfahren
# ------------------------------------------------------------------

def rolling_ball_hintergrund(bild: np.ndarray, radius: int = 15) -> tuple:
    """Rolling-Ball-Hintergrundkorrektur: man stellt sich vor, eine
    Kugel mit gegebenem Radius wird von UNTEN gegen die Grauwert-
    "Landschaft" des Bildes gerollt; die Huellkurve, auf der die Kugel
    aufliegt, ist der geschaetzte Hintergrund. Das lässt sich exakt als
    graustufen-morphologisches OPENING mit einer kugel-/scheibenfoermigen
    Struktur umsetzen (vgl. Kapitel 29/30): Erosion drueckt die Kugel in
    jede Vertiefung, Dilatation rollt sie wieder zurueck an die Oberflaeche."""
    r = radius
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    kugel = (x ** 2 + y ** 2 <= r ** 2)

    def graustufen_erosion(b):
        gepolstert = np.pad(b, r, mode="edge")
        ergebnis = np.full_like(b, np.inf)
        for dz in range(-r, r + 1):
            for ds in range(-r, r + 1):
                if not kugel[dz + r, ds + r]:
                    continue
                verschoben = gepolstert[r + dz:r + dz + b.shape[0], r + ds:r + ds + b.shape[1]]
                ergebnis = np.minimum(ergebnis, verschoben)
        return ergebnis

    def graustufen_dilatation(b):
        gepolstert = np.pad(b, r, mode="edge")
        ergebnis = np.full_like(b, -np.inf)
        for dz in range(-r, r + 1):
            for ds in range(-r, r + 1):
                if not kugel[dz + r, ds + r]:
                    continue
                verschoben = gepolstert[r + dz:r + dz + b.shape[0], r + ds:r + ds + b.shape[1]]
                ergebnis = np.maximum(ergebnis, verschoben)
        return ergebnis

    hintergrund = graustufen_dilatation(graustufen_erosion(bild))
    korrigiert = np.clip(bild - hintergrund + hintergrund.mean(), 0, 1)
    return korrigiert, hintergrund


def non_local_means(bild: np.ndarray, patchgroesse: int = 3, suchradius: int = 5,
                     h: float = 0.05) -> np.ndarray:
    """Non-local-Means-Denoising: Statt nur benachbarte Pixel zu
    mitteln (wie ein Gauss- oder Mittelwertfilter), vergleicht NLM fuer
    jeden Pixel kleine Bildausschnitte (Patches) mit allen Patches in
    einem Suchfenster -- auch wenn diese WEIT entfernt liegen. Aehnliche
    Patches (z.B. dieselbe Texturregion an anderer Bildstelle) erhalten
    ein hohes Gewicht, unaehnliche ein niedriges. Dadurch bleiben
    Kanten und wiederkehrende Strukturen besser erhalten als bei
    lokalen Mittelwertfiltern."""
    p, s = patchgroesse // 2, suchradius
    gepolstert = np.pad(bild, p + s, mode="edge")
    Z, S = bild.shape
    ergebnis = np.zeros_like(bild)

    for z in range(Z):
        for spalte in range(S):
            zz, ss = z + p + s, spalte + p + s
            ziel_patch = gepolstert[zz - p:zz + p + 1, ss - p:ss + p + 1]

            gewichte_summe = 0.0
            wert_summe = 0.0
            for dz in range(-s, s + 1):
                for ds in range(-s, s + 1):
                    nz, ns = zz + dz, ss + ds
                    kandidat_patch = gepolstert[nz - p:nz + p + 1, ns - p:ns + p + 1]
                    distanz = np.mean((ziel_patch - kandidat_patch) ** 2)
                    gewicht = np.exp(-distanz / (h ** 2))
                    gewichte_summe += gewicht
                    wert_summe += gewicht * gepolstert[nz, ns]
            ergebnis[z, spalte] = wert_summe / gewichte_summe
    return ergebnis


def total_variation_denoising(bild: np.ndarray, gewicht: float = 0.1,
                               iterationen: int = 100, schrittweite: float = 0.125) -> np.ndarray:
    """Total-Variation-Denoising (Rudin-Osher-Fatemi-Modell): sucht das
    Bild, das einerseits nah am verrauschten Original bleibt,
    andererseits eine moeglichst kleine "Totale Variation" (Summe der
    Gradientenbetraege) hat. Anders als Gauss-Glaettung bestraft TV
    grosse, aber SELTENE Sprünge (Rauschen) staerker als wenige, aber
    GROSSE Sprünge (echte Kanten) -- das Ergebnis ist deshalb glatt in
    homogenen Flaechen, aber mit erhaltenen scharfen Kanten
    ("stueckweise konstant"). Wir loesen das per einfachem
    Gradientenabstieg auf der TV-Straf-Funktion."""
    u = bild.copy().astype(np.float64)
    for _ in range(iterationen):
        uy, ux = np.gradient(u)
        norm = np.sqrt(ux ** 2 + uy ** 2 + 1e-8)
        # Divergenz von (grad u / |grad u|) -- der TV-Gradient
        div_x = np.gradient(ux / norm, axis=1)
        div_y = np.gradient(uy / norm, axis=0)
        tv_gradient = div_x + div_y
        u = u + schrittweite * (tv_gradient - (1 / gewicht) * (u - bild))
    return np.clip(u, 0, 1)


def j_invarianz_kalibrierung(bild_verrauscht: np.ndarray, sigma_kandidaten: list,
                              anteil_maskiert: float = 0.1, seed: int = 0) -> tuple:
    """J-Invarianz-Kalibrierung (vereinfacht nach Batson & Royer, 2019):
    Ohne sauberes Referenzbild kann man einen Denoiser-Parameter (hier:
    sigma eines Gauss-Filters) nicht direkt gegen den 'wahren' Fehler
    kalibrieren. Der Trick: Man maskiert zufaellig einen Teil der Pixel,
    interpoliert deren Wert NUR aus den Nachbarn (der Denoiser sieht den
    maskierten Wert selbst also nie), und misst den Fehler NUR an den
    maskierten Positionen. Ein Parameter, der auf diesen 'unsichtbaren'
    Pixeln gut abschneidet, verallgemeinert auch auf den Rest des Bildes
    - und das, obwohl kein sauberes Referenzbild vorlag."""
    rng = np.random.default_rng(seed)
    Z, S = bild_verrauscht.shape
    maske = rng.random((Z, S)) < anteil_maskiert

    # Interpolation der maskierten Pixel NUR aus ihren vier Nachbarn
    eingabe_ohne_maske = bild_verrauscht.copy()
    gepolstert = np.pad(bild_verrauscht, 1, mode="edge")
    nachbarmittel = (gepolstert[:-2, 1:-1] + gepolstert[2:, 1:-1] +
                      gepolstert[1:-1, :-2] + gepolstert[1:-1, 2:]) / 4
    eingabe_ohne_maske[maske] = nachbarmittel[maske]

    beste_sigma, bester_fehler = sigma_kandidaten[0], np.inf
    fehler_pro_sigma = []
    for sigma in sigma_kandidaten:
        kern = gauss_kern_klein(sigma)
        geglaettet = falte_2d_klein(eingabe_ohne_maske, kern)
        fehler = np.mean((geglaettet[maske] - bild_verrauscht[maske]) ** 2)
        fehler_pro_sigma.append(fehler)
        if fehler < bester_fehler:
            bester_fehler, beste_sigma = fehler, sigma
    return beste_sigma, fehler_pro_sigma


def gauss_kern_klein(sigma: float, groesse: int = 7) -> np.ndarray:
    r = groesse // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    kern = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2 + 1e-8))
    return kern / kern.sum()


def falte_2d_klein(bild: np.ndarray, kern: np.ndarray) -> np.ndarray:
    kz, ks = kern.shape
    r = kz // 2
    gepolstert = np.pad(bild, r, mode="edge")
    ergebnis = np.zeros_like(bild, dtype=np.float64)
    for i in range(kz):
        for j in range(ks):
            ergebnis += kern[i, j] * gepolstert[i:i + bild.shape[0], j:j + bild.shape[1]]
    return ergebnis


def phase_unwrapping_2d(gewickelte_phase: np.ndarray) -> np.ndarray:
    """Phase-Unwrapping: Ein Phasenbild (z.B. aus der Fourier-
    Transformation, Kapitel 13, oder aus interferometrischen Messungen)
    ist nur modulo 2*pi bekannt -- an jeder Stelle, an der die wahre
    Phase ueber ein Vielfaches von 2*pi hinauswaechst, "springt" der
    gemessene Wert zurueck in den Bereich [-pi, pi]. Unwrapping macht
    diese kuenstlichen Spruenge rueckgaengig, indem es Sprünge > pi
    zwischen benachbarten Werten erkennt und ein passendes Vielfaches
    von 2*pi aufaddiert. Wir wenden das zeilenweise, dann spaltenweise
    an (numpy.unwrap uebernimmt die klassische 1D-Logik)."""
    entlang_zeilen = np.unwrap(gewickelte_phase, axis=1)
    entlang_beider_achsen = np.unwrap(entlang_zeilen, axis=0)
    return entlang_beider_achsen


def inpainting_diffusion(bild: np.ndarray, maske: np.ndarray, iterationen: int = 500) -> np.ndarray:
    """Einfaches diffusionsbasiertes Inpainting: Fehlende Pixel (maske
    == True) werden iterativ durch den Mittelwert ihrer vier Nachbarn
    ersetzt -- das entspricht dem Loesen der Laplace-Gleichung
    (Delta u = 0) im fehlenden Bereich mit den bekannten Pixeln als
    Randbedingung. Das Ergebnis ist eine glatte, plausible Fortsetzung
    der umgebenden Bildinhalte - keine Rekonstruktion echter, nicht
    beobachtbarer Details."""
    u = bild.copy().astype(np.float64)
    u[maske] = np.mean(bild[~maske])  # Startwert: mittlere bekannte Helligkeit

    for _ in range(iterationen):
        gepolstert = np.pad(u, 1, mode="edge")
        nachbarmittel = (gepolstert[:-2, 1:-1] + gepolstert[2:, 1:-1] +
                          gepolstert[1:-1, :-2] + gepolstert[1:-1, 2:]) / 4
        u[maske] = nachbarmittel[maske]
    return u


def demo():
    bild = testbild_grau(256)
    psf = bewegungsunschaerfe_psf(256, laenge=15)

    unscharf = bild_unscharf_machen(bild, psf)
    rng = np.random.default_rng(0)
    unscharf_verrauscht = np.clip(unscharf + rng.normal(0, 0.01, unscharf.shape), 0.0, 1.0)

    restauriert_invers = inverse_filterung(unscharf_verrauscht, psf)
    restauriert_wiener = wiener_filter(unscharf_verrauscht, psf, rauschverhaeltnis=0.01)

    fig, achsen = plt.subplots(2, 2, figsize=(8, 8))
    achsen[0, 0].imshow(bild, cmap="gray")
    achsen[0, 0].set_title("Original")
    achsen[0, 1].imshow(unscharf_verrauscht, cmap="gray")
    achsen[0, 1].set_title("Bewegungsunschaerfe\n+ leichtes Rauschen")
    achsen[1, 0].imshow(restauriert_invers, cmap="gray")
    achsen[1, 0].set_title("Inverse Filterung\n(rauschempfindlich)")
    achsen[1, 1].imshow(restauriert_wiener, cmap="gray")
    achsen[1, 1].set_title("Wiener-Filter\n(robuster)")

    for zeile in achsen:
        for a in zeile:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel48_bildrestaurierung.png"), dpi=120)
    print("Kapitel 48 Demo abgeschlossen, Grafik gespeichert.")

    # --- Rolling-Ball-Hintergrundkorrektur ---
    bild_klein = testbild_grau(64)
    yy, xx = np.mgrid[0:64, 0:64]
    beleuchtungsgradient = 0.3 * (xx / 64)
    bild_mit_gradient = np.clip(bild_klein * 0.6 + beleuchtungsgradient, 0, 1)
    korrigiert, hintergrund = rolling_ball_hintergrund(bild_mit_gradient, radius=10)

    fig2, achsen2 = plt.subplots(1, 3, figsize=(9, 3.2))
    for a, b, titel in zip(achsen2, [bild_mit_gradient, hintergrund, korrigiert],
                            ["Mit Beleuchtungsgradient", "Rolling-Ball-Hintergrund", "Korrigiert"]):
        a.imshow(b, cmap="gray")
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel48_rolling_ball.png"), dpi=120)

    # --- Non-local-Means vs. Total-Variation-Denoising ---
    rng2 = np.random.default_rng(5)
    bild_48 = testbild_grau(48)
    verrauscht_48 = np.clip(bild_48 + rng2.normal(0, 0.08, bild_48.shape), 0, 1)
    nlm_ergebnis = non_local_means(verrauscht_48, patchgroesse=3, suchradius=4, h=0.15)
    tv_ergebnis = total_variation_denoising(verrauscht_48, gewicht=0.15, iterationen=80)

    fig3, achsen3 = plt.subplots(1, 4, figsize=(11, 3.2))
    for a, b, titel in zip(achsen3, [bild_48, verrauscht_48, nlm_ergebnis, tv_ergebnis],
                            ["Original", "Verrauscht", "Non-local-Means", "Total-Variation"]):
        a.imshow(b, cmap="gray")
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel48_nlm_tv.png"), dpi=120)

    # --- J-Invarianz-Kalibrierung ---
    rng3 = np.random.default_rng(1)
    bild_64 = testbild_grau(64)
    verrauscht_64 = np.clip(bild_64 + rng3.normal(0, 0.15, bild_64.shape), 0, 1)
    sigma_kandidaten = [0.3, 0.6, 1.0, 1.5, 2.0, 3.0]
    beste_sigma, fehler_liste = j_invarianz_kalibrierung(verrauscht_64, sigma_kandidaten)

    fig4, ax4 = plt.subplots(figsize=(6, 4))
    ax4.plot(sigma_kandidaten, fehler_liste, "o-")
    ax4.axvline(beste_sigma, color="red", linestyle="--", label=f"Bestes σ={beste_sigma}")
    ax4.set_xlabel("Gauss-Filter σ")
    ax4.set_ylabel("J-invarianter Fehler (auf maskierten Pixeln)")
    ax4.set_title("J-Invarianz-Kalibrierung ohne sauberes Referenzbild")
    ax4.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel48_j_invarianz.png"), dpi=120)

    # --- Phase-Unwrapping ---
    x1d = np.linspace(0, 8 * np.pi, 100)
    wahre_phase = x1d
    gewickelt = np.angle(np.exp(1j * wahre_phase))
    entwickelt_1d = np.unwrap(gewickelt)

    fig5, ax5 = plt.subplots(figsize=(6, 4))
    ax5.plot(x1d, gewickelt, label="Gewickelte Phase (gemessen)")
    ax5.plot(x1d, entwickelt_1d, label="Entwickelt (unwrapped)")
    ax5.plot(x1d, wahre_phase, "--", label="Wahre Phase", alpha=0.6)
    ax5.set_xlabel("Position")
    ax5.set_ylabel("Phase (rad)")
    ax5.legend(fontsize=8)
    ax5.set_title("Phase-Unwrapping (1D-Schnitt zur Veranschaulichung)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel48_phase_unwrapping.png"), dpi=120)

    # --- Inpainting ---
    bild_inpaint = testbild_grau(64)
    maske = np.zeros((64, 64), dtype=bool)
    maske[20:35, 25:45] = True
    bild_mit_loch = bild_inpaint.copy()
    bild_mit_loch[maske] = 0
    inpainting_ergebnis = inpainting_diffusion(bild_inpaint, maske, iterationen=500)

    fig6, achsen6 = plt.subplots(1, 3, figsize=(9, 3.2))
    for a, b, titel in zip(achsen6, [bild_inpaint, bild_mit_loch, inpainting_ergebnis],
                            ["Original", "Mit fehlendem Bereich", "Inpainting-Ergebnis"]):
        a.imshow(b, cmap="gray")
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel48_inpainting.png"), dpi=120)

    print(f"J-Invarianz: bestes sigma = {beste_sigma}")
    print("Alle weiteren Restaurierungs-Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
