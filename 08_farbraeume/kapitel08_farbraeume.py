"""
Kapitel 8 - Farbraeume
========================
Ein Farbbild wird meist als RGB-Matrix gespeichert (Rot-, Gruen-, Blau-
Kanal). Fuer viele Aufgaben ist RGB aber ungeeignet, weil Helligkeit und
Farbinformation dort vermischt sind. Farbraum-Transformationen trennen
diese Anteile.

Dieses Kapitel zeigt zwei unterschiedliche Ansaetze:
1. Eine orthogonale Farbtransformation (m1/m2/Intensitaet), die RGB per
   Rotationsmatrix in einen entkoppelten Farbraum ueberfuehrt.
2. Den klassischen HSI-Farbraum (Hue/Saturation/Intensity), der Farbton,
   Saettigung und Helligkeit ueber Winkel- bzw. Verhaeltnisformeln trennt.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau, zu_uint8


def drei_baender_testbild(groesse: int = 256):
    """Erzeugt drei unterschiedliche Graustufen-'Baender' aus versetzten
    Kopien des Testbilds -- als Ersatz fuer drei tatsaechlich gemessene
    Aufnahmekanaele (z.B. verschiedene Wellenlaengen bei einer
    Multispektralkamera). Gibt eine Liste [band_a, band_b, band_c]
    zurueck, jede davon eine 2D-Graustufenmatrix."""
    basis = testbild_grau(groesse)
    band_a = basis
    band_b = np.roll(basis, 15, axis=0)
    band_c = np.roll(basis, -15, axis=1)
    return [band_a, band_b, band_c]


def rgb_testbild(groesse: int = 256) -> np.ndarray:
    """Erzeugt ein farbiges Testbild aus drei versetzten Kopien des
    Grauwert-Testbilds (siehe Kapitel 3)."""
    baender = drei_baender_testbild(groesse)
    return falschfarben_komposit(baender, reihenfolge=(0, 1, 2))


def falschfarben_komposit(baender, reihenfolge=(0, 1, 2)):
    """Kombiniert drei Graustufen-'Baender' (z.B. verschiedene
    Aufnahmekanaele wie in der Multispektral-/Satellitenbildgebung, wo
    haeufig mehr als drei Baender vorliegen) zu einem Farbbild.

    reihenfolge legt fest, welches der uebergebenen Baender in den
    R-, G- bzw. B-Kanal einsortiert wird. Da ein Anzeigegeraet nur drei
    Farbkanaele kennt, MUSS bei mehr als drei Baendern (oder bei
    Baendern, die gar nicht dem sichtbaren Rot/Gruen/Blau entsprechen)
    eine Zuordnung getroffen werden -- das Ergebnis heisst deshalb
    Falschfarben-Komposit (engl. false-color composite): dieselben
    Baender ergeben je nach Reihenfolge ein voellig anderes Farbbild,
    ohne dass sich an den zugrunde liegenden Messwerten etwas
    aendert."""
    kanaele = [baender[i] for i in reihenfolge]
    return np.stack(kanaele, axis=-1)


def klassifikations_luts(a: int, b: int):
    """Baut drei 256-Werte-LUTs (LUT_R, LUT_G, LUT_B), mit denen sich ein
    Grauwertbild mit genau drei Objektklassen einfaerben laesst:

        Hintergrund [0,a)   -> Gelb    (R=G=Grauwert, B=0)
        Objekt 1    [a,b]   -> Magenta (R=B=Grauwert, G=0)
        Objekt 2    (b,255] -> Cyan    (G=B=Grauwert, R=0)

    Die Helligkeit (der urspruengliche Grauwert) bleibt dabei in den
    jeweils aktiven Kanaelen voll erhalten -- es wird nur festgelegt,
    WELCHE Kanaele fuer welche Klasse aktiv sind, nicht WIE hell."""
    gl = np.arange(256, dtype=np.float64)
    hintergrund = gl < a
    objekt1 = (gl >= a) & (gl <= b)
    objekt2 = gl > b

    lut_r = np.where(hintergrund, gl, np.where(objekt1, gl, 0.0))
    lut_g = np.where(hintergrund, gl, np.where(objekt2, gl, 0.0))
    lut_b = np.where(objekt1, gl, np.where(objekt2, gl, 0.0))
    return (lut_r.astype(np.uint8), lut_g.astype(np.uint8), lut_b.astype(np.uint8))


def klassifikations_bild(bild_uint8: np.ndarray, a: int, b: int) -> np.ndarray:
    """Wendet klassifikations_luts() auf ein komplettes Grauwertbild an
    und liefert das eingefaerbte RGB-Ergebnis (Hintergrund gelb,
    Objekt 1 magenta, Objekt 2 cyan)."""
    lut_r, lut_g, lut_b = klassifikations_luts(a, b)
    return np.stack([lut_r[bild_uint8], lut_g[bild_uint8], lut_b[bild_uint8]], axis=-1)


def rgb_zu_orthogonaler_farbraum(bild_rgb: np.ndarray):
    """Verlustfreie orthogonale Farbtransformation: eine Rotationsmatrix
    ueberfuehrt (R,G,B) in drei entkoppelte Komponenten (m1, m2,
    Intensitaet). Die Zeile fuer die Intensitaet ist [1,1,1]/sqrt(3),
    liefert also (bis auf Skalierung) den Mittelwert der drei
    Farbkanaele -- die beiden anderen Zeilen stehen orthogonal dazu und
    tragen die reine Farbinformation ohne Helligkeitsanteil.

    Rueckgabe: drei 2D-Matrizen (m1, m2, intensitaet), gleiche Groesse
    wie das Eingabebild."""
    Z, S, _ = bild_rgb.shape
    r = bild_rgb[:, :, 0].ravel()
    g = bild_rgb[:, :, 1].ravel()
    b = bild_rgb[:, :, 2].ravel()
    rgb_spalten = np.stack([r, g, b], axis=1)  # Form (Z*S, 3)

    transform = np.array([
        [2 / np.sqrt(6), 0, 1 / np.sqrt(3)],
        [-1 / np.sqrt(6), 1 / np.sqrt(2), 1 / np.sqrt(3)],
        [-1 / np.sqrt(6), -1 / np.sqrt(2), 1 / np.sqrt(3)],
    ])

    ergebnis = rgb_spalten @ transform

    m1 = ergebnis[:, 0].reshape(Z, S)
    m2 = ergebnis[:, 1].reshape(Z, S)
    intensitaet = ergebnis[:, 2].reshape(Z, S)
    return m1, m2, intensitaet


def rgb_zu_ycbcr(bild_rgb_uint8: np.ndarray) -> np.ndarray:
    """Wandelt ein RGB-Bild (uint8, Werte 0-255) in den YCbCr-Farbraum
    um: Y ist die Luminanz (Helligkeit), Cb und Cr sind zwei
    Farbdifferenzsignale (Blau- bzw. Rotanteil relativ zu Y). YCbCr ist
    der Standard-Farbraum von Videokompression (MPEG) und JPEG, weil
    das menschliche Auge Helligkeitsunterschiede viel feiner
    wahrnimmt als Farbunterschiede -- man kann Cb/Cr deshalb staerker
    komprimieren als Y (sogenanntes Chroma-Subsampling).

    Umrechnung nach ITU-R BT.601:
        Y  =  16 +  65.481*R + 128.553*G +  24.966*B   (alle Werte in [0,1])
        Cb = 128 -  37.797*R -  74.203*G + 112.000*B
        Cr = 128 + 112.000*R -  93.786*G -  18.214*B
    """
    r = bild_rgb_uint8[..., 0].astype(np.float64) / 255.0
    g = bild_rgb_uint8[..., 1].astype(np.float64) / 255.0
    b = bild_rgb_uint8[..., 2].astype(np.float64) / 255.0

    transform = np.array([
        [65.481, 128.553, 24.966],
        [-37.797, -74.203, 112.000],
        [112.000, -93.786, -18.214],
    ])
    verschiebung = np.array([16.0, 128.0, 128.0])

    rgb_spalten = np.stack([r.ravel(), g.ravel(), b.ravel()], axis=1)
    ycbcr_spalten = rgb_spalten @ transform.T + verschiebung

    Z, S = bild_rgb_uint8.shape[:2]
    ycbcr = ycbcr_spalten.reshape(Z, S, 3)
    return np.clip(np.round(ycbcr), 0, 255).astype(np.uint8)


def rgb_zu_hsi(bild_rgb: np.ndarray):
    """Klassische RGB-zu-HSI-Umrechnung (Hue, Saturation, Intensity).

    - Intensity  I = (R+G+B) / 3                       (Helligkeit)
    - Saturation S = 1 - 3*min(R,G,B)/(R+G+B)           (Farbreinheit)
    - Hue        H = Winkel im Farbkreis (0-360 Grad), berechnet ueber
                     den Standard-Kosinus-Ansatz.

    Erwartet ein double-Bild mit Werten in [0,1]. Liefert drei
    2D-Matrizen (h in Grad, s in [0,1], i in [0,1])."""
    r = bild_rgb[:, :, 0].astype(np.float64)
    g = bild_rgb[:, :, 1].astype(np.float64)
    b = bild_rgb[:, :, 2].astype(np.float64)

    intensitaet = (r + g + b) / 3.0

    minimum = np.minimum(np.minimum(r, g), b)
    summe = r + g + b
    saettigung = np.where(summe == 0, 0.0, 1.0 - 3.0 * minimum / np.where(summe == 0, 1, summe))

    zaehler = 0.5 * ((r - g) + (r - b))
    nenner = np.sqrt((r - g) ** 2 + (r - b) * (g - b)) + 1e-12
    theta = np.arccos(np.clip(zaehler / nenner, -1.0, 1.0))

    farbton = np.where(b <= g, theta, 2 * np.pi - theta)
    farbton_grad = np.degrees(farbton)

    return farbton_grad, saettigung, intensitaet


def hsi_aus_m1_m2_i1(m1: float, m2: float, i1: float):
    """Rechnet die *normierten* HSI-Werte direkt aus den unnormierten
    Werten M1, M2, I1 der orthogonalen Farbtransformation aus (siehe
    rgb_zu_orthogonaler_farbraum). Diese Variante folgt exakt der
    Herleitung aus der GDV-Vorlesung:

        H = (1 / (2*pi)) * arctan(M2 / M1)
        S = sqrt( (3/2) * (M1^2 + M2^2) )
        I = I1 / sqrt(3)

    Da der Arkustangens fuer jeden Quadranten zwei moegliche Loesungen
    liefert, muss zusaetzlich anhand der Vorzeichen von M1 und M2
    festgestellt werden, in welchem der vier Quadranten sich der
    gesuchte Farbton tatsaechlich befindet:

        1. Quadrant: M1>0, M2>0
        2. Quadrant: M1<0, M2>0
        3. Quadrant: M1<0, M2<0
        4. Quadrant: M1>0, M2<0
    """
    intensity = i1 / np.sqrt(3)
    saturation = np.sqrt(1.5 * (m1 ** 2 + m2 ** 2))

    winkel = np.arctan2(m2, m1) / (2 * np.pi)
    if winkel < 0:
        winkel += 1.0  # auf den Bereich [0,1) normieren, entspricht 0-360 Grad

    if m1 > 0 and m2 >= 0:
        quadrant = 1
    elif m1 < 0 and m2 >= 0:
        quadrant = 2
    elif m1 < 0 and m2 < 0:
        quadrant = 3
    else:
        quadrant = 4

    return winkel, saturation, intensity, quadrant


# ------------------------------------------------------------------
# CIE-Lab und CIE-Luv: wahrnehmungsbasierte Farbraeume
# ------------------------------------------------------------------
# Im Gegensatz zu RGB, HSI oder YCbCr sind Lab und Luv so konstruiert,
# dass ein bestimmter numerischer Abstand zweier Farben moeglichst gut
# mit dem WAHRGENOMMENEN Farbunterschied uebereinstimmt. Beide fuehren
# ueber den geraetunabhaengigen Zwischenraum CIE-XYZ.

_RGB_ZU_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
_WEISSPUNKT_D65 = np.array([0.95047, 1.0, 1.08883])  # Xn, Yn, Zn


def _srgb_linearisieren(bild_rgb: np.ndarray) -> np.ndarray:
    """Hebt die Gamma-Kodierung von sRGB auf (sRGB -> lineares RGB) -
    notwendige Voraussetzung, bevor man mit der RGB->XYZ-Matrix
    rechnen darf, die auf linearen Werten basiert."""
    c = bild_rgb.astype(np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def rgb_zu_xyz(bild_rgb: np.ndarray) -> np.ndarray:
    """sRGB [0,1] -> CIE-XYZ, ueber Linearisierung und die
    Standard-sRGB-Transformationsmatrix (D65-Weisspunkt)."""
    linear = _srgb_linearisieren(bild_rgb)
    return linear @ _RGB_ZU_XYZ.T


def xyz_zu_lab(bild_xyz: np.ndarray) -> np.ndarray:
    """CIE-XYZ -> CIE-Lab (L*a*b*): L* ist die Helligkeit (0-100),
    a* der Gruen-Rot-Anteil, b* der Blau-Gelb-Anteil. Der
    charakteristische Kubikwurzel-Term modelliert, dass das menschliche
    Auge Helligkeitsunterschiede bei dunklen Farben feiner
    wahrnimmt als bei hellen."""
    xyz_n = bild_xyz / _WEISSPUNKT_D65

    def f(t):
        delta = 6 / 29
        return np.where(t > delta ** 3, np.cbrt(t), t / (3 * delta ** 2) + 4 / 29)

    fx, fy, fz = f(xyz_n[..., 0]), f(xyz_n[..., 1]), f(xyz_n[..., 2])
    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)
    return np.stack([L, a, b], axis=-1)


def rgb_zu_lab(bild_rgb: np.ndarray) -> np.ndarray:
    """Direkter Weg sRGB -> CIE-Lab."""
    return xyz_zu_lab(rgb_zu_xyz(bild_rgb))


def xyz_zu_luv(bild_xyz: np.ndarray) -> np.ndarray:
    """CIE-XYZ -> CIE-Luv: alternative wahrnehmungsbasierte Darstellung
    zu Lab, historisch vor allem in der Farbfernsehtechnik verbreitet.
    L* ist identisch zu Lab definiert, u* und v* nutzen aber die
    projektiven Chromatizitaetskoordinaten u', v' statt a*/b*."""
    X, Y, Z = bild_xyz[..., 0], bild_xyz[..., 1], bild_xyz[..., 2]
    Xn, Yn, Zn = _WEISSPUNKT_D65

    nenner = X + 15 * Y + 3 * Z + 1e-12
    u_strich = 4 * X / nenner
    v_strich = 9 * Y / nenner

    nenner_n = Xn + 15 * Yn + 3 * Zn
    un_strich = 4 * Xn / nenner_n
    vn_strich = 9 * Yn / nenner_n

    y_n = Y / Yn
    delta = 6 / 29
    L = np.where(y_n > delta ** 3, 116 * np.cbrt(y_n) - 16, (29 / 3) ** 3 * y_n)
    u = 13 * L * (u_strich - un_strich)
    v = 13 * L * (v_strich - vn_strich)
    return np.stack([L, u, v], axis=-1)


def rgb_zu_luv(bild_rgb: np.ndarray) -> np.ndarray:
    """Direkter Weg sRGB -> CIE-Luv."""
    return xyz_zu_luv(rgb_zu_xyz(bild_rgb))


def alpha_kompositieren(vordergrund_rgb: np.ndarray, hintergrund_rgb: np.ndarray,
                         alpha: np.ndarray) -> np.ndarray:
    """Alpha-Kompositierung ("Alpha Blending"): mischt Vorder- und
    Hintergrundbild pixelweise nach dem Alpha-Kanal (0 = komplett
    durchsichtig/nur Hintergrund, 1 = komplett deckend/nur Vordergrund).
    Klassische "over"-Operation der Bildkomposition:
        Ergebnis = alpha * Vordergrund + (1 - alpha) * Hintergrund
    Der Alpha-Kanal ist damit eine vierte, eigenstaendige Bildebene
    neben R, G und B - kein Farbkanal, sondern ein Deckkraft-Kanal."""
    a = alpha[..., None] if alpha.ndim == 2 else alpha
    return a * vordergrund_rgb + (1 - a) * hintergrund_rgb


def demo():
    # --- Nachrechnen des Beispiels aus der Vorlesung: reines Rot (1,0,0) ---
    transform = np.array([
        [2 / np.sqrt(6), 0, 1 / np.sqrt(3)],
        [-1 / np.sqrt(6), 1 / np.sqrt(2), 1 / np.sqrt(3)],
        [-1 / np.sqrt(6), -1 / np.sqrt(2), 1 / np.sqrt(3)],
    ])
    m1, m2, i1 = np.array([1.0, 0.0, 0.0]) @ transform
    print(f"Reines Rot (R,G,B)=(1,0,0): M1={m1:.4f}, M2={m2:.4f}, I1={i1:.4f}")
    h, s, i, quadrant = hsi_aus_m1_m2_i1(m1, m2, i1)
    print(f"  -> H={h*360:.1f} Grad (Quadrant {quadrant}), S={s:.4f}, I={i:.4f}")
    print("  erwartet aus der Vorlesung: H=0 Grad (Farbton Rot), S=1.0, I=1/3=0.3333")

    # --- Auf das komplette Testbild anwenden ---
    rgb = rgb_testbild(256)

    m1, m2, intensitaet = rgb_zu_orthogonaler_farbraum(rgb)
    h, s, i = rgb_zu_hsi(rgb)

    fig, achsen = plt.subplots(2, 3, figsize=(10, 6))
    achsen[0, 0].imshow(rgb)
    achsen[0, 0].set_title("RGB (Original)")

    achsen[0, 1].imshow(m1, cmap="gray")
    achsen[0, 1].set_title("m1 (Farbanteil)")
    achsen[0, 2].imshow(intensitaet, cmap="gray")
    achsen[0, 2].set_title("Intensitaet (orthogonal)")

    achsen[1, 0].imshow(h, cmap="hsv")
    achsen[1, 0].set_title("Hue (Farbton)")
    achsen[1, 1].imshow(s, cmap="gray")
    achsen[1, 1].set_title("Saturation")
    achsen[1, 2].imshow(i, cmap="gray")
    achsen[1, 2].set_title("Intensity (HSI)")

    for zeile in achsen:
        for a in zeile:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel08_ausgabe.png"), dpi=120)
    print("\nKapitel 8 Demo abgeschlossen, Grafik gespeichert.")
    print(f"Intensitaet (orthogonal) Bereich: {intensitaet.min():.3f} .. {intensitaet.max():.3f}")
    print(f"Intensity (HSI) Bereich:          {i.min():.3f} .. {i.max():.3f}")

    # --- Falschfarben-Komposite: dieselben drei Baender, andere Reihenfolge ---
    baender = drei_baender_testbild(256)
    komposit_abc = falschfarben_komposit(baender, reihenfolge=(0, 1, 2))
    komposit_cba = falschfarben_komposit(baender, reihenfolge=(2, 1, 0))
    komposit_bac = falschfarben_komposit(baender, reihenfolge=(1, 0, 2))

    fig2, achsen2 = plt.subplots(1, 3, figsize=(9, 3.3))
    for a, bild, titel in zip(
        achsen2,
        [komposit_abc, komposit_cba, komposit_bac],
        ["Baender A-B-C", "Baender C-B-A", "Baender B-A-C"],
    ):
        a.imshow(bild)
        a.set_title(titel, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel08_ausgabe_komposit.png"), dpi=120)
    print("Falschfarben-Komposite (gleiche Baender, andere Kanalzuordnung) gespeichert.")

    # --- Klassifikations-Falschfarben: 3 Grauwertbereiche -> 3 Farben ---
    grau = testbild_grau(256)
    grau_uint8 = np.clip(np.round(grau * 255), 0, 255).astype(np.uint8)
    a_klasse, b_klasse = 64, 192
    eingefaerbt = klassifikations_bild(grau_uint8, a_klasse, b_klasse)

    fig3, achsen3 = plt.subplots(1, 2, figsize=(7, 3.4))
    achsen3[0].imshow(grau_uint8, cmap="gray", vmin=0, vmax=255)
    achsen3[0].set_title("Original (Graustufen)")
    achsen3[1].imshow(eingefaerbt)
    achsen3[1].set_title(f"Klassifikations-Falschfarben\n(a={a_klasse}, b={b_klasse})")
    for a in achsen3:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel08_klassifikation.png"), dpi=120)
    print("Klassifikations-Falschfarben (Hintergrund gelb, Objekt1 magenta, Objekt2 cyan) gespeichert.")

    # --- YCbCr-Farbraum ---
    ycbcr = rgb_zu_ycbcr(zu_uint8(rgb))
    fig4, achsen4 = plt.subplots(1, 4, figsize=(11, 3))
    achsen4[0].imshow(rgb)
    achsen4[0].set_title("RGB (Original)")
    achsen4[1].imshow(ycbcr[..., 0], cmap="gray")
    achsen4[1].set_title("Y (Luminanz)")
    achsen4[2].imshow(ycbcr[..., 1], cmap="gray")
    achsen4[2].set_title("Cb (Blaudifferenz)")
    achsen4[3].imshow(ycbcr[..., 2], cmap="gray")
    achsen4[3].set_title("Cr (Rotdifferenz)")
    for a in achsen4:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel08_ycbcr.png"), dpi=120)
    print("YCbCr-Zerlegung gespeichert.")

    # --- CIE-Lab und CIE-Luv ---
    lab = rgb_zu_lab(rgb)
    luv = rgb_zu_luv(rgb)

    fig5, achsen5 = plt.subplots(2, 3, figsize=(9, 6))
    for ax, kanal, titel in zip(achsen5[0], [lab[..., 0], lab[..., 1], lab[..., 2]],
                                 ["L* (Helligkeit)", "a* (Grün-Rot)", "b* (Blau-Gelb)"]):
        im = ax.imshow(kanal, cmap="gray")
        ax.set_title(titel, fontsize=9)
        ax.axis("off")
    for ax, kanal, titel in zip(achsen5[1], [luv[..., 0], luv[..., 1], luv[..., 2]],
                                 ["L* (Helligkeit)", "u*", "v*"]):
        ax.imshow(kanal, cmap="gray")
        ax.set_title(titel, fontsize=9)
        ax.axis("off")
    achsen5[0, 0].set_ylabel("CIE-Lab", fontsize=10)
    achsen5[1, 0].set_ylabel("CIE-Luv", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel08_lab_luv.png"), dpi=120)
    print("CIE-Lab- und CIE-Luv-Zerlegung gespeichert.")

    # --- Alpha-Kanal / Kompositierung ---
    hintergrund = np.zeros_like(rgb)
    hintergrund[..., 2] = 0.6  # blauer Hintergrund
    Z, S = rgb.shape[:2]
    yy, xx = np.mgrid[0:Z, 0:S]
    alpha_verlauf = np.clip(xx / S, 0, 1)  # von 0 (links) bis 1 (rechts)

    komposit = alpha_kompositieren(rgb, hintergrund, alpha_verlauf)

    fig6, achsen6 = plt.subplots(1, 4, figsize=(11, 3))
    achsen6[0].imshow(rgb)
    achsen6[0].set_title("Vordergrund")
    achsen6[1].imshow(hintergrund)
    achsen6[1].set_title("Hintergrund")
    achsen6[2].imshow(alpha_verlauf, cmap="gray", vmin=0, vmax=1)
    achsen6[2].set_title("Alpha-Kanal\n(0=durchsichtig, 1=deckend)", fontsize=8)
    achsen6[3].imshow(komposit)
    achsen6[3].set_title("Kompositiert")
    for a in achsen6:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel08_alphakanal.png"), dpi=120)
    print("Alpha-Kompositierung gespeichert.")


if __name__ == "__main__":
    demo()
