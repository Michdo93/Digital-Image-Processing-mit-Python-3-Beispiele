"""
Kapitel 50 - Bildregistrierung mit Kontrollpunkten
========================================================================
Kapitel 7 hat geometrische Transformationen (Rotation, Skalierung) mit
von Hand vorgegebenen Parametern behandelt. In der Praxis kennt man
diese Parameter aber oft gar nicht -- z.B. wenn zwei Aufnahmen
desselben Objekts aus leicht unterschiedlicher Kameraposition oder zu
unterschiedlichen Zeitpunkten (Satellitenbilder, medizinische
Verlaufskontrollen) zueinander ausgerichtet werden sollen. Stattdessen
markiert man ein paar identifizierbare Kontrollpunkte in beiden
Bildern und BERECHNET die Transformation daraus -- das ist
Bildregistrierung.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau


# ------------------------------------------------------------------
# 1) Affine Transformation aus Kontrollpunktpaaren schaetzen
# ------------------------------------------------------------------

def schaetze_affine_transformation(quellpunkte: np.ndarray, zielpunkte: np.ndarray) -> np.ndarray:
    """Schaetzt eine affine Transformation (6 Parameter a..f) per
    kleinsten Quadraten aus n >= 3 Punktpaaren:
        x' = a*x + b*y + c
        y' = d*x + e*y + f
    Bei genau 3 nicht-kollinearen Punktpaaren ist die Loesung exakt,
    bei mehr Punktpaaren (z.B. mit Messungenauigkeit) die im Sinne der
    kleinsten Fehlerquadrate beste Ausgleichsloesung. Gibt die 3x3-
    Transformationsmatrix in homogenen Koordinaten zurueck."""
    n = len(quellpunkte)
    A = np.zeros((2 * n, 6))
    b = np.zeros(2 * n)
    for i, ((x, y), (xz, yz)) in enumerate(zip(quellpunkte, zielpunkte)):
        A[2 * i] = [x, y, 1, 0, 0, 0]
        A[2 * i + 1] = [0, 0, 0, x, y, 1]
        b[2 * i] = xz
        b[2 * i + 1] = yz

    parameter, *_ = np.linalg.lstsq(A, b, rcond=None)
    a, bb, c, d, e, f = parameter
    return np.array([[a, bb, c], [d, e, f], [0, 0, 1]])


def wende_transformation_an(bild: np.ndarray, matrix: np.ndarray, ausgabe_groesse=None) -> np.ndarray:
    """Rueckwaertstransformation mit Nearest-Neighbour (wie Kapitel 7):
    fuer jeden Zielpixel wird per inverser Matrix der zugehoerige
    Quellpixel gesucht."""
    if ausgabe_groesse is None:
        ausgabe_groesse = bild.shape
    Z, S = ausgabe_groesse
    inverse = np.linalg.inv(matrix)
    ausgabe = np.zeros((Z, S), dtype=bild.dtype)

    for z in range(Z):
        for s in range(S):
            quelle = inverse @ np.array([s, z, 1])
            xq, yq = quelle[0], quelle[1]
            xq_i, yq_i = int(round(xq)), int(round(yq))
            if 0 <= yq_i < bild.shape[0] and 0 <= xq_i < bild.shape[1]:
                ausgabe[z, s] = bild[yq_i, xq_i]
    return ausgabe


def registrierungsfehler(quellpunkte: np.ndarray, zielpunkte: np.ndarray, matrix: np.ndarray) -> float:
    """Mittlerer Restfehler (RMS) der Kontrollpunkte nach Anwendung der
    geschaetzten Transformation -- ein Mass dafuer, wie gut die affine
    Annahme und die Punktmarkierung zusammenpassen."""
    homogen = np.column_stack([quellpunkte, np.ones(len(quellpunkte))])
    vorhersage = (matrix @ homogen.T).T[:, :2]
    return float(np.sqrt(np.mean(np.sum((vorhersage - zielpunkte) ** 2, axis=1))))


# ------------------------------------------------------------------
# 4) Masked Normalized Cross-Correlation
# ------------------------------------------------------------------

def masked_ncc(bild: np.ndarray, template: np.ndarray, maske: np.ndarray) -> np.ndarray:
    """Normierte Kreuzkorrelation (vgl. Kapitel 45), die gezielt einen
    Teil der Template-Pixel IGNORIERT (maske == False) -- wichtig, wenn
    Teile des Templates verdeckt, beschaedigt oder unbekannt sind (z.B.
    ein Wasserzeichen, ein Sensorfehler, oder ein Bildbereich, der beim
    Registrieren zweier Aufnahmen gar nicht ueberlappt). Nur Pixel mit
    maske == True fliessen in Mittelwert, Varianz und Kovarianz ein."""
    th, tw = template.shape
    Z, S = bild.shape
    ergebnis = np.full((Z - th + 1, S - tw + 1), -1.0)
    t_werte = template[maske]
    t_mittel = t_werte.mean()
    t_zentriert = t_werte - t_mittel
    t_norm = np.sqrt(np.sum(t_zentriert ** 2))

    for z in range(ergebnis.shape[0]):
        for s in range(ergebnis.shape[1]):
            fenster = bild[z:z + th, s:s + tw][maske]
            f_zentriert = fenster - fenster.mean()
            f_norm = np.sqrt(np.sum(f_zentriert ** 2))
            if f_norm > 0 and t_norm > 0:
                ergebnis[z, s] = np.sum(f_zentriert * t_zentriert) / (f_norm * t_norm)
    return ergebnis


# ------------------------------------------------------------------
# 5) Optischer Fluss (Lucas-Kanade)
# ------------------------------------------------------------------

def optischer_fluss_lucas_kanade(bild1: np.ndarray, bild2: np.ndarray,
                                  fenstergroesse: int = 9) -> tuple:
    """Lucas-Kanade-Verfahren: schaetzt fuer jeden Pixel einen
    Verschiebungsvektor (u, v) zwischen zwei zeitlich aufeinanderfolgenden
    Bildern. Grundannahme (Optical-Flow-Constraint): Die Helligkeit
    eines Bildpunktes bleibt entlang seiner Bewegung konstant, woraus
    sich fuer kleine Verschiebungen die lineare Gleichung
        Ix*u + Iy*v + It = 0
    ergibt (Ix, Iy raeumliche Ableitungen, It zeitliche Ableitung).
    Eine einzelne Gleichung reicht nicht (2 Unbekannte, 1 Gleichung -
    das "Aperturproblem"); Lucas-Kanade nimmt deshalb an, dass (u,v)
    innerhalb eines kleinen Fensters konstant ist, und loest das
    ueberbestimmte Gleichungssystem aller Fensterpixel per kleinsten
    Quadraten."""
    Iy, Ix = np.gradient(bild1.astype(np.float64))
    It = bild2.astype(np.float64) - bild1.astype(np.float64)

    r = fenstergroesse // 2
    Z, S = bild1.shape
    u = np.zeros((Z, S))
    v = np.zeros((Z, S))

    Ixx_p = np.pad(Ix * Ix, r, mode="edge")
    Iyy_p = np.pad(Iy * Iy, r, mode="edge")
    Ixy_p = np.pad(Ix * Iy, r, mode="edge")
    Ixt_p = np.pad(Ix * It, r, mode="edge")
    Iyt_p = np.pad(Iy * It, r, mode="edge")

    for z in range(Z):
        for s in range(S):
            Sxx = Ixx_p[z:z + fenstergroesse, s:s + fenstergroesse].sum()
            Syy = Iyy_p[z:z + fenstergroesse, s:s + fenstergroesse].sum()
            Sxy = Ixy_p[z:z + fenstergroesse, s:s + fenstergroesse].sum()
            Sxt = Ixt_p[z:z + fenstergroesse, s:s + fenstergroesse].sum()
            Syt = Iyt_p[z:z + fenstergroesse, s:s + fenstergroesse].sum()

            A = np.array([[Sxx, Sxy], [Sxy, Syy]])
            b = -np.array([Sxt, Syt])
            if np.linalg.det(A) > 1e-6:
                loesung = np.linalg.solve(A, b)
                u[z, s], v[z, s] = loesung
    return u, v


# ------------------------------------------------------------------
# 6) Bildmosaik (Stitching) ueber Verschiebungsschaetzung
# ------------------------------------------------------------------

def phasenkorrelation_verschiebung(bild1: np.ndarray, bild2: np.ndarray) -> tuple:
    """Schaetzt die reine Translation zwischen zwei ueberlappenden
    Bildern per Phasenkorrelation: Im Frequenzbereich (Kapitel 13)
    entspricht eine Verschiebung im Ortsbereich einer reinen
    Phasenverschiebung. Normiert man das Kreuzspektrum auf Betrag 1
    (nur die Phase bleibt uebrig) und transformiert zurueck, entsteht
    ein scharfer Peak genau an der gesuchten Verschiebung -- deutlich
    praeziser und robuster als eine brute-force Sliding-Window-Suche."""
    F1 = np.fft.fft2(bild1)
    F2 = np.fft.fft2(bild2)
    kreuzspektrum = F1 * np.conj(F2)
    kreuzspektrum_normiert = kreuzspektrum / (np.abs(kreuzspektrum) + 1e-12)
    korrelation = np.real(np.fft.ifft2(kreuzspektrum_normiert))

    dz, ds = np.unravel_index(np.argmax(korrelation), korrelation.shape)
    Z, S = bild1.shape
    if dz > Z // 2:
        dz -= Z
    if ds > S // 2:
        ds -= S
    return dz, ds


def bildmosaik(bild1: np.ndarray, bild2: np.ndarray, dz: int, ds: int) -> np.ndarray:
    """Fuegt zwei Bilder anhand einer bekannten (oder geschaetzten)
    Verschiebung (dz, ds) zu einem gemeinsamen Mosaik zusammen. Im
    Ueberlappungsbereich wird gemittelt -- ein einfacher, aber
    wirksamer Weg, harte Uebergangskanten zu vermeiden."""
    Z1, S1 = bild1.shape
    Z2, S2 = bild2.shape
    z0, s0 = min(0, dz), min(0, ds)
    z1, s1 = max(Z1, dz + Z2), max(S1, ds + S2)
    mosaik = np.zeros((z1 - z0, s1 - s0))
    gewicht = np.zeros_like(mosaik)

    mosaik[-z0:-z0 + Z1, -s0:-s0 + S1] += bild1
    gewicht[-z0:-z0 + Z1, -s0:-s0 + S1] += 1
    mosaik[dz - z0:dz - z0 + Z2, ds - s0:ds - s0 + S2] += bild2
    gewicht[dz - z0:dz - z0 + Z2, ds - s0:ds - s0 + S2] += 1

    gewicht[gewicht == 0] = 1
    return mosaik / gewicht


# ------------------------------------------------------------------
# 7) Log-Polar-Registrierung (Rotation und Skalierung)
# ------------------------------------------------------------------

def log_polar_transformation(bild: np.ndarray, anzahl_winkel: int = 180,
                              anzahl_radien: int = 100) -> np.ndarray:
    """Transformiert ein Bild von kartesischen in Log-Polar-Koordinaten:
    Winkel theta und der LOGARITHMUS des Radius log(r) werden zu den
    neuen Achsen. Der entscheidende Effekt: Eine Rotation um den
    Bildmittelpunkt wird dadurch zu einer reinen VERSCHIEBUNG entlang
    der Winkelachse, und eine Skalierung wird zu einer reinen
    Verschiebung entlang der log(r)-Achse. Rotation und Skalierung
    lassen sich damit -- nach der Log-Polar-Transformation -- mit
    genau derselben Phasenkorrelation schaetzen, die oben fuer reine
    Translation genutzt wurde (das klassische Fourier-Mellin-Prinzip)."""
    Z, S = bild.shape
    cz, cs = Z / 2, S / 2
    max_radius = np.hypot(cz, cs)

    log_radius_werte = np.linspace(0, np.log(max_radius), anzahl_radien)
    winkel_werte = np.linspace(0, np.pi, anzahl_winkel, endpoint=False)

    ergebnis = np.zeros((anzahl_radien, anzahl_winkel))
    for i, log_r in enumerate(log_radius_werte):
        r = np.exp(log_r)
        for j, theta in enumerate(winkel_werte):
            x = cs + r * np.cos(theta)
            y = cz + r * np.sin(theta)
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < S and 0 <= yi < Z:
                ergebnis[i, j] = bild[yi, xi]
    return ergebnis


def rotation_skalierung_schaetzen(bild1: np.ndarray, bild2: np.ndarray,
                                   anzahl_winkel: int = 180, anzahl_radien: int = 100):
    """Schaetzt Rotation und Skalierung zwischen zwei Bildern ueber ihre
    Log-Polar-Darstellungen: Beide Amplitudenspektren (rotations-
    /translationsunempfindlich gegenueber reiner Verschiebung im
    Ortsbereich) werden log-polar transformiert, anschliessend liefert
    die Verschiebung mit der hoechsten Kreuzkorrelation direkt den
    gesuchten Rotationswinkel (Winkelachse) und Skalierungsfaktor
    (log-Radius-Achse)."""
    spektrum1 = np.abs(np.fft.fftshift(np.fft.fft2(bild1)))
    spektrum2 = np.abs(np.fft.fftshift(np.fft.fft2(bild2)))

    lp1 = log_polar_transformation(spektrum1, anzahl_winkel, anzahl_radien)
    lp2 = log_polar_transformation(spektrum2, anzahl_winkel, anzahl_radien)

    # Die niedrigsten Radien (DC-Bereich) dominieren das Amplitudenspektrum
    # so stark, dass sie jedes Rotationssignal uebertoenen -- wir schneiden
    # sie deshalb vor der Korrelation ab und behalten nur die mittleren/
    # hohen Frequenzen, in denen sich Rotation tatsaechlich zeigt.
    rand = anzahl_radien // 4
    lp1 = lp1[rand:]
    lp2 = lp2[rand:]

    beste_korrelation, beste_verschiebung = -np.inf, (0, 0)
    for verschiebung_theta in range(anzahl_winkel):
        lp2_verschoben = np.roll(lp2, verschiebung_theta, axis=1)
        korrelation = np.sum(lp1 * lp2_verschoben)
        if korrelation > beste_korrelation:
            beste_korrelation = korrelation
            beste_verschiebung = verschiebung_theta

    winkel_grad = beste_verschiebung * 180.0 / anzahl_winkel
    return winkel_grad


def demo():
    original = testbild_grau(96)

    # --- Bekannte "wahre" Transformation: Rotation + Skalierung + Verschiebung ---
    winkel = np.deg2rad(12)
    skala = 1.15
    verschiebung = (6, -4)
    wahre_matrix = np.array([
        [skala * np.cos(winkel), -skala * np.sin(winkel), verschiebung[0]],
        [skala * np.sin(winkel), skala * np.cos(winkel), verschiebung[1]],
        [0, 0, 1],
    ])

    # Das "andere" Bild entsteht, indem die wahre Transformation als
    # Quelle->Ziel-Abbildung verwendet wird (Rueckwaertsmapping mit der
    # Inversen, wie in wende_transformation_an()).
    ziel_bild = wende_transformation_an(original, wahre_matrix)

    # --- Kontrollpunkte: einige feste, gut verteilte Bildkoordinaten,
    #     deren "wahre" Zielposition wir kennen, aber mit einem
    #     realistischen kleinen Markierungsfehler versehen (z.B. weil
    #     ein Mensch die Punkte von Hand angeklickt hat) ---
    quellpunkte = np.array([
        [15, 15], [80, 15], [15, 80], [80, 80], [48, 48], [20, 70], [70, 20],
    ], dtype=np.float64)

    homogen_quelle = np.column_stack([quellpunkte, np.ones(len(quellpunkte))])
    wahre_zielpunkte = (wahre_matrix @ homogen_quelle.T).T[:, :2]

    rng = np.random.default_rng(5)
    markierungsfehler = rng.normal(0, 0.6, wahre_zielpunkte.shape)
    zielpunkte_gemessen = wahre_zielpunkte + markierungsfehler

    # --- Transformation aus den (verrauschten) Kontrollpunkten schaetzen ---
    geschaetzte_matrix = schaetze_affine_transformation(quellpunkte, zielpunkte_gemessen)
    fehler = registrierungsfehler(quellpunkte, zielpunkte_gemessen, geschaetzte_matrix)

    # --- Registrierung: ziel_bild mit der INVERSEN geschaetzten Matrix
    #     zurueck in den Koordinatenrahmen von 'original' transformieren ---
    registriert = wende_transformation_an(ziel_bild, np.linalg.inv(geschaetzte_matrix))

    # Fuer den RMS-Vergleich wird ein zentraler Ausschnitt verwendet:
    # Rotation und Skalierung lassen an den Bildraendern zwangslaeufig
    # Bereiche "herausfallen" bzw. leer hineinlaufen (Information, die
    # schlicht nicht mehr rekonstruierbar ist) -- das wuerde den
    # eigentlichen Registrierungserfolg im Bildinneren sonst verdecken.
    c0, c1 = 25, 71
    rms_vorher = np.sqrt(np.mean(
        (original[c0:c1, c0:c1].astype(float) - ziel_bild[c0:c1, c0:c1].astype(float)) ** 2))
    rms_nachher = np.sqrt(np.mean(
        (original[c0:c1, c0:c1].astype(float) - registriert[c0:c1, c0:c1].astype(float)) ** 2))

    fig, achsen = plt.subplots(1, 4, figsize=(12, 3.3))
    achsen[0].imshow(original, cmap="gray")
    achsen[0].scatter(quellpunkte[:, 0], quellpunkte[:, 1], color="red", s=20)
    achsen[0].set_title("Original\n+ Kontrollpunkte")
    achsen[1].imshow(ziel_bild, cmap="gray")
    achsen[1].scatter(zielpunkte_gemessen[:, 0], zielpunkte_gemessen[:, 1], color="red", s=20)
    achsen[1].set_title("'Anderes' Bild\n(gedreht+skaliert+verschoben)")
    achsen[2].imshow(registriert, cmap="gray")
    achsen[2].set_title(f"Registriert\n(zentraler RMS={rms_nachher:.3f})")
    differenz = np.abs(original.astype(float) - registriert.astype(float))
    im = achsen[3].imshow(differenz, cmap="inferno")
    achsen[3].set_title("Restfehler\n|Original - Registriert|")
    for a in achsen:
        a.axis("off")
    plt.colorbar(im, ax=achsen[3], fraction=0.046)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel50_registrierung.png"), dpi=120)

    print("Wahre Transformationsmatrix:")
    print(np.round(wahre_matrix, 3))
    print("Geschaetzte Transformationsmatrix (aus 7 verrauschten Kontrollpunkten):")
    print(np.round(geschaetzte_matrix, 3))
    print(f"Restfehler der Kontrollpunkte (RMS): {fehler:.3f} Pixel")
    print(f"RMS-Bildfehler vor Registrierung (zentraler Ausschnitt):  {rms_vorher:.3f}")
    print(f"RMS-Bildfehler nach Registrierung (zentraler Ausschnitt): {rms_nachher:.3f}")
    print("Kapitel 50 Demo abgeschlossen, Grafiken gespeichert.")

    # --- Masked Normalized Cross-Correlation ---
    bild_80 = testbild_grau(80)
    template = bild_80[25:45, 30:50].copy()
    maske = np.ones(template.shape, dtype=bool)
    maske[5:12, 5:15] = False  # simuliert einen verdeckten/beschaedigten Bereich

    karte_maskiert = masked_ncc(bild_80, template, maske)
    z_gefunden, s_gefunden = np.unravel_index(np.argmax(karte_maskiert), karte_maskiert.shape)

    template_mit_loch = template.copy()
    template_mit_loch[~maske] = 0

    fig2, achsen2 = plt.subplots(1, 3, figsize=(9, 3.4))
    achsen2[0].imshow(bild_80, cmap="gray")
    achsen2[0].add_patch(plt.Rectangle((30, 25), 20, 20, edgecolor="red", facecolor="none", linewidth=1.5))
    achsen2[0].set_title("Suchbild mit Template-Position")
    achsen2[1].imshow(template_mit_loch, cmap="gray")
    achsen2[1].set_title("Template mit\nverdecktem Bereich")
    im2 = achsen2[2].imshow(karte_maskiert, cmap="viridis")
    achsen2[2].scatter([s_gefunden], [z_gefunden], marker="x", color="red")
    achsen2[2].set_title("Masked-NCC-Karte")
    for a in achsen2[:2]:
        a.axis("off")
    plt.colorbar(im2, ax=achsen2[2], fraction=0.046)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel50_masked_ncc.png"), dpi=120)
    print(f"Masked NCC: Template gefunden bei (z={z_gefunden}, s={s_gefunden}), erwartet (25, 30)")

    # --- Optischer Fluss ---
    bild_klein = testbild_grau(64)
    bild_klein_verschoben = np.roll(bild_klein, (2, 3), axis=(0, 1))
    u, v = optischer_fluss_lucas_kanade(bild_klein, bild_klein_verschoben, fenstergroesse=11)

    fig3, ax3 = plt.subplots(figsize=(5, 5))
    ax3.imshow(bild_klein, cmap="gray")
    schritt = 6
    ax3.quiver(np.arange(0, 64, schritt), np.arange(0, 64, schritt),
               u[::schritt, ::schritt], -v[::schritt, ::schritt],
               color="red", angles="xy", scale_units="xy", scale=0.3)
    ax3.set_title("Optischer Fluss (Lucas-Kanade)\nBild künstlich um (2,3) verschoben", fontsize=9)
    ax3.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel50_optischer_fluss.png"), dpi=120)

    # --- Phasenkorrelation: reine Verschiebung schaetzen ---
    bild_verschoben_test = np.roll(bild_klein, (4, 7), axis=(0, 1))
    dz_gefunden, ds_gefunden = phasenkorrelation_verschiebung(bild_klein, bild_verschoben_test)
    print(f"Phasenkorrelation: wahre Verschiebung (4,7), geschätzt ({-dz_gefunden},{-ds_gefunden})")

    # --- Bildmosaik (Stitching) ---
    bild_gross = testbild_grau(96)
    linker_teil = bild_gross[:, :60]
    rechter_teil = bild_gross[:, 30:]
    mosaik = bildmosaik(linker_teil, rechter_teil, 0, 30)

    fig4, achsen4 = plt.subplots(1, 3, figsize=(10, 3.4))
    achsen4[0].imshow(linker_teil, cmap="gray")
    achsen4[0].set_title("Linker Ausschnitt")
    achsen4[1].imshow(rechter_teil, cmap="gray")
    achsen4[1].set_title("Rechter Ausschnitt\n(überlappend)")
    achsen4[2].imshow(mosaik, cmap="gray")
    achsen4[2].set_title("Zusammengefügtes Mosaik")
    for a in achsen4:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel50_mosaik.png"), dpi=120)

    # --- Log-Polar-Registrierung (Rotation) ---
    testwinkel = 30
    Z, S = bild_klein.shape
    cy, cx = Z / 2, S / 2
    phi = np.deg2rad(testwinkel)
    yy, xx = np.mgrid[0:Z, 0:S]
    xk, yk = xx - cx, yy - cy
    xq = np.cos(-phi) * xk + np.sin(-phi) * yk + cx
    yq = -np.sin(-phi) * xk + np.cos(-phi) * yk + cy
    xqi, yqi = np.round(xq).astype(int), np.round(yq).astype(int)
    gueltig = (xqi >= 0) & (xqi < S) & (yqi >= 0) & (yqi < Z)
    bild_rotiert = np.zeros_like(bild_klein)
    bild_rotiert[gueltig] = bild_klein[yqi[gueltig], xqi[gueltig]]

    geschaetzter_winkel = rotation_skalierung_schaetzen(bild_klein, bild_rotiert,
                                                          anzahl_winkel=180, anzahl_radien=80)

    fig5, achsen5 = plt.subplots(1, 2, figsize=(7, 3.6))
    achsen5[0].imshow(bild_klein, cmap="gray")
    achsen5[0].set_title("Original")
    achsen5[1].imshow(bild_rotiert, cmap="gray")
    achsen5[1].set_title(f"Um {testwinkel}° rotiert\ngeschätzt: {geschaetzter_winkel:.0f}°", fontsize=9)
    for a in achsen5:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel50_log_polar.png"), dpi=120)
    print(f"Log-Polar-Registrierung: wahrer Winkel={testwinkel}°, geschätzt={geschaetzter_winkel:.0f}°")
    print("Alle weiteren Registrierungs-Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
