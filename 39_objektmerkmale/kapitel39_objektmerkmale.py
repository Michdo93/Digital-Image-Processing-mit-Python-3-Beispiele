"""
Kapitel 39 - Objektmerkmale für die Mustererkennung
========================================================================
Kantendetektion (Kapitel 25), Skelettierung (Kapitel 34) und
Vektorisierung (Kapitel 35/36) reduzieren ein Objekt bereits auf seine
wesentlichen Bestandteile. Fuer die eigentliche Mustererkennung braucht
es aber noch einen weiteren Schritt: aus dem Objekt werden wenige,
aussagekraeftige Zahlen -- Merkmale -- berechnet, anhand derer sich
Objekte vergleichen und klassifizieren lassen, ohne jedes Mal wieder
alle Pixel einzeln zu betrachten.

Dieses Kapitel berechnet die klassischen einfachen Merkmale eines
binaeren Objekts: Flaeche, Umfang, Schwerpunkt, umschreibendes
Rechteck, Kompaktheit (in zwei Varianten) sowie den polaren Abstand
und die daraus abgeleitete Exzentrizitaet.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "35_vektorisierung"))
from kapitel35_vektorisierung import freeman_kettenkode  # Konturverfolgung aus Kapitel 35


# ------------------------------------------------------------------
# Einfache Merkmale: Flaeche, Schwerpunkt, umschreibendes Rechteck, Umfang
# ------------------------------------------------------------------

def flaeche(bild_bin: np.ndarray) -> int:
    """Flaecheninhalt = Anzahl der Objektpixel. Da der Maßstab eines
    Bildes normalerweise unbekannt ist, zaehlt man schlicht die Pixel."""
    return int(bild_bin.sum())


def schwerpunkt(bild_bin: np.ndarray) -> tuple:
    """Naeherung des physikalischen Schwerpunkts durch den Mittelwert
    der Koordinaten aller Objektpixel (Grauwerte koennten zusaetzlich
    als Gewicht einfliessen, hier gleichgewichtet fuer ein Binaerbild)."""
    zs, ss = np.nonzero(bild_bin)
    return float(zs.mean()), float(ss.mean())


def umschreibendes_rechteck(bild_bin: np.ndarray) -> tuple:
    """Kleinstes achsenparalleles Rechteck, das das Objekt umschliesst:
    (z_min, s_min, z_max, s_max)."""
    zs, ss = np.nonzero(bild_bin)
    return int(zs.min()), int(ss.min()), int(zs.max()), int(ss.max())


def umfang(bild_bin: np.ndarray) -> float:
    """Der Umfang entspricht bei einem diskretisierten Objekt der Laenge
    der Randkontur, berechnet aus dem Freeman-Kettenkode (Kapitel 35).
    Ein reiner Schritt-fuer-Schritt-Zaehler wuerde die Kantenlaenge
    unterschaetzen, da diagonale Schritte tatsaechlich um sqrt(2) statt
    um 1 Pixel voranschreiten -- gerade Richtungscodes (0, 2, 4, 6:
    Ost/Nord/West/Sued) zaehlen daher mit Gewicht 1, ungerade
    (Diagonalen) mit Gewicht sqrt(2)."""
    kette, _ = freeman_kettenkode(bild_bin)
    gewicht = np.where(np.array(kette) % 2 == 0, 1.0, np.sqrt(2))
    return float(gewicht.sum())


# ------------------------------------------------------------------
# Abgeleitete Merkmale: Kompaktheit
# ------------------------------------------------------------------

def kompaktheit(bild_bin: np.ndarray) -> float:
    """K = Umfang^2 / (4*pi*Flaeche). Nur beim Kreis (der kompaktesten
    aller Figuren) gilt K = 1, alle anderen Objekte ergeben K > 1."""
    u = umfang(bild_bin)
    a = flaeche(bild_bin)
    if a == 0:
        return float("inf")
    return (u ** 2) / (4 * np.pi * a)


def kompaktheit_vereinfacht(bild_bin: np.ndarray) -> float:
    """K2 = Flaeche des umschreibenden Rechtecks / Objektflaeche --
    vermeidet die aufwendigere Umfangsberechnung. K2 = 1 fuer ein
    Rechteck, K2 = 4/pi = 1.273 fuer einen Kreis."""
    z0, s0, z1, s1 = umschreibendes_rechteck(bild_bin)
    rechteck_flaeche = (z1 - z0 + 1) * (s1 - s0 + 1)
    a = flaeche(bild_bin)
    if a == 0:
        return float("inf")
    return rechteck_flaeche / a


# ------------------------------------------------------------------
# Polarer Abstand und Exzentrizitaet
# ------------------------------------------------------------------

def polarer_abstand(bild_bin: np.ndarray, kontur: list, anzahl_winkel: int = 360) -> np.ndarray:
    """Berechnet fuer `anzahl_winkel` gleichmaessig verteilte Winkel den
    (normierten) Euklidschen Abstand vom Schwerpunkt zum jeweils in
    dieser Richtung am weitesten aussen liegenden Konturpunkt. Das
    Ergebnis ist unabhaengig von der Objektgroesse (durch die
    Normierung auf [0, 1]) und macht Ecken als lokale Maxima sichtbar."""
    zc, sc = schwerpunkt(bild_bin)
    kontur_arr = np.array(kontur, dtype=np.float64)
    dz = kontur_arr[:, 0] - zc
    ds = kontur_arr[:, 1] - sc
    winkel_kontur = np.arctan2(dz, ds)
    abstand_kontur = np.hypot(dz, ds)

    winkel_raster = np.linspace(-np.pi, np.pi, anzahl_winkel, endpoint=False)
    profil = np.zeros(anzahl_winkel)
    for i, w in enumerate(winkel_raster):
        # kleinster Winkelabstand zu allen Konturpunkten
        differenz = np.abs(np.mod(winkel_kontur - w + np.pi, 2 * np.pi) - np.pi)
        naechste = np.argsort(differenz)[:5]  # ein paar naheliegende Punkte mitteln
        profil[i] = abstand_kontur[naechste].mean()

    if profil.max() > 0:
        profil = profil / profil.max()
    return profil


def exzentrizitaet(profil: np.ndarray) -> float:
    """E = maximaler / minimaler polarer Abstand. Ein Kreis hat E = 1,
    je laenglicher/unregelmaessiger die Form, desto groesser E."""
    if profil.min() < 1e-9:
        return float("inf")
    return float(profil.max() / profil.min())


def anzahl_ecken(profil: np.ndarray, mindestabstand: int = 10, schwelle: float = 0.85) -> int:
    """Zaehlt lokale Maxima im polaren Abstandsprofil oberhalb einer
    Schwelle -- jedes deutliche Maximum entspricht ungefaehr einer Ecke
    des Objekts."""
    n = len(profil)
    kandidaten = []
    for i in range(n):
        umgebung = [profil[(i + k) % n] for k in range(-mindestabstand, mindestabstand + 1)]
        if profil[i] == max(umgebung) and profil[i] >= schwelle:
            kandidaten.append(i)
    # benachbarte Kandidaten (Plateaus) zusammenfassen
    if not kandidaten:
        return 0
    gruppen = 1
    for a, b in zip(kandidaten, kandidaten[1:]):
        if b - a > mindestabstand:
            gruppen += 1
    return gruppen


# ------------------------------------------------------------------
# Testfiguren: Kreis, Quadrat, Fuenfeck-mit-Zacke
# ------------------------------------------------------------------

def shape_index(bild: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Der Shape Index (Koenderink und van Doorn, 1992) beschreibt die
    lokale Form einer Grauwertlandschaft unabhaengig von ihrer
    tatsaechlichen Krümmungsstärke -- nur die FORM zaehlt (Kuppe, Grat,
    Sattel, Rinne, Mulde), nicht wie ausgepraegt sie ist. Berechnet aus
    den zweiten Ableitungen (Hesse-Matrix) des (leicht geglaetteten)
    Bildes:

        S = (2/pi) * arctan( (Ixx+Iyy) / sqrt((Ixx-Iyy)^2 + 4*Ixy^2) )

    S liegt immer zwischen -1 (Mulde/Tal) und +1 (Kuppe/Gipfel); 0
    entspricht einem Sattelpunkt. Anders als die Objektmerkmale von
    oben (die ein GANZES, bereits segmentiertes Objekt beschreiben)
    ist der Shape Index ein PIXELWEISES Merkmal -- man braucht dafuer
    keine vorherige Segmentierung."""
    gy, gx = np.gradient(bild.astype(np.float64))
    gyy, gyx = np.gradient(gy)
    _, gxx = np.gradient(gx)
    # sigma wird hier nur als Glaettungshinweis dokumentiert; die
    # Testbilder dieses Kapitels sind bereits glatt genug fuer stabile
    # zweite Ableitungen ueber np.gradient.
    Ixx, Iyy, Ixy = gxx, gyy, gyx

    nenner = np.sqrt((Ixx - Iyy) ** 2 + 4 * Ixy ** 2) + 1e-12
    # Vorzeichen so gewaehlt, dass ein Gipfel/eine Kuppe S=+1 und eine
    # Mulde/ein Tal S=-1 ergibt (uebliche Konvention).
    return (2 / np.pi) * np.arctan2(-(Ixx + Iyy), nenner)


def sliding_window_histogramm(bild: np.ndarray, fenstergroesse: int = 15,
                               bins: int = 16) -> np.ndarray:
    """Berechnet fuer jedes Pixel ein lokales Histogramm ueber ein
    gleitendes Fenster und fasst es zur lokalen Entropie zusammen -- ein
    Mass dafuer, wie "texturiert" (viele unterschiedliche Grauwerte,
    hohe Entropie) oder wie gleichfoermig (wenige Grauwerte, niedrige
    Entropie) eine Region lokal ist. Anders als ein einziges, globales
    Histogramm (Kapitel 4) zeigt das Sliding-Window-Histogramm, WO im
    Bild sich die Textur aendert."""
    r = fenstergroesse // 2
    gepolstert = np.pad(bild, r, mode="edge")
    Z, S = bild.shape
    entropie_karte = np.zeros((Z, S))
    kanten = np.linspace(bild.min(), bild.max(), bins + 1)

    for z in range(Z):
        for s in range(S):
            fenster = gepolstert[z:z + fenstergroesse, s:s + fenstergroesse]
            histogramm, _ = np.histogram(fenster, bins=kanten)
            p = histogramm / histogramm.sum()
            p_ohne_null = p[p > 0]
            entropie_karte[z, s] = -np.sum(p_ohne_null * np.log2(p_ohne_null))
    return entropie_karte


def testfigur_kreis(groesse: int = 96, radius_anteil: float = 0.3) -> np.ndarray:
    n = groesse
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    cx, cy, r = n / 2, n / 2, n * radius_anteil
    return (((x - cx) ** 2 + (y - cy) ** 2) <= r ** 2).astype(np.uint8)


def testfigur_quadrat(groesse: int = 96, seite_anteil: float = 0.5) -> np.ndarray:
    n = groesse
    bild = np.zeros((n, n), dtype=np.uint8)
    seite = int(n * seite_anteil)
    rand = (n - seite) // 2
    bild[rand:rand + seite, rand:rand + seite] = 1
    return bild


def testfigur_stern(groesse: int = 96, zacken: int = 5) -> np.ndarray:
    n = groesse
    cy, cx = n / 2, n / 2
    r_aussen, r_innen = n * 0.42, n * 0.20
    winkel = np.linspace(0, 2 * np.pi, 2 * zacken, endpoint=False)
    ecken = []
    for i, w in enumerate(winkel):
        r = r_aussen if i % 2 == 0 else r_innen
        ecken.append((cy + r * np.sin(w), cx + r * np.cos(w)))
    ecken = np.array(ecken)

    from matplotlib.path import Path
    pfad = Path(ecken[:, ::-1])  # (x, y)-Reihenfolge fuer Path
    y, x = np.mgrid[0:n, 0:n]
    punkte = np.column_stack([x.ravel(), y.ravel()])
    maske = pfad.contains_points(punkte).reshape(n, n)
    return maske.astype(np.uint8)


def demo():
    figuren = {
        "Kreis": testfigur_kreis(96),
        "Quadrat": testfigur_quadrat(96),
        "Stern (5 Zacken)": testfigur_stern(96, zacken=5),
    }

    fig1, achsen1 = plt.subplots(1, 3, figsize=(10, 4.2))
    ergebnisse = {}
    for ax, (name, bild_bin) in zip(achsen1, figuren.items()):
        _, kontur = freeman_kettenkode(bild_bin)
        a = flaeche(bild_bin)
        u = umfang(bild_bin)
        zc, sc = schwerpunkt(bild_bin)
        z0, s0, z1, s1 = umschreibendes_rechteck(bild_bin)
        k1 = kompaktheit(bild_bin)
        k2 = kompaktheit_vereinfacht(bild_bin)
        profil = polarer_abstand(bild_bin, kontur)
        e = exzentrizitaet(profil)
        ecken = anzahl_ecken(profil)

        ergebnisse[name] = dict(flaeche=a, umfang=u, k1=k1, k2=k2, exzentrizitaet=e, ecken=ecken)

        ax.imshow(bild_bin, cmap="gray")
        ax.plot(sc, zc, "r+", markersize=12, markeredgewidth=2)
        rect = plt.Rectangle((s0, z0), s1 - s0, z1 - z0, fill=False, edgecolor="lime", linewidth=1.2)
        ax.add_patch(rect)
        ax.set_title(f"{name}\nK1={k1:.2f}  K2={k2:.2f}\nE={e:.2f}  Ecken~{ecken}", fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel39_merkmale_uebersicht.png"), dpi=120)

    # --- Polares Abstandsprofil aller drei Figuren im direkten Vergleich ---
    fig2, ax2 = plt.subplots(figsize=(7, 3.5))
    winkel_grad = np.linspace(-180, 180, 360, endpoint=False)
    for name, bild_bin in figuren.items():
        _, kontur = freeman_kettenkode(bild_bin)
        profil = polarer_abstand(bild_bin, kontur)
        ax2.plot(winkel_grad, profil, label=name)
    ax2.set_xlabel("Winkel (Grad)")
    ax2.set_ylabel("normierter polarer Abstand")
    ax2.set_title("Polares Abstandsprofil: Ecken werden zu lokalen Maxima")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel39_polares_profil.png"), dpi=120)

    for name, werte in ergebnisse.items():
        print(f"{name}: Flaeche={werte['flaeche']}, Umfang={werte['umfang']:.1f}, "
              f"K1={werte['k1']:.3f}, K2={werte['k2']:.3f}, "
              f"Exzentrizitaet={werte['exzentrizitaet']:.3f}, Ecken~{werte['ecken']}")
    print("Kapitel 39 Demo abgeschlossen, Grafiken gespeichert.")

    # --- Shape Index auf einem Grauwertbild ---
    testbild_grau_ = testbild_grau(96)
    si = shape_index(testbild_grau_, sigma=2.0)

    fig3, achsen3 = plt.subplots(1, 2, figsize=(8, 3.6))
    achsen3[0].imshow(testbild_grau_, cmap="gray")
    achsen3[0].set_title("Original")
    im = achsen3[1].imshow(si, cmap="coolwarm", vmin=-1, vmax=1)
    achsen3[1].set_title("Shape Index\n(-1=Mulde, 0=Sattel, +1=Kuppe)", fontsize=9)
    plt.colorbar(im, ax=achsen3[1], fraction=0.046)
    for a in achsen3:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel39_shape_index.png"), dpi=120)

    # --- Sliding-Window-Histogramm (lokale Entropie) ---
    rng = np.random.default_rng(7)
    halb_texturiert = testbild_grau_.copy()
    halb_texturiert[:, 48:] += rng.normal(0, 0.08, halb_texturiert[:, 48:].shape)
    halb_texturiert = np.clip(halb_texturiert, 0, 1)
    entropie_karte = sliding_window_histogramm(halb_texturiert, fenstergroesse=11, bins=12)

    fig4, achsen4 = plt.subplots(1, 2, figsize=(8, 3.6))
    achsen4[0].imshow(halb_texturiert, cmap="gray")
    achsen4[0].set_title("Original\n(rechte Hälfte künstlich texturiert)", fontsize=9)
    im2 = achsen4[1].imshow(entropie_karte, cmap="viridis")
    achsen4[1].set_title("Lokale Entropie\n(Sliding-Window-Histogramm)", fontsize=9)
    plt.colorbar(im2, ax=achsen4[1], fraction=0.046)
    for a in achsen4:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel39_sliding_window.png"), dpi=120)
    print("Shape-Index- und Sliding-Window-Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
