"""
Kapitel 40 - Momente-Invarianten (Hu-Momente)
========================================================================
Kapitel 39 hat Fläche, Schwerpunkt, Kompaktheit und den polaren Abstand
als Formmerkmale eingefuehrt. Dieses Kapitel ergaenzt die sieben
Hu-Momente (Ming-Kuei Hu, 1962): sieben Zahlenwerte, die aus den
statistischen Momenten einer Objektflaeche berechnet werden und sich
unter Verschiebung, Rotation UND Skalierung eines Objekts praktisch
nicht aendern -- ideal, um zwei Objekte unabhaengig von Lage, Drehung
und Groesse zu vergleichen.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "39_objektmerkmale"))
from kapitel39_objektmerkmale import testfigur_kreis, testfigur_quadrat, testfigur_stern


# ------------------------------------------------------------------
# 1) Rohmomente, zentrierte Momente, normierte zentrierte Momente
# ------------------------------------------------------------------

def rohmoment(bild_bin: np.ndarray, p: int, q: int) -> float:
    y, x = np.mgrid[0:bild_bin.shape[0], 0:bild_bin.shape[1]]
    return float(np.sum((x ** p) * (y ** q) * bild_bin))


def zentriertes_moment(bild_bin: np.ndarray, p: int, q: int, xs: float, ys: float) -> float:
    y, x = np.mgrid[0:bild_bin.shape[0], 0:bild_bin.shape[1]]
    return float(np.sum(((x - xs) ** p) * ((y - ys) ** q) * bild_bin))


def normiertes_moment(mu_pq: float, mu_00: float, p: int, q: int) -> float:
    """Normierung, die zusaetzlich zur Verschiebungsinvarianz der
    zentrierten Momente auch Skalierungsinvarianz herstellt."""
    exponent = (p + q) / 2.0 + 1.0
    return mu_pq / (mu_00 ** exponent)


# ------------------------------------------------------------------
# 2) Die sieben Hu-Momente
# ------------------------------------------------------------------

def hu_momente(bild_bin: np.ndarray) -> np.ndarray:
    m00 = rohmoment(bild_bin, 0, 0)
    m10 = rohmoment(bild_bin, 1, 0)
    m01 = rohmoment(bild_bin, 0, 1)
    xs, ys = m10 / m00, m01 / m00

    mu = {(p, q): zentriertes_moment(bild_bin, p, q, xs, ys)
          for p in range(4) for q in range(4) if p + q <= 3}

    eta = {(p, q): normiertes_moment(mu[(p, q)], mu[(0, 0)], p, q)
           for (p, q) in mu if (p, q) != (0, 0)}

    e20, e02, e11 = eta[(2, 0)], eta[(0, 2)], eta[(1, 1)]
    e30, e03 = eta[(3, 0)], eta[(0, 3)]
    e12, e21 = eta[(1, 2)], eta[(2, 1)]

    phi1 = e20 + e02
    phi2 = (e20 - e02) ** 2 + 4 * e11 ** 2
    phi3 = (e30 - 3 * e12) ** 2 + (3 * e21 - e03) ** 2
    phi4 = (e30 + e12) ** 2 + (e21 + e03) ** 2
    phi5 = ((e30 - 3 * e12) * (e30 + e12) * ((e30 + e12) ** 2 - 3 * (e21 + e03) ** 2)
            + (3 * e21 - e03) * (e21 + e03) * (3 * (e30 + e12) ** 2 - (e21 + e03) ** 2))
    phi6 = ((e20 - e02) * ((e30 + e12) ** 2 - (e21 + e03) ** 2)
            + 4 * e11 * (e30 + e12) * (e21 + e03))
    phi7 = ((3 * e21 - e03) * (e30 + e12) * ((e30 + e12) ** 2 - 3 * (e21 + e03) ** 2)
            - (e30 - 3 * e12) * (e21 + e03) * (3 * (e30 + e12) ** 2 - (e21 + e03) ** 2))

    return np.array([phi1, phi2, phi3, phi4, phi5, phi6, phi7])


def log_hu_momente(bild_bin: np.ndarray) -> np.ndarray:
    """Die Hu-Momente streuen ueber viele Groessenordnungen; fuer den
    Vergleich ist der (vorzeichenerhaltende) Logarithmus ueblich."""
    phi = hu_momente(bild_bin)
    return -np.sign(phi) * np.log10(np.abs(phi) + 1e-30)


# ------------------------------------------------------------------
# Hilfsfunktionen: Rotation und Skalierung eines Binaerbildes
# ------------------------------------------------------------------

def rotieren_nn(bild_bin: np.ndarray, winkel_grad: float) -> np.ndarray:
    """Rasterbasierte Rotation per Rueckwaertstransformation und
    Nearest-Neighbour -- praktisch fuer beliebige Binaerbilder, aber
    bei duennen, spitzen Formen (wie einem Stern) durch die doppelte
    Diskretisierung (Original-Raster UND Ziel-Raster) nicht ganz
    verzerrungsfrei (siehe Hinweis weiter unten)."""
    Z, S = bild_bin.shape
    phi = np.deg2rad(winkel_grad)
    out = np.zeros_like(bild_bin)
    zm, sm = Z / 2, S / 2
    for z in range(Z):
        for s in range(S):
            dz, ds = z - zm, s - sm
            zq = zm + dz * np.cos(-phi) - ds * np.sin(-phi)
            sq = sm + dz * np.sin(-phi) + ds * np.cos(-phi)
            zq_i, sq_i = int(round(zq)), int(round(sq))
            if 0 <= zq_i < Z and 0 <= sq_i < S:
                out[z, s] = bild_bin[zq_i, sq_i]
    return out


def skalieren_nn(bild_bin: np.ndarray, faktor: float) -> np.ndarray:
    Z, S = bild_bin.shape
    out = np.zeros_like(bild_bin)
    zm, sm = Z / 2, S / 2
    for z in range(Z):
        for s in range(S):
            zq = zm + (z - zm) / faktor
            sq = sm + (s - sm) / faktor
            zq_i, sq_i = int(round(zq)), int(round(sq))
            if 0 <= zq_i < Z and 0 <= sq_i < S:
                out[z, s] = bild_bin[zq_i, sq_i]
    return out


def testfigur_pfeil_transformiert(groesse: int = 96, winkel_grad: float = 0.0,
                                   skala: float = 1.0) -> np.ndarray:
    """Ein bewusst UNsymmetrischer Pfeil (keine Rotations- oder
    Spiegelsymmetrie), als Polygon mit Rotation und Skalierung bereits
    an den Eckpunkten angewendet -- fuer den Invarianznachweis der
    Hu-Momente besser geeignet als ein Stern oder Kreis. Bei Formen mit
    hoher Rotationssymmetrie (z.B. ein 5-zackiger Stern) verschwinden
    naemlich die Hu-Momente phi2 bis phi7 fast vollstaendig (sie werden
    exakt 0 fuer die ideale, kontinuierliche Form) -- ein Vergleich
    solcher Werte ueber log10() verstaerkt dann winziges
    Rasterisierungsrauschen zu scheinbar riesigen Unterschieden, obwohl
    beide Werte in Wirklichkeit einfach nur 'ungefaehr 0' sind."""
    n = groesse
    cy, cx = n / 2, n / 2
    # unsymmetrisches Pfeil-Polygon in normierten Koordinaten [-1, 1]
    basis = np.array([
        [-0.90, -0.60], [0.50, -0.90], [0.95, 0.10],
        [0.30, 0.80], [-0.40, 0.95], [-0.85, 0.20],
    ])
    phi0 = np.deg2rad(winkel_grad)
    drehmatrix = np.array([[np.cos(phi0), -np.sin(phi0)], [np.sin(phi0), np.cos(phi0)]])
    gedreht = basis @ drehmatrix.T
    ecken_xy = gedreht * (n * 0.35 * skala) + np.array([cx, cy])

    from matplotlib.path import Path
    pfad = Path(ecken_xy)
    y, x = np.mgrid[0:n, 0:n]
    punkte = np.column_stack([x.ravel(), y.ravel()])
    maske = pfad.contains_points(punkte).reshape(n, n)
    return maske.astype(np.uint8)


def demo():
    pfeil = testfigur_pfeil_transformiert(96)
    pfeil_verschoben = np.roll(pfeil, shift=(8, -5), axis=(0, 1))
    pfeil_gedreht = testfigur_pfeil_transformiert(96, winkel_grad=37)
    pfeil_skaliert = testfigur_pfeil_transformiert(96, skala=0.7)
    quadrat = testfigur_quadrat(96)
    kreis = testfigur_kreis(96)
    stern = testfigur_stern(96)

    varianten = {
        "Original": pfeil,
        "Verschoben": pfeil_verschoben,
        "Gedreht (37 Grad)": pfeil_gedreht,
        "Skaliert (0.7x)": pfeil_skaliert,
    }

    fig1, achsen1 = plt.subplots(1, 4, figsize=(11, 3.2))
    for ax, (titel, figur) in zip(achsen1, varianten.items()):
        ax.imshow(figur, cmap="gray")
        ax.set_title(titel, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel40_varianten.png"), dpi=120)

    # --- Vergleich: Hu-Momente ueber alle Varianten des Pfeils hinweg,
    #     sowie zum Vergleich Quadrat, Kreis und Stern (klar andere Formen) ---
    alle_formen = {
        "Pfeil (Original)": pfeil,
        "Pfeil (verschoben)": pfeil_verschoben,
        "Pfeil (gedreht)": pfeil_gedreht,
        "Pfeil (skaliert)": pfeil_skaliert,
        "Quadrat": quadrat,
        "Kreis": kreis,
        "Stern": stern,
    }
    log_hu_werte = {name: log_hu_momente(f) for name, f in alle_formen.items()}

    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    x = np.arange(7)
    for name, werte in log_hu_werte.items():
        stil = "--" if name == "Pfeil (Original)" else "-"
        ax2.plot(x, werte, marker="o", label=name, linestyle=stil)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"$\\phi_{i+1}$" for i in range(7)])
    ax2.set_ylabel("$-\\mathrm{sign}(\\phi)\\cdot\\log_{10}|\\phi|$")
    ax2.set_title("Hu-Momente (log-skaliert): Pfeil-Varianten vs. andere Formen")
    ax2.legend(fontsize=7, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel40_hu_vergleich.png"), dpi=120)

    # --- Quantitativer Vergleich: euklidischer Abstand im Hu-Merkmalsraum ---
    # Nur phi1-phi4 werden fuer den Abstand verwendet: phi5-phi7 sind fuer
    # die meisten Formen um Groessenordnungen kleiner und liegen oft nahe
    # an der numerischen Rauschgrenze -- ihr Logarithmus reagiert dann
    # empfindlich auf minimales Rasterisierungsrauschen, obwohl die
    # zugrunde liegenden Werte sich kaum unterscheiden. In der Praxis
    # werden phi1-phi4 daher meist als die robusteren Merkmale verwendet.
    referenz = log_hu_werte["Pfeil (Original)"][:4]
    print("Euklidischer Abstand zu 'Pfeil (Original)' (nur phi1-phi4, log-skaliert):")
    for name, werte in log_hu_werte.items():
        abstand = np.linalg.norm(werte[:4] - referenz)
        print(f"  {name:24s}: {abstand:.4f}")

    print("Kapitel 40 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
