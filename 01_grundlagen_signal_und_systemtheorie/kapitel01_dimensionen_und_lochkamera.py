"""
Kapitel 1: Grundlagen - Bildverarbeitung als Signal- und Systemtheorie
Demonstriert:
  1) Ein 1D-, 2D- und 3D-Signal im Vergleich (Konzept der Dimensionen)
  2) Die Lochkamera-Projektionsformel (Bildentstehung auf dem Sensor)
"""
import os
import numpy as np
import matplotlib.pyplot as plt

# --- Teil 1: Dimensionen eines Signals -----------------------------------

# 1D-Signal: eine Zeitreihe, z.B. ein Audiosample f(t)
t = np.linspace(0, 1, 500)
signal_1d = np.sin(2 * np.pi * 5 * t) + 0.3 * np.sin(2 * np.pi * 40 * t)

# 2D-Signal: ein Graustufenbild f(x, y) - unser Testbild
bild_2d = plt.imread("testbilder/ILena.jpg")
if bild_2d.ndim == 3:
    bild_2d = bild_2d.mean(axis=2)

# 3D-Signal: ein Bildstapel/Video f(x, y, t) - drei "Frames" mit
# wanderndem Kreis, um die zusaetzliche Zeit-/Tiefendimension zu zeigen
groesse = 64
frames = []
for i, mx in enumerate([16, 32, 48]):
    yy, xx = np.mgrid[0:groesse, 0:groesse]
    frame = ((xx - mx) ** 2 + (yy - 32) ** 2 < 10 ** 2).astype(float)
    frames.append(frame)
stapel_3d = np.stack(frames, axis=0)  # Form: (t, y, x)

fig, achsen = plt.subplots(1, 3, figsize=(12, 4))

achsen[0].plot(t, signal_1d, color="tab:blue")
achsen[0].set_title("1D-Signal: f(t)")
achsen[0].set_xlabel("Zeit t")
achsen[0].set_ylabel("Amplitude")

achsen[1].imshow(bild_2d, cmap="gray")
achsen[1].set_title("2D-Signal: f(x, y)")
achsen[1].axis("off")

achsen[2].imshow(stapel_3d[1], cmap="gray")
achsen[2].set_title("3D-Signal: f(x, y, t)\n(hier: mittlerer Frame gezeigt)")
achsen[2].axis("off")

plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel01_dimensionen.png"), dpi=150)
plt.close()

# --- Teil 2: Die Lochkamera-Projektionsformel ----------------------------
# Ein Objekt der Hoehe H im Abstand D vor der Lochkamera erzeugt auf dem
# Sensor im Abstand f (Brennweite) hinter der Lochblende ein Bild der
# Hoehe h. Strahlensatz: h / f = H / D  =>  h = H * f / D

H = 1.8   # Objekthoehe in Metern (z.B. ein Mensch)
f = 0.05  # "Brennweite" in Metern (Abstand Lochblende-Sensor)
D = np.linspace(1, 20, 200)  # Objektabstand von 1 bis 20 Metern

h = H * f / D  # Bildhoehe auf dem Sensor in Metern

plt.figure(figsize=(6, 4))
plt.plot(D, h * 1000, color="tab:red")  # in mm fuer bessere Lesbarkeit
plt.xlabel("Objektabstand D (m)")
plt.ylabel("Bildhoehe auf dem Sensor h (mm)")
plt.title("Lochkamera: Bildhoehe in Abhaengigkeit vom Objektabstand")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel01_lochkamera.png"), dpi=150)
plt.close()

print(f"Bei D=5m ergibt sich eine Bildhoehe von h={H*f/5*1000:.2f} mm auf dem Sensor.")
