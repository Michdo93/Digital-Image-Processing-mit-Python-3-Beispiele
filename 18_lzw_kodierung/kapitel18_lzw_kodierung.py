"""
Kapitel 18 - LZW-Kodierung
========================================================================
Huffman (Kapitel 22) braucht vorab die Häufigkeiten aller Werte, um
einen optimalen Code aufzubauen. Die LZW-Kodierung (benannt nach
Lempel, Ziv und Welch) geht anders vor: Sie braucht keinerlei
Vorwissen über die Daten, sondern baut ihre Übersetzungstabelle
*adaptiv*, während sie die Daten in einem einzigen Durchlauf liest.

Die Grundidee: Wiederkehrende Zeichenketten ("Phrasen") werden nicht
mehrfach übertragen, sondern beim ersten Auftreten in eine Tabelle
aufgenommen und bei jedem weiteren Auftreten nur noch über ihren
Tabellenindex referenziert.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from gdv_utils.testbild import testbild_grau, zu_uint8


# ------------------------------------------------------------------
# LZW-Kodierung und -Dekodierung für eine beliebige Byte-Folge
# ------------------------------------------------------------------

def lzw_kodieren(daten: bytes) -> list:
    """Kodiert eine Byte-Folge nach dem LZW-Verfahren. Die Tabelle
    startet mit den 256 Ein-Byte-Strings (Index 0-255); neue Eintraege
    werden waehrend der Kodierung automatisch angehaengt."""
    tabelle = {bytes([i]): i for i in range(256)}
    naechster_index = 256

    ausgabe = []
    aktuell = bytes([daten[0]])
    for byte in daten[1:]:
        erweitert = aktuell + bytes([byte])
        if erweitert in tabelle:
            aktuell = erweitert  # Tabellen-String weiter aufbauen
        else:
            ausgabe.append(tabelle[aktuell])
            tabelle[erweitert] = naechster_index
            naechster_index += 1
            aktuell = bytes([byte])
    ausgabe.append(tabelle[aktuell])
    return ausgabe


def lzw_dekodieren(kodiert: list) -> bytes:
    """Rekonstruiert die Original-Byte-Folge allein aus der kodierten
    Indexliste -- die Tabelle wird beim Dekodieren parallel und
    identisch zur Kodierung wieder aufgebaut, muss also nicht separat
    mitgeschickt werden."""
    tabelle = {i: bytes([i]) for i in range(256)}
    naechster_index = 256

    kode_alt = kodiert[0]
    ausgabe = bytearray(tabelle[kode_alt])
    zeichen_alt = tabelle[kode_alt]

    for kode in kodiert[1:]:
        if kode in tabelle:
            eintrag = tabelle[kode]
        else:
            eintrag = zeichen_alt + zeichen_alt[:1]  # Sonderfall: Kode noch nicht in Tabelle
        ausgabe.extend(eintrag)
        tabelle[naechster_index] = zeichen_alt + eintrag[:1]
        naechster_index += 1
        zeichen_alt = eintrag

    return bytes(ausgabe)


# ------------------------------------------------------------------
# Anwendung auf ein Bild (zeilenweise, als Byte-Folge der Grauwerte)
# ------------------------------------------------------------------

def bild_lzw_kodieren(bild_uint8: np.ndarray) -> tuple:
    """Kodiert ein Grauwertbild zeilenweise mit LZW und gibt sowohl die
    kodierten Zeilen als auch die benötigte Bitbreite pro Zeile
    zurück (die Tabelle wächst, je grösser sie wird, braucht jeder
    Index mehr Bits)."""
    kodierte_zeilen = []
    for zeile in bild_uint8:
        kodierte_zeilen.append(lzw_kodieren(zeile.tobytes()))
    return kodierte_zeilen


def bild_lzw_dekodieren(kodierte_zeilen: list, spalten: int) -> np.ndarray:
    zeilen = []
    for kodiert in kodierte_zeilen:
        roh = lzw_dekodieren(kodiert)
        zeilen.append(np.frombuffer(roh, dtype=np.uint8))
    return np.stack(zeilen)


def benoetigte_bits(werte: list) -> int:
    """Bitbreite, die noetig ist, um den groessten vorkommenden
    Tabellenindex darzustellen (klassischerweise wird bei LZW die
    Bitbreite dynamisch erhoeht, sobald die Tabelle waechst)."""
    groesster_wert = max(werte) if werte else 0
    return max(8, int(np.ceil(np.log2(groesster_wert + 1))))


def kompressionsrate(bild_uint8: np.ndarray, kodierte_zeilen: list) -> float:
    """Schätzt den Kompressionsfaktor: Originalgrösse (8 Bit/Pixel)
    gegenüber der tatsächlich benötigten Bitbreite pro LZW-Symbol,
    multipliziert mit der Anzahl der LZW-Symbole."""
    original_bits = bild_uint8.size * 8
    kodierte_bits = 0
    for zeile in kodierte_zeilen:
        bits_pro_symbol = benoetigte_bits(zeile)
        kodierte_bits += len(zeile) * bits_pro_symbol
    return original_bits / kodierte_bits


def demo():
    # --- 1) Kleines Text-Beispiel, exakt wie die Tabelle im Buch ---
    text = b"EIN MAL EINS IST EINS"
    kodiert = lzw_kodieren(text)
    dekodiert = lzw_dekodieren(kodiert)
    print(f"Text: {text.decode()!r}")
    print(f"LZW-Kode ({len(kodiert)} Symbole): {kodiert}")
    print(f"Dekodiert: {dekodiert.decode()!r}  (identisch: {dekodiert == text})")

    # --- 2) Anwendung auf ein Testbild mit stark wiederholten Mustern
    #        (ein Schachbrettmuster komprimiert viel besser als Rauschen) ---
    schachbrett = np.zeros((64, 64), dtype=np.uint8)
    block = 8
    for z in range(64):
        for s in range(64):
            schachbrett[z, s] = 220 if ((z // block) + (s // block)) % 2 == 0 else 30

    foto = zu_uint8(testbild_grau(64))
    rng = np.random.default_rng(0)
    rauschen = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)

    bilder = {"Schachbrett": schachbrett, "Testbild (Foto)": foto, "Zufallsrauschen": rauschen}
    raten = {}
    for name, bild in bilder.items():
        kodierte_zeilen = bild_lzw_kodieren(bild)
        rekonstruiert = bild_lzw_dekodieren(kodierte_zeilen, bild.shape[1])
        assert np.array_equal(rekonstruiert, bild), f"Rekonstruktion fuer {name} fehlgeschlagen!"
        raten[name] = kompressionsrate(bild, kodierte_zeilen)

    fig, achsen = plt.subplots(1, 3, figsize=(9, 3.5))
    for ax, (name, bild) in zip(achsen, bilder.items()):
        ax.imshow(bild, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{name}\nKompression: {raten[name]:.2f}x", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel18_lzw_kompression.png"), dpi=120)

    for name, rate in raten.items():
        print(f"{name}: Kompressionsfaktor {rate:.2f}x (verlustfrei rekonstruiert)")
    print("Kapitel 18 Demo abgeschlossen, Grafiken gespeichert.")


if __name__ == "__main__":
    demo()
