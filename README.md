# Grafische Datenverarbeitung mit Python 3

Begleit-Repository zum Buch **"Digital Image Processing mit Python 3"**.

Jedes Kapitel des Buchs hat hier einen eigenen Themenordner
(`NN_thema/`), der genau eine eigenständige, vollständig lauffähige
Python-Datei enthält – unabhängig von allen anderen Kapiteln
ausführbar. Jede Datei erklärt im Docstring kurz, worum es geht, und
erzeugt beim Ausführen die Abbildungen, die auch im Buch abgedruckt
sind.

## Verwendung

```bash
git clone https://github.com/Michdo93/Digital-Image-Processing-mit-Python-3-Beispiele.git
cd Digital-Image-Processing-mit-Python-3-Beispiele
pip install -r requirements.txt

# Beispiel: Kapitel 5 (Punktoperationen) ausführen
python3 05_punktoperationen/kapitel05_punktoperationen.py
```

Jedes Skript legt seine erzeugten Abbildungen direkt neben sich selbst
im jeweiligen Themenordner ab.

## Aufbau

- `NN_thema/` – ein Ordner pro Buchkapitel, `NN` ist die Kapitelnummer
  (01–53), `thema` ein sprechender Kurzname.
- `gdv_utils/` – gemeinsam genutzte Hilfsfunktionen, u. a. die beiden
  einheitlichen Testbilder (`testbild_synthetisch`, `testbild_grau`),
  die in den meisten Kapiteln verwendet werden.
- `testbilder/` – Testbilddateien (siehe `docs/00_testbilder_und_lena.md`
  für Details und Lizenzhinweise zum verwendeten Lena-Ersatzbild).

## Philosophie

Alle Algorithmen sind bewusst **von Grund auf** mit NumPy umgesetzt,
nicht mit fertigen Bildverarbeitungsbibliotheken (OpenCV, scikit-image
o. ä.) – das Ziel ist zu verstehen, *wie* die Verfahren funktionieren,
nicht nur, wie man eine Bibliotheksfunktion aufruft. Matplotlib wird
ausschließlich zur Darstellung verwendet, pandas an einer Stelle
(Kapitel 29) zur tabellarischen Auswertung.

## Lizenz

TODO: Lizenz ergänzen.
