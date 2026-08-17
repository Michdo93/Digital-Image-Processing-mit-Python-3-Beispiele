# Was ist ein Testbild – und was hat es mit "Lena" auf sich?

## Was ist ein Testbild?

Ein Testbild ist ein standardisiertes Bild, das in der Bildverarbeitung
gezielt zum Testen, Vergleichen und Bewerten von Algorithmen eingesetzt
wird — etwa für Kompressionsverfahren, Filter, Transformationen oder
Rauschunterdrückung. Wichtige Eigenschaften, die ein gutes Testbild
mitbringen sollte:

- **Reproduzierbarkeit**: Jeder, der denselben Algorithmus testet,
  verwendet exakt dasselbe Bild — Ergebnisse verschiedener Arbeiten
  werden dadurch vergleichbar.
- **Vielfalt an Bildinhalten**: Kanten, Flächen, Texturen, feine
  Details und glatte Farbverläufe in einem einzigen Bild, damit sich
  Algorithmen unter realistischen, aber kontrollierten Bedingungen
  prüfen lassen.
- **Großer Dynamikumfang**: sowohl sehr helle als auch sehr dunkle
  Bildbereiche, um z. B. Kompressions- oder Kontrastverfahren an ihre
  Grenzen zu bringen.
- **Bekannter Ursprung**: damit spätere Forschung nachvollziehen kann,
  unter welchen Bedingungen das Bild entstanden ist.

Bekannte Testbilder in der Bildverarbeitung sind unter anderem *Lena*,
*Peppers*, *Mandrill/Baboon*, *Cameraman* und *Barbara* — meist Teil
größerer Bilddatenbanken wie der USC-SIPI Image Database.

In diesem Buch und im Begleit-Repo verwenden wir eine frei lizenzierte
**Nachstellung** des Lena-Testbilds (mehr dazu weiter unten) als
Standard-Testbild, mit einem synthetischen Ersatzbild als Fallback,
falls die Bilddatei nicht heruntergeladen wurde (siehe
`gdv_utils/testbild.py`). Das löst gleich zwei Probleme: Es gibt keine
Unklarheit über Nutzungsrechte, und das Repo bleibt auch ganz ohne
Download vollständig lauffähig.

## Die Geschichte von "Lena"

Das mit Abstand bekannteste – und zugleich umstrittenste – Testbild der
Bildverarbeitung ist **Lena** (auch *Lenna*). Es zeigt einen
Bildausschnitt (Kopf und Schulter) aus einer Aufnahme, die 1972 als
Ausklapp-Bild ("Centerfold") in einer US-Ausgabe des Männermagazins
*Playboy* erschien; abgebildet ist das schwedische Model Lena Forsén
(damals unter dem Namen Lenna Sjööblom veröffentlicht).

Der Überlieferung nach suchten Forschende am Signal and Image
Processing Institute (SIPI) der University of Southern California 1973
ein neues Testbild für eine Publikation und wollten dafür ein Motiv mit
glänzenden Flächen, feinen Details und einem menschlichen Gesicht. Ein
Kollege soll zufällig mit der entsprechenden Playboy-Ausgabe den Raum
betreten haben. Das Bild wurde per Wirephoto-Scanner eingescannt und
dabei auf 512×512 Pixel zugeschnitten — wodurch das Motiv auf
Schulterhöhe endet. Über die auf Magnetband verteilten Rohdaten
verbreitete es sich in der Forschungsgemeinschaft und wurde ab den
1990er-Jahren, insbesondere nach einer Titelseite der Fachzeitschrift
*Optical Engineering* 1991, zum meistgenutzten Testbild überhaupt.

**Warum das Bild heute kontrovers ist:**
- Es stammt aus einem Erotik-Magazin und wurde ohne wissenschaftlichen
  Bezug ausgewählt — schlicht, weil es zufällig im Raum verfügbar war.
- Kritikerinnen und Kritiker sehen darin eine Objektifizierung von
  Frauen und ein Symbol männlicher Dominanz in technischen Disziplinen.
- Lena Forsén selbst erfuhr erst 1988 von der wissenschaftlichen
  Nutzung ihres Bildes und bat 2019 in der Dokumentation
  *Losing Lena* öffentlich darum, das Bild nicht mehr zu verwenden.
- Mehrere große Fachzeitschriften (u. a. alle Nature-Journals seit
  2019, das Journal of Modern Optics seit 2017) verlangen inzwischen
  eine gesonderte Begründung, falls das Bild dennoch verwendet wird;
  die Society for Industrial and Applied Mathematics schließt
  Einreichungen mit dem Bild grundsätzlich vom Begutachtungsprozess aus.
- Die USC-SIPI-Datenbank selbst führt das Bild inzwischen nicht mehr.

Playboy hat urheberrechtliche Ansprüche an dem Bild nie durchgesetzt,
was seine jahrzehntelange freie Verbreitung erst ermöglicht hat — die
fehlende rechtliche Verfolgung sollte aber nicht mit einer inhaltlichen
Eignung verwechselt werden.

**Konsequenz für dieses Buch:** Statt des Originals verwenden wir eine
2007 entstandene, komplett frei lizenzierte **Nachstellung** des
Lena-Motivs: das Foto *ILena.jpg* von Roberto Bittencourt (Modell: Ila
Fox), veröffentlicht unter der Creative-Commons-Lizenz CC BY-SA 2.5 BR:

<https://commons.wikimedia.org/wiki/File:ILena.jpg>

Diese Nachstellung ist bewusst keine Urheberrechtsverletzung wie das
Original — sie wurde eigens unter einer freien Lizenz aufgenommen —,
kommt der klassischen Bildkomposition aber deutlich näher als ein rein
synthetisches Testbild. Die Datei liegt bereits unter
`testbilder/ILena.jpg` bei (siehe `testbilder/README.md`) und wird von
`gdv_utils/testbild.py` als **Testbild 2** (`testbild_grau()`)
automatisch geladen. Daneben steht mit `testbild_synthetisch()`
weiterhin **Testbild 1** zur Verfügung — ein rein synthetisches Bild
aus Helligkeitsrampe, Kreis und Schachbrettmuster, das ganz ohne
Bilddatei auskommt und gezielt scharfe, exakt bekannte Kanten sowie ein
kontrolliertes Frequenzmuster liefert. Fehlt `ILena.jpg` einmal (z. B.
nach einem frischen Checkout ohne diese Datei), greift `testbild_grau()`
automatisch und ohne Fehlermeldung auf Testbild 1 zurück, damit das
Repo in jedem Fall lauffähig bleibt.

Wer die historische Bedeutung des Original-Lena-Bilds nachvollziehen
möchte, findet unter
<https://de.wikipedia.org/wiki/Lena_(Testbild)> eine ausführliche
Darstellung.
