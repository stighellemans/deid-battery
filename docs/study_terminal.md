# UZA · terminal voor de revisie

Gebruik dit pakket op de Linux-hoofd-VM van het onderzoek. Het start geen VM, GPU, training of netwerkdienst. De standaardopdracht controleert alleen bestanden, modelversies en de Python-omgeving. De analyses verwerken nota’s binnen de VM. Houd patiëntgegevens, uitvoer per nota, foutlogboeken en klinische gewichten daar.

## 1. Sessie voorbereiden

1. Start alleen de UZA-hoofd-VM voor het afgesproken werkmoment. Open je gebruikelijke Citrix-werkplek en maak daar verbinding met de Linux-hoofd-VM.
2. Download UZA-revisie-bestanden.zip vanuit je eigen Drive naar de Linux-VM voor de aanvullende CPU-proef. Een download in de Windows-sessie is niet automatisch beschikbaar in Linux. Gebruik alleen de toegelaten overdracht. Werk buiten Drive of andere gesynchroniseerde mappen.
3. Haal de code via GitHub in een nieuwe map. Het oude project met de evaluatiegegevens blijft intact. Deze stap gebruikt uitsluitend de openbare code.

```bash
werkmap=$(mktemp -d "$HOME/meddeid-code.XXXXXXXX") &&
cd "$werkmap" &&
git clone --branch experiment/vm-revision --single-branch https://github.com/stighellemans/deid-battery.git &&
git clone https://github.com/stighellemans/deid-schema.git &&
git -C deid-schema switch --detach cfa99eb04e7884a13e05df27f942fa03855f4209 &&
cd deid-battery &&
bash scripts/study_terminal.sh check
```

Open voor de aanvullende proef het afzonderlijke gegevenspakket in een nieuwe privémap. Pas het pad naar Downloads aan waar nodig. Blijf in dezelfde terminal.

```bash
middelen=$(mktemp -d "$HOME/meddeid-bestanden.XXXXXXXX") &&
unzip -q "$HOME/Downloads/UZA-revisie-bestanden.zip" -d "$middelen" &&
export DEID_ASSETS="$middelen/meddeid-uza-assets" &&
bash scripts/study_terminal.sh check
```

## 2. Inventaris beoordelen

Het bronpad is standaard `$HOME/Desktop/admin/deid-battery`. De opdracht gebruikt de bestaande Python-omgeving in die map of anders python3. Wijzig bij een afwijkende installatie alleen de juiste variabele in deze terminal.

```bash
export DEID_ROOT="$HOME/Desktop/admin/deid-battery"
export DEID_PYTHON="$DEID_ROOT/.venv/bin/python"
bash scripts/study_terminal.sh check
```

- Een 1 betekent aanwezig. Een 0 betekent afwezig. Bij `check` worden geen nota’s geopend. Een aanwezig bestand moet tijdens de analyse nog inhoudelijk worden gecontroleerd.
- Voor `saved` zijn input en bundle nodig. Bij synthetic en uza moet final of raw beschikbaar zijn. Er mogen geen twee afzonderlijke uitvoermappen voor hetzelfde systeem bestaan. De historische paden out/runs/MODEL en out/MODEL worden herkend.
- Voor `curve` en `full` zijn ook PyTorch en Transformers in de goedgekeurde omgeving nodig. De regel modelhash geeft alleen herkende modellen. Zowel de oude namen uza_model.pt en synth_model.pt als model.pt en best.pt worden gecontroleerd. De UZA-gewichten blijven op hun oorspronkelijke locatie.
- Het afzonderlijke gegevenspakket levert matched.pt met de synthetische gewichten voor 4.470 nota’s en de tokenizer met configuratie. Als die apart staan, gebruik dan DEID_MATCHED en DEID_ENCODER met absolute paden. Het programma installeert of downloadt niets.

## 3. Heranalyse in volgorde van prioriteit

Begin met de opgeslagen uitvoer. De basisanalyse vereist Python 3.10 of hoger, NumPy en PyYAML.

```bash
bash scripts/study_terminal.sh saved
```

Dit berekent de oorspronkelijke schattingen voor de aanwezige modellen, precisie, dekking per categorie en per nota, gepaarde intervallen, de beschikbare tussenstappen en datum- en leeftijdsvervangingen. Controleer of alle negen systemen vermeld zijn. Alleen als de oorspronkelijke detailtellingen en bootstrapreferentie aanwezig zijn, kun je ook de tellingen onafhankelijk controleren.

```bash
bash scripts/study_terminal.sh counts
```

Als de juiste gewichten beschikbaar zijn, kies daarna **één** van deze opdrachten.

| Opdracht | Aanvullende berekening op CPU |
|---|---|
| `bash scripts/study_terminal.sh curve` | De oorspronkelijke modellen synthetic en uza, negen instellingen per model en alle 81 combinaties. |
| `bash scripts/study_terminal.sh full` | Dezelfde curven plus de evaluatie van het synthetische model met 4.470 nota’s. |

Beide opdrachten controleren ook de uitkomsten uit de oorspronkelijke proef. De aanvullende vergelijking van de naamvariaties onder R3.4 valt hierbuiten. Laat de terminal open tot de melding Klaar. Code 0 betekent voltooid. Na een onderbreking maakt een nieuwe opdracht een nieuwe map.

### Een afgeronde drempelproef uitbreiden

Is het synthetische pakket pas na de start van curve beschikbaar? Wacht op de melding Klaar en geef het absolute pad van die voltooide curve mee aan full. Vervang XXXXXXXX door het achtervoegsel van de gekozen run op dezelfde machine.

```bash
curve="$HOME/meddeid-revision-results/hospital-curve-XXXXXXXX"
bash scripts/study_terminal.sh full "$curve"
```

Dit hergebruikt de twee lokale CPU-scores na controle van de testset, invoer, modelgewichten, tokenizer, vensterinstellingen en scorebestanden. Alleen de extra detector draait opnieuw. De analyse berekent alle rapporten in een nieuwe map en vereist dat de volledige drempelvergelijking identiek is voordat done.json wordt geschreven. De twee sets scores blijven via verwijzingen binnen de VM. Houd beide mappen daar intact zolang de resultaten nodig zijn. Bij een onvolledige of afwijkende bron stopt de opdracht. Gebruik de gewone full zonder extra argument voor een volledig nieuwe berekening.

## 4. Resultaten controleren en afsluiten

Elke opdracht met berekeningen toont een willekeurige werkmap onder `~/meddeid-revision-results`. Alleen het bestand **done.json direct in die map** bevestigt voltooiing. Een summary.json onder review is een tussenstap. Bij een fout blijft de bestaande bron onaangeroerd. Deel voor hulp alleen de vaste statusmelding en de naam van de stap.

- In private staan gevoelige scores en uitvoer per nota. Deze map blijft volledig binnen de VM.
- In review staan lokale rapporten. Controleer de oorspronkelijke tellingen, de referentiecontrole in done.json, ontbrekende systemen en kleine aantallen.
- Een ontbrekend bootstrapbestand beperkt de controle tot de geprogrammeerde referentietellingen. Een afwijking bij de controle vraagt eerst onderzoek naar de bronversie. Bij counts worden alleen de kerntellingen aan de vaste referentie getoetst.
- Er is geen automatische vrijgave. Verplaats alleen expliciet toegestane aggregaten na lokale controle. Upload nooit de hele werkmap.
- Controleer na afloop dat alle processen klaar zijn. Meld af en geef de door jou gestarte Azure-machine vrij. Controleer in Azure de status **Deallocated**. Wie alleen Citrix afsluit, laat de VM draaien.

## Gescheiden huisartsomgeving

De huisarts-VM gebruikte Google Cloud via IAP. Op die VM kan dezelfde codeversie met `DEID_SITE=primary-care bash scripts/study_terminal.sh check` worden gebruikt, gevolgd door saved of counts. Bronpad standaard `$HOME/Desktop/deid-battery`. Gebruik voor deze heranalyse alleen daar toegelaten bestanden. Neem de klinische UZA-gewichten nooit mee. Stop de huisarts-VM na gebruik en controleer de status TERMINATED.

## 5. Eén gecontroleerde tabel per testset terugbrengen

Kies de map van één voltooide opdracht. Geef de voorkeur aan full wanneer die volledig is. Gebruik saved wanneer alleen de bestaande voorspellingen kunnen worden geëvalueerd. Counts heeft een beperktere reeks maten. Stel in dezelfde terminal het exacte pad uit de melding Lokale uitvoer in. De letters XXXXXXXX hieronder zijn een voorbeeld.

```bash
run="$HOME/meddeid-revision-results/hospital-full-XXXXXXXX"
bash scripts/study_terminal.sh prepare "$run"
```

Open in die map de nieuw aangemaakte CSV lokaal. Controleer de testset, het aantal documenten, de aanwezige modellen, de referentiecontrole in done.json, ontbrekende vergelijkingsmodellen en eventuele kleine aantallen. De standaardtabel bevat geen onderverdeling per label. Als resultaten per label nodig en toegestaan zijn, voeg dan bij prepare en pack telkens `--labels` toe en beoordeel die aparte tabel. Bij twijfel blijft het bestand binnen de VM.

Verpak de tabel pas na de controle. Deze opdracht weigert een afwijking tussen de tabel en het lokale rapport. Ze verstuurt niets.

```bash
bash scripts/study_terminal.sh pack "$run"
```

Alleen de vrijgegeven zip, bijvoorbeeld hospital-full.zip, mag via het voor deze testset toegestane kanaal naar de analysecomputer. Gebruik Google Drive alleen als de afspraken van de betreffende instelling dat toestaan. De zip bevat uitsluitend results.csv. De controle op bestandstype, kolommen en toegelaten waarden vervangt de lokale vrijgave niet. Bewaar geen VM-uitvoermap op Drive.

### Op de analysecomputer

Voer dit uit vanuit dezelfde codeversie met de analyseomgeving en dezelfde schemaversie. Geef de bestanden met hun eigenlijke namen op. Combine accepteert één archief per testset en schrijft een nieuw bestand. Het controleert de structuur en oorspronkelijke kerntellingen opnieuw. Het behoudt afzonderlijke uitkomsten per testset en berekent geen gepoolde maat.

```bash
bash scripts/study_terminal.sh combine \
  "$retour/hospital-full.zip" "$retour/primary-care-saved.zip" \
  "$retour/synthetic-full.zip" --output "$retour/overzicht.csv"
```

- `site` is de testset. `model` geeft de trainingsbron en verwerkingsstap aan. `synthetic@meta` is het volledige synthetische model met regels en metadata. `matched@meta` is het kleinere synthetische model. `uza@meta` is het klinische model.
- `estimate` bevat voor prestaties een fractie, voor entiteiten en vervangingen een telling en bij een ingevulde `reference` het verschil model min referentie. Vermenigvuldig de verschillen tussen fracties met 100 voor procentpunten. Een lege cel betekent niet beschikbaar.
- `low95` en `high95` zijn puntgewijze grenzen. `sim_*` zijn simultane grenzen voor de betrokken vergelijkingsreeks. `bonf_*` hoort bij de gevoeligheidsanalyse met Bonferroni. `bh_p` is de verkennende Benjamini–Hochberg-correctie binnen de reeks. Bij `grid_paired` beschrijven `shift` en `reference_shift` de twee detectorinstellingen.
- In `coverage_core` telt een entiteit als volledig gedekt wanneer alle identificerende kerntekens afgeschermd zijn. In `coverage_annotation` moeten alle tekens van die annotatie afgeschermd zijn. `notes_with_misses` telt elke nota met één of meer gemiste tekens één keer. De noemer omvat ook de nota’s zonder annotaties. De 95%-intervallen en verschillen gebruiken 10.000 gepaarde trekkingen op notaniveau. Ze zijn verkennend en puntgewijs.
