# Roadmap di sviluppo – dce-habitat-causal

Il piano segue la proposta aggiornata: habitat, valore incrementale oltre il sottotipo e mediazione causale.

## Panoramica

| Fase | Periodo | Cosa produce |
|---|---|---|
| 0. Setup e studio | Giorni 1-3 | Ambiente pronto, dati scaricati, prime letture |
| 1. Esplorazione dei dati | Settimana 1 | Coorte definita, tabella descrittiva |
| 2. Mappe di enhancement | Settimane 1-2 | Mappe PE, SER e wash-out per ogni paziente |
| 3. Clustering degli habitat | Settimana 2-3 | Mappe di habitat |
| 4. Biomarcatori | Settimana 3 | Tabella di feature, una riga per paziente |
| 5. Modelli predittivi | Settimana 4 | AUC con intervalli di confidenza e confronti |
| 6. Analisi causale | Settimane 4-5 | DAG, stime di effetto e mediazione, test di robustezza |

---

## Fase 0: Setup e studio (giorni 1-3)

**Cosa fare**
- Leggi tre paper: Fridman (BreastDCEDL), Kuhl 1999 e Hylton 2012.
- Prepara l'ambiente Python con `nibabel`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `statsmodels`, `dowhy`.
- Scarica `BreastDCEDL_metadata_min_crop.csv` e `BreastDCEDL_demo_data.tar.gz` (55 MB).
- Lancia il notebook demo per vedere com'è fatto un paziente.

**Come.** Scarica prima la demo e verifica di saper aprire un NIfTI e la sua maschera. Solo dopo scarica gli archivi grandi: `ISPY1_min_crop` (1,3 GB) e `ISPY2_min_crop` (13,6 GB).

**Attenzione allo spazio su disco.** Servono circa 25-40 GB liberi. Scelta adottata: estrazione in streaming con `scripts/download_data.sh` (circa 34 GB liberi disponibili). Alternative:
- liberare spazio sul Mac;
- usare un disco esterno;
- lavorare su Google Colab con i dati su Google Drive.

Decidilo subito, perché se la scelta arriva tardi blocca tutto il resto.

**Perché.** I problemi tecnici (formati, spazio, librerie) vanno risolti prima di iniziare. Le tre letture ti danno il vocabolario minimo per capire cosa stai calcolando.

**Decisioni prese** (script `scripts/download_data.sh` e `src/00_check_setup.py`, riepilogo in `outputs/check_setup_report.txt`)
- **Dataset**: BreastDCEDL, versione **MinCrop**, Zenodo record **18114231**, licenza CC BY-NC 4.0 (Fridman et al. 2026). Metadati in `BreastDCEDL_metadata_min_crop.csv`: 2.070 righe e 29 colonne (I-SPY1 172, I-SPY2 982, Duke 916), conteggi coincidenti con il paper.
- **Scaricamento**: metadati e demo l'11/11/2026, I-SPY1 il 12/11/2026, con estrazione in streaming (l'archivio non viene salvato). I-SPY2 non è ancora scaricata.
- **Software** (da citare nei metodi): Python 3.14.0, numpy 2.5.4, scipy 1.18.1, pandas 3.1.1, nibabel 5.5.0, scikit-learn 1.9.1, statsmodels 0.15.0, dowhy 0.8, matplotlib 3.11.2. `requirements.txt` non fissa le versioni, quindi vanno ricontrollate se l'ambiente viene ricreato.
- **Riproducibilità**: tutte le estrazioni casuali usano il seme fisso 0 (Fase 3). Gli output in `outputs/` non sono versionati, ma si rigenerano lanciando gli script in ordine.

---

## Fase 1: Esplorazione dei dati e definizione della coorte (settimana 1)

**Cosa fare**
- Filtra il CSV tenendo solo I-SPY1 e I-SPY2, con pCR disponibile e maschera presente.
- Costruisci la "Tabella 1": numero di pazienti, età, HR, HER2, sottotipo e tasso di pCR, sia in totale sia per sottotipo e per coorte.
- Controlla la colonna `test`, cioè lo split train/val/test.

**Come**
- Usa `pandas`. Confronta i tuoi conteggi con quelli pubblicati nel paper BreastDCEDL: se tornano, stai leggendo i dati nel modo giusto.
- Guarda come varia la pCR tra sottotipi. Questa variazione è proprio il confondimento che dovrai gestire nell'analisi causale.

**Perché.** Devi sapere esattamente su quali pazienti lavori e perché escludi Duke (niente maschere voxel e pCR solo per un terzo dei casi). La Tabella 1 serve anche nella tesi.

**Decisioni prese** (script `src/01_cohort.py`, riepilogo in `outputs/cohort_report.txt`)
- **Criteri di inclusione**: I-SPY1 + I-SPY2 (1.154) → pCR disponibile (1.154) → HER2 disponibile (1.149; esclusi ISPY1_1142, 1144, 1159, 1173, 1192) → fasi early e late distinte (**1.148**; escluso ISPY1_1139, che ha early = late = acquisizione 2, quindi SER e variazione tardiva non sarebbero calcolabili). Coorte finale: 166 I-SPY1, 982 I-SPY2.
- **Split** (colonna `test`): 0 = train, 1 = test, 2 = validation → 884 / 132 / 132. La mappatura è confermata dai conteggi del paper sul dataset completo (1.532 / 268 / 270, tutti coincidenti).
- **Età**: mancante per 3 pazienti I-SPY2 (ISPY2-111004, ISPY2-149654, ISPY2-282082, tutte nel train). La colonna `age` resta originale, `age_imputed` usa la mediana del solo training set (49 anni) e `age_was_imputed` segnala i casi. La Tabella 1 riporta l'età senza imputazione.
- **Menopausa**: solo descrittiva (Tabella 1, con i mancanti). Non entra nei modelli né nel DAG: manca per tutta I-SPY1 e per 38 pazienti I-SPY2. Codifica 0 = pre, 1 = post, verificata con l'età (mediane 43 e 57 anni).
- **Sottotipo**: 3 categorie come sottotipo principale (HR+/HER2−, HER2+, triplo negativo, come `HR_HER2_STATUS`), più il dettaglio a 4 categorie (HER2+ diviso in HR+/HER2+ e HR−/HER2+).
- **Tabella 1**: mediana [IQR] per le variabili continue, n (%) per le categoriche, mancanti come riga esplicita, nessun p-value. File completi in `outputs/table1.md` e `outputs/pcr_by_subtype.csv`. Numeri principali (totale, poi I-SPY1 / I-SPY2):
  - età 49,0 [41,0–56,0] anni (48,7 / 49,0);
  - HR+ 54,9%, HER2+ 25,8% (32,5% / 24,6%);
  - sottotipo HR+/HER2− 39,2%, HER2+ 25,8%, triplo negativo 35,0% (in I-SPY1: 41,6%, 32,5%, 25,9%);
  - volume tumorale 14,7 [6,6–31,3] cm³;
  - **pCR 31,5%** (27,7% / 32,2%; train 31,2%, val 32,6%, test 32,6%);
  - **pCR per sottotipo** (totale): HR+/HER2− 15,8%, HER2+ 45,9%, triplo negativo 38,6%. Nel dettaglio a 4 categorie: HR+/HER2+ 35,6%, HR−/HER2+ 62,1%. In I-SPY1: HR+/HER2− 10,1%, HER2+ 46,3%, triplo negativo 32,6%.
- **Verifiche sui dati**: `tum_vol` è in **cm³**. Sui pazienti demo I-SPY il PE minimo nella maschera è esattamente 0,70, quindi le maschere contengono solo tessuto che capta contrasto.
- **File I-SPY1** (scaricati il 12/11/2026 in `data/ispy1/BreastDCEDL_ISPY1_min_crop/`, 172 maschere e 516 fasi): tutte le 166 pazienti della coorte hanno la maschera e le 3 fasi indicate dal CSV, con shape coerenti. I-SPY2 non è ancora verificata.
- **Tumore tagliato dal ritaglio MinCrop**: nuova colonna `mask_frac_in_crop` in `cohort.csv`, pari al volume della maschera nel ritaglio / `tum_vol` (4 decimali); < 1 = flag. In I-SPY1 sono segnalati 6 pazienti: ISPY1_1120 (0,59), 1205 (0,72), 1025 (0,84), 1035 (0,92), tagliati in z (la maschera tocca la prima e l'ultima fetta del ritaglio); ISPY1_1064 (0,999), tagliato in z ma in modo trascurabile; ISPY1_1103 (0,9996), che non tocca i bordi, con una differenza di circa 35 voxel di origine non chiara. **Restano nella coorte**; il volume si prende sempre da `tum_vol`; nelle Fasi 4-5 le analisi principali si ripetono escludendoli (analisi di sensibilità, soglia da decidere).
- **Bozza del DAG** (`src/dag.py` → `outputs/dag.gml` per DoWhy e `outputs/dag_bozza.png` per il relatore). 7 nodi, 17 frecce:
  - esposizione: sottotipo (HR, HER2); esito: pCR;
  - mediatori in sequenza: **volume tumorale → habitat** (sottotipo → volume → habitat → pCR; volume → pCR). Così si può vedere se gli habitat aggiungono qualcosa oltre alla dimensione del tumore;
  - confondenti da aggiustare: **età** (→ sottotipo, volume, habitat, pCR) e **coorte** I-SPY1/I-SPY2 (→ sottotipo per i criteri di arruolamento, → volume per la dimensione minima richiesta, → habitat per scanner e protocollo, → trattamento, → pCR), più un'analisi di sensibilità sulla sola I-SPY2;
  - **trattamento come nodo non osservato** (sottotipo → trattamento → pCR; coorte → trattamento). Non è un genitore degli habitat, che sono misurati prima della terapia. Limite: l'effetto "diretto" del sottotipo comprende anche quello della terapia.
  - *Punti aperti per la Fase 6*: (a) il volume dipende dal sottotipo e influenza sia gli habitat sia la pCR, quindi la mediazione va impostata con mediatori multipli in sequenza (effetto via volume ed effetto via habitat oltre il volume) e non con un singolo mediatore; (b) come codificare l'esposizione, visto che il sottotipo ha 3 categorie (confronti a coppie o HR e HER2 separati). (c) il DAG non si può dimostrare con i dati: va giustificato freccia per freccia (biologia o letteratura), comprese le frecce assenti, e se ne valuta la robustezza con i test di confutazione, l'E-value e grafi alternativi (per esempio senza volume → habitat). Mancano ancora la motivazione scritta delle frecce dell'età (età → sottotipo, volume, habitat, pCR) e di sottotipo → volume, e quella delle frecce assenti (per esempio età → trattamento). Il grafo ha 17 frecce su 7 nodi, quindi implica poche indipendenze verificabili sui dati: da dire nella tesi.

**Checkpoint con il relatore.** Mostragli la coorte e una prima bozza del DAG, e fagli approvare la riformulazione della parte causale (§3.6 della proposta).

---

## Fase 2: Preprocessing e mappe di enhancement (settimane 1-2)

**Cosa fare.** Per ogni paziente:
1. Carica le 3 fasi (pre, early, late) e la maschera.
2. Calcola voxel per voxel dentro la maschera:
   - **PE = (early − pre) / pre**: quanto e quanto in fretta il tumore si illumina;
   - **SER = (early − pre) / (late − pre)**: cosa succede dopo, con SER > 1 per il wash-out, ≈ 1 per il plateau e < 1 per la crescita continua;
   - **variazione tardiva = (late − early) / early**.
3. Salva le mappe in file `.npy`.

**Come**
- Gestisci le divisioni per zero e i valori negativi, per esempio escludendo i voxel con enhancement sotto una soglia minima, come nel trial I-SPY.
- Fai un controllo visivo su circa 10 pazienti: sovrapponi le mappe all'immagine e verifica che abbiano senso.
- Scrivi una sola funzione `process_patient(pid)` e lanciala in ciclo su tutti.

**Perché.** Queste mappe sono il "segnale biologico" (vascolarizzazione e permeabilità) su cui si costruisce tutto il resto. Usare misure relative come PE e SER, invece di intensità grezze, rende confrontabili pazienti esaminati con scanner diversi.

**Decisioni prese** (script `src/02_maps.py`, test `tests/test_02_maps.py`, riepilogo in `outputs/maps_report.txt` e `outputs/maps_qc.csv`)
- **Voxel validi = maschera e PE ≥ 0,70** (definizione FTV del trial, Hylton 2012), per analizzare lo stesso tipo di tessuto in tutte le pazienti. Le tre mappe sono comunque calcolate su tutta la maschera e salvate, così un'analisi di sensibilità "tutta la maschera" non richiede di ricalcolarle.
- **Rapporti non calcolabili = NaN**, mai 0 o un valore di comodo: PE e variazione tardiva se pre ≤ 0, SER se late − pre ≤ 0. Un voxel con SER NaN resta valido per le altre mappe.
- **Nessun taglio dei valori estremi in Fase 2**: si decide in Fase 3, insieme al clustering.
- **Esclusione per problemi di acquisizione: regola oggettiva**, decisa dopo il controllo visivo e senza guardare la pCR. Una paziente è esclusa (colonna `exclude` in `maps_qc.csv`) in due casi:
  - il rapporto early/pre o late/pre dell'**intensità mediana del tessuto fuori dal tumore** esce da **[0,9; 2,5]**. Il "fondo" è il tessuto a più di 5 voxel dalla maschera, con pre sopra la mediana del volume (per togliere l'aria). Se cambia la luminosità di un'intera fase, il problema è il guadagno o la serie acquisita, non la biologia. Nella coorte questi rapporti hanno l'1°–99° percentile in 0,93–1,97;
  - meno del **50% dei voxel** della maschera è valido.

  Le mappe delle escluse restano salvate, per l'analisi di sensibilità. Le soglie vengono dalla distribuzione di I-SPY1 e **vanno ricontrollate su I-SPY2**.
  Il flag informativo (> 10% della maschera con PE < 0,70 o con late ≤ pre) resta solo come segnalazione.
- **Formato**: un `.npz` compresso per paziente in `outputs/maps/`, ritagliato sul riquadro della maschera, in float32. Contiene `pe`, `ser`, `late`, `valid`, `reason`, la posizione del ritaglio, la shape originale e lo spacing. Per I-SPY1 occupa 47 MB in tutto.
- **Tolleranza ±5%** sulla variazione tardiva: solo per le frazioni descrittive (wash-out, plateau, crescita continua). Stesso valore in El Khouli 2009 (PMID 19770298), che però calcola la differenza rispetto alla pre e non alla early; altri studi usano ±10%.
- **Verifiche sui file**: gli assi sono **(z, y, x)**. L'header NIfTI dichiara uno spacing di 1×1×1 mm, che è falso: lo spacing va preso dal CSV (`slice_thick`, `xy_spacing`).

**Risultati su I-SPY1** (166 pazienti, 4.082.057 voxel nelle maschere)
- Voxel validi: 3.958.905 (97,0%). Le 123.152 esclusioni per PE < 0,70 riguardano 17 pazienti; 149 pazienti hanno il 100% dei voxel validi. Quindi la verifica "PE minimo = 0,70" fatta in Fase 1 sui pazienti demo non vale per tutta la coorte.
- SER non calcolabile nello 0,19% dei voxel validi (7.647 voxel, 7 pazienti).
- Sui voxel validi: PE con mediana 1,80 (p1–p99: 0,74–5,19, massimo 61); SER con mediana 1,01 (p1–p99: 0,46–3,20, massimo 657). Forma della curva: 40,5% wash-out, 20,1% plateau, 39,4% crescita continua.
- **Problemi di acquisizione** (controllo visivo e rapporto tra le fasi dell'intensità mediana del tessuto fuori dal tumore, che nella coorte ha mediana 1,31 per early/pre e 1,35 per late/pre):
  - ISPY1_1156: la fase early non mostra enhancement (è uguale alla pre), che compare solo nella late. Restano validi 380 voxel su 83.854;
  - ISPY1_1148: late più scura in tutta l'immagine (fondo late/pre = 0,49);
  - ISPY1_1193: late satura (fondo late/pre = 13,4). Non segnalata dalla regola sui soli voxel tumorali;
  - ISPY1_1042: fondo late/pre = 0,80 (late/early = 0,54);
  - ISPY1_1069 e ISPY1_1077: early più scura della pre nel fondo (0,67 e 0,85), quindi PE sottostimato;
  - ISPY1_1228: nessuna anomalia del fondo. I voxel con PE < 0,70 stanno su pelle e vasi inclusi nella maschera, e la soglia li esclude.
- **Esito della regola**: escluse **6 pazienti** (1042, 1069, 1077, 1148, 1156, 1193), le stesse individuate a vista; ISPY1_1228 resta inclusa. **Coorte I-SPY1 per gli habitat: 160 pazienti**. Nelle incluse:
  - voxel validi: 99,05%;
  - SER mediano per paziente tra 0,65 e 1,39 (prima dell'esclusione arrivava a 11,1);
  - variazione tardiva mediana per paziente tra −0,20 e +0,26;
  - forma della curva: 40,5% wash-out, 20,3% plateau, 39,2% crescita continua.
- **Limite del controllo sul fondo**: in circa 15 pazienti le intensità del fondo sono interi piccoli (mediana 4–16), quindi il rapporto procede a scatti (per esempio 4→5 = 1,25). Le due esclusioni ai margini (1069 e 1077) sono confermate anche dalla media (0,74 e 0,82). La media però non è stata scelta perché sensibile agli estremi: segnalerebbe ISPY1_1187, che al controllo visivo è normale (un tumore grande ed eterogeneo).
- *Punti aperti per la Fase 3*:
  - (a) in alcune pazienti normali (per esempio ISPY1_1107) si vede un bordo di falso wash-out, probabilmente dovuto a un leggero movimento tra early e late (le fasi non sono registrate tra loro). Da valutare, per esempio erodendo la maschera di un voxel;
  - (b) **le tre mappe contengono solo due informazioni indipendenti**. Vale infatti variazione tardiva = PE/(1+PE) · (1/SER − 1), perché tre immagini, una volta normalizzate rispetto alla pre, lasciano due gradi di libertà. Da decidere quali variabili dare al clustering (per esempio PE e SER, oppure tutte e tre).
- **Cosa sono le mappe**: sono misure **semi-quantitative**, non grandezze fisiche assolute. Sono rapporti di intensità di segnale, adimensionali e dipendenti dal protocollo (tempi delle fasi, sequenza). Non misurano la concentrazione del mezzo di contrasto, né parametri farmacocinetici come Ktrans: con circa 2 minuti tra le fasi non sono stimabili (Hylton 2012). Sono però indicatori indiretti della fisiologia:
  - **PE** riflette quanto contrasto arriva in fretta, cioè perfusione, densità dei vasi e permeabilità;
  - **SER** e **variazione tardiva** riflettono cosa succede dopo: il wash-out, associato a una maggiore densità di vasi (Esserman 1999, 32 pazienti), contro l'accumulo continuo. Sono indicatori indiretti;
  - essendo rapporti rispetto alla pre, si annulla la scala di intensità propria di ogni esame, e questo li rende confrontabili tra pazienti e scanner.

  Servono come "coordinate" di ogni voxel per il clustering degli habitat (Fase 3).

**Estensione a I-SPY2** (28/12/2026, senza leggere la pCR)
- **File**: archivio `BreastDCEDL_ISPY2_min_crop.tar.gz` (13,63 GB, MD5 uguale a quello di Zenodo). Tutte le 982 pazienti hanno maschera e 3 fasi, con shape coerenti (256×256 nel piano). Nessun tumore è tagliato dal ritaglio (`mask_frac_in_crop` = 1 per tutte); in 17 pazienti la maschera tocca la prima o l'ultima fetta, ma il volume coincide con `tum_vol`.
- **Correzione di un errore nei metadati**: ISPY2-726091 e ISPY2-934459 (entrambe del training) hanno immagini native 128×128, portate a 256×256 copiando ogni pixel in un blocco 2×2. Il CSV riporta però il pixel nativo, quindi il volume della maschera risultava 4 volte `tum_vol`. Il lato del pixel è stato dimezzato (`pixel_spacing` in `src/02_maps.py`) e il volume torna. PE e variazione tardiva non cambiano; cambiano le misure in mm³ e mm² della Fase 4.
- **Regressione**: con gli script aggiornati, le 166 mappe di I-SPY1 e la loro tabella di controllo sono identiche a prima.
- **Tempi delle fasi**: "late" è l'acquisizione 2 o 5 in I-SPY1 e quasi sempre la 5 o la 6 in I-SPY2, ma i tempi nominali coincidono: circa 2,5 min (early) e 7,5 min (late) in entrambi i trial. I tempi reali di ogni paziente non sono nel dataset (limite).
- **Soglie di esclusione: confermate senza modifiche** (decisione dell'utente, 28/12/2026). Escludono **17 pazienti I-SPY2** su 982 (13 train, 2 val, 2 test):
  - **4 per il fondo** sopra 2,5: ISPY2-172168, 246134, 493519, 960490 (rapporti massimi tra 2,57 e 3,32). A occhio le immagini sembrano normali; non si distingue una forte captazione del tessuto sano da una pre troppo scura. In I-SPY2 il fondo è in generale più alto (mediana early/pre 1,45 e late/pre 1,57, 99° percentile 2,29 per entrambi);
  - **13 per meno del 50% di voxel validi** (dall'1,4% al 46,1%). **Non è un problema di acquisizione**: in 33 pazienti I-SPY2 il PE minimo nella maschera è tra 0,30 e 0,60, quindi la maschera sembra costruita con una soglia più bassa di 0,70. Sono tumori a bassa captazione: di quei 33, 13 scendono sotto il 50% e 20 restano incluse con i soli voxel a PE ≥ 0,70. Sottotipi delle 13: 6 HR+/HER2−, 4 HER2+, 3 triplo negativo.
- **Sensibilità prevista per la Fase 5**: rimettere dentro le 17, usando per le 13 a bassa captazione tutta la maschera.
- **Alternative scartate**: *recuperare le 13 nell'analisi principale con la loro soglia ridotta* ("voxel valido" avrebbe un significato diverso solo per loro); *allargare l'intervallo del fondo* (sarebbe una soglia adattata ai dati appena visti).
- **Coorte per gli habitat: 1.125 pazienti** (866 train, 129 val, 130 test): I-SPY1 160 (95 / 32 / 33) e I-SPY2 965 (771 / 97 / 97).
- **Confronto tra le coorti** (mediana dei valori mediani per paziente, incluse): PE 1,54 in I-SPY1 e 1,17 in I-SPY2; variazione tardiva 0,00 e +0,01. In I-SPY2 il PE è quindi più basso e meno variabile, mentre la forma della curva è simile.

---

## Fase 3: Clustering degli habitat (settimane 2-3)

**Cosa fare.** Raggruppa i voxel in 2-5 habitat in base al vettore (PE, SER, variazione tardiva).

**Come**
- **Addestra il clustering a livello di popolazione, non paziente per paziente.** Campiona voxel dai pazienti del solo training set, standardizzali e addestra K-means (e GMM come confronto). Poi applica lo stesso modello a tutti i pazienti.
- Scegli k con il silhouette score (per K-means) e il BIC (per GMM), calcolati solo sul training set.
- Dai un nome agli habitat in base alle medie, per esempio "alta perfusione con wash-out" o "bassa perfusione".

**Perché.** Con un clustering diverso per ogni paziente, "habitat 1" significherebbe una cosa diversa da paziente a paziente e i confronti tra pazienti non avrebbero senso. Usare solo il training set evita che informazioni del test set entrino nel modello (data leakage), cosa che renderebbe i risultati falsamente ottimistici.

**Decisioni prese** (script `src/03_habitats.py`, test `tests/test_03_habitats.py`; passo 1 in `outputs/habitat_k_selection.txt/.csv`, passo 2 in `outputs/habitats_report_k3.txt` e `outputs/habitats_report_k2.txt`)
- **Pazienti e voxel**: le 160 pazienti I-SPY1 con `exclude == False` (95 train, 32 val, 33 test), solo i voxel `valid` della Fase 2. Il modello si adatta **solo sul training**; val e test (e, solo per la sensibilità, le 6 escluse) ricevono gli habitat dal modello congelato. La pCR non viene mai letta.
- **Variabili: log(PE) e variazione tardiva.** Il SER è scartato perché, sul training, ha una correlazione di Spearman di −0,996 con la variazione tardiva (stessa informazione), ma esplode quando late ≈ pre (fino a 401, asimmetria 107) ed è NaN nello 0,19% dei voxel validi, cioè proprio in quelli con il wash-out più forte (late ≤ pre, variazione tardiva mediana −0,78). La variazione tardiva è sempre definita sui voxel validi e resta tra −1 e 2. Così il problema dei SER NaN non si pone: quei voxel restano nel clustering.
- **Estremi e scala**: logaritmo di PE (asimmetria da 1,6 a 0,3), poi taglio di ogni variabile ai **percentili 0,5 e 99,5** e **standardizzazione z** (media e DS). Tutti i parametri sono stimati sul campione del training e salvati nel modello: PE tagliato in [0,71; 5,28], variazione tardiva in [−0,47; 0,61].
- **Nessuna erosione della maschera nell'analisi principale.** Un'erosione di 1 voxel nel piano toglie il 38% dei voxel (44 pazienti su 160 ne perdono più della metà), una 3D il 58%, per via delle fette spesse 2-4 mm. Inoltre il bordo ha **meno** wash-out dell'interno (mediana per paziente 24% contro 44%; il bordo supera l'interno solo nel 5% delle pazienti), quindi il falso wash-out da movimento non è sistematico. La maschera erosa nel piano è salvata (`eroded2d`) per l'**analisi di sensibilità in Fase 4**. Con k = 3 l'erosione sposta le frazioni mediane di H2 −0,07 e H3 +0,06: il bordo è più spesso "crescita continua".
- **Campionamento**: **2.000 voxel per paziente** (tutti se ne ha meno; la più piccola ne ha 361), con seme fisso 0: 182.846 voxel. Ogni tumore pesa quasi allo stesso modo; con un campione globale la paziente più grande farebbe il 10% e le 5 più grandi il 29%.
- **Algoritmo**: **K-means** (n_init = 10) come principale, **GMM** a covarianza piena come confronto. Ogni voxel va al centroide più vicino.
- **Scelta di k (k = 2…6, solo training)**: si sono calcolati silhouette (3 sotto-campioni da 10.000 voxel), inerzia, stabilità (ARI tra K-means adattati su metà disgiunte delle pazienti, 10 ripetizioni) e BIC della GMM. La regola indicativa fissata prima era "il k più piccolo con silhouette alta e ARI ≥ 0,8".

  | k | silhouette | ARI medio (min) | BIC GMM | ARI K-means/GMM |
  |---|---|---|---|---|
  | 2 | 0,40 | 0,83 (0,66) | 997.839 | 0,85 |
  | 3 | 0,35 | 0,76 (0,60) | 986.487 | 0,72 |
  | 4 | 0,35 | 0,45 (0,35) | 980.866 | 0,38 |
  | 5 | 0,34 | 0,67 (0,45) | 981.275 | 0,71 |
  | 6 | 0,33 | 0,67 (0,55) | 981.146 | 0,79 |

  La silhouette scende in modo regolare e il gomito non è netto: lo spazio (PE, variazione tardiva) è **un continuo, senza gruppi naturali**, e gli habitat sono una suddivisione di questo continuo. Per questo pesano di più stabilità e interpretabilità. **Scelto k = 3 come analisi principale e k = 2 come analisi di sensibilità.** Ci si scosta dalla regola indicativa, che porterebbe a k = 2, per tre motivi (da dichiarare nella tesi):
  - k = 3 ritrova le tre forme di curva di Kuhl;
  - la sua stabilità (0,76) è appena sotto la soglia e molto sopra k ≥ 4;
  - con k = 2 ogni tumore sarebbe descritto da un solo numero, e l'entropia della Fase 4 ne sarebbe una funzione.
- **Alternative considerate e scartate** (per la discussione):
  - *PE + SER*, la coppia classica di Hylton, e *tutte e tre le mappe*: vedi sopra. Le tre insieme sarebbero ridondanti, perché la forma della curva conterebbe due volte rispetto a PE;
  - *solo taglio e z-score, senza logaritmo*: PE resta asimmetrico e la sua parte alta pesa di più nelle distanze;
  - *trasformazione sui ranghi*: rende uniformi le distribuzioni, i cluster tendono a diventare fasce di quantili e le distanze perdono significato;
  - *standardizzazione robusta (mediana/IQR) senza taglio*: gli estremi restano estremi e con K-means tirano i centroidi;
  - *campione casuale globale*: le pazienti conterebbero in proporzione al volume del tumore. *Tutti i voxel pesati 1/n per paziente*: equivalente al campione bilanciato, ma molto più lento;
  - *GMM come principale*: con circa 180 mila voxel che non seguono davvero una miscela di gaussiane, il BIC tende a premiare sempre più componenti (qui è piatto tra 4 e 6), quindi come criterio per k è poco affidabile. K-means assegna ogni voxel a un solo habitat ed è molto usato negli studi sugli habitat;
  - *gomito*: non c'è un punto netto. *Silhouette massima*: premia k = 2;
  - *k = 4*: è il minimo del BIC e corrisponde ai quadranti perfusione alta/bassa × wash-out/crescita, ma ha la stabilità più bassa (ARI 0,45), perché esistono due divisioni quasi equivalenti tra cui il modello oscilla;
  - *nomi scelti a mano*: meno riproducibili se il clustering viene rifatto, per esempio con I-SPY2.
- **Ordine e nomi degli habitat**: numerati per PE crescente del centroide (a parità, per variazione tardiva). Il nome è dato da una regola:
  - perfusione "alta" o "bassa" rispetto al PE mediano del campione del training (1,52);
  - forma della curva dalla variazione tardiva mediana dell'habitat, con tolleranza ±5%. Le tre forme sono di Kuhl 1999; il valore ±5% no (vedi Fase 2).

  Il valore 0 nelle mappe indica i voxel non validi. I nomi prodotti dalla regola per k = 3 e k = 2 sono stati controllati e confermati.
- **Formato**: per ogni k ci sono:
  - `outputs/habitats_k<k>/<pid>.npz` (`habitat` uint8, `eroded2d`, stesso ritaglio e `spacing_zyx` della Fase 2);
  - `outputs/habitat_model_k<k>.npz` (parametri della trasformazione, centroidi, nomi, pazienti del training);
  - `outputs/habitat_fractions_k<k>.csv` (frazioni per paziente, intere ed erose);
  - le figure in `outputs/figures/habitats/k<k>/`.

**Risultati su I-SPY1, k = 3** (unità originali, campione del training)

| Habitat | Nome | Quota del campione | PE mediano [IQR] | Var. tardiva mediana [IQR] |
|---|---|---|---|---|
| H1 | perfusione bassa, plateau | 40% | 1,21 [1,00–1,46] | −0,01 [−0,08; 0,05] |
| H2 | perfusione bassa, crescita continua | 25% | 1,21 [0,95–1,62] | +0,21 [0,15; 0,29] |
| H3 | perfusione alta, wash-out | 35% | 2,46 [2,06–3,05] | −0,12 [−0,20; −0,03] |

- **Confronto con la GMM** (ARI 0,72): H1 e H3 coincidono al 97%. H2 viene diviso dalla GMM (64% / 31%), quindi il confine instabile è quello tra le due classi a bassa perfusione.
- **Frazioni per paziente** (160 incluse, mediana per split): sono simili tra train, val e test.

  | Habitat | Train | Val | Test |
  |---|---|---|---|
  | H1 | 0,33 | 0,21 | 0,24 |
  | H2 | 0,22 | 0,22 | 0,25 |
  | H3 | 0,27 | 0,29 | 0,26 |

  Gli habitat con almeno il 5% del tumore sono 3 in 94 pazienti, 2 in 65 e 1 in 1. H3 supera il 5% in 114 pazienti su 160: un quarto dei tumori ha poco o nessun tessuto "alta perfusione con wash-out".
- **Sensibilità k = 2**: H1 "perfusione bassa, crescita continua" (56%, PE 1,15, variazione tardiva +0,09) e H2 "perfusione alta, wash-out" (44%, PE 2,26, variazione tardiva −0,11). L'ARI con la GMM è 0,85.
- **Controllo visivo** su 6 pazienti di dimensioni diverse, compresa ISPY1_1107: gli habitat seguono le mappe di PE e variazione tardiva. Il bordo di falso wash-out di ISPY1_1107 cade in H3, che comunque copre la maggior parte di quel tumore.
- *Punti aperti per la Fase 4*:
  - ripetere le feature con la maschera erosa (`eroded2d`) e con k = 2 come sensibilità;
  - le frazioni sommano a 1, quindi una delle tre è ridondante nei modelli;
  - con I-SPY2 decidere se riadattare il modello sul training I-SPY1 + I-SPY2 e ricontrollare i parametri della trasformazione e la stabilità di k (**fatto, vedi sotto**).
- **Nota sullo scatter**: la striscia vicino a PE = 1 viene dalle intensità a numeri interi (in I-SPY1 l'1,06% dei voxel validi del training ha PE esattamente 1) e non tocca gli habitat.

**Estensione a I-SPY2: modello rifatto sulle due coorti insieme** (28/12/2026, senza leggere la pCR). Questi risultati sostituiscono quelli su I-SPY1 riportati sopra, che restano come storia delle scelte.
- **Decisione dell'utente: K-means ristimato sul training di I-SPY1 + I-SPY2** (866 pazienti: 95 + 771; 1.713.421 voxel), con le stesse variabili, lo stesso campionamento e gli stessi parametri. Val, test ed escluse ricevono gli habitat dal modello congelato. Trasformazione: PE tagliato in [0,70; 3,89], variazione tardiva in [−0,45; 0,62].
- **Perché**, con un confronto fatto prima di scegliere sul solo training:
  - stabilità con k = 3 di 0,94 contro 0,77 del modello di I-SPY1 (confronto rapido: 6 divisioni, sotto-campione di 250.000 voxel; valore definitivo 0,95);
  - il modello di I-SPY1 è tarato su un PE più alto (mediana del campione 1,52 contro 1,15 in I-SPY2) e metterebbe sotto il 5% di H3 il 35% delle pazienti di training I-SPY2 (14% con il modello insieme);
  - a parità di significato, i due modelli danno lo stesso habitat a circa l'82% dei voxel.
- **Alternativa scartata**: *applicare a I-SPY2 il modello di I-SPY1*. Non cambia i risultati di I-SPY1 e tiene I-SPY2 del tutto fuori dalla stima, ma impara da 95 pazienti e rappresenta male la coorte più grande.
- **Conseguenza da ricordare**: I-SPY2 è l'89% delle pazienti di training, quindi pesa di più. Un modello stimato solo su I-SPY2 dà lo stesso habitat al 96% dei voxel.
- **Ordine degli habitat**: ora per variazione tardiva crescente, con l'habitat a PE più alto sempre per ultimo. Con la vecchia regola (PE crescente) H1 e H2 si sarebbero scambiati, perché hanno PE quasi uguale. Così i nomi restano quelli di prima e H1 resta il riferimento. Su I-SPY1 le due regole danno lo stesso ordine.
- **Scelta di k ricontrollata** (stessa procedura di prima):

  | k | silhouette | ARI medio (min) | BIC GMM | ARI K-means/GMM |
  |---|---|---|---|---|
  | 2 | 0,39 | 0,94 (0,82) | 9.288.517 | 0,65 |
  | 3 | 0,36 | 0,95 (0,91) | 9.210.633 | 0,36 |
  | 4 | 0,35 | 0,93 (0,88) | 9.167.035 | 0,41 |
  | 5 | 0,33 | 0,84 (0,73) | 9.159.602 | 0,38 |
  | 6 | 0,33 | 0,92 (0,84) | 9.148.118 | 0,46 |

  **k = 3 confermato** come analisi principale, k = 2 come sensibilità. Ora k = 3 supera la soglia di 0,8 ed è il più stabile. Restano due cose da dichiarare: la regola "il k più piccolo" indicherebbe ancora k = 2, e la stabilità non distingue più tra i k (anche k = 4 è a 0,93, mentre su I-SPY1 era 0,45).
- **Habitat, k = 3** (unità originali, campione del training):

  | Habitat | Nome | Quota del campione | PE mediano [IQR] | Var. tardiva mediana [IQR] |
  |---|---|---|---|---|
  | H1 | perfusione bassa, plateau | 38% | 1,06 [0,90–1,23] | −0,04 [−0,11; 0,02] |
  | H2 | perfusione bassa, crescita continua | 32% | 0,95 [0,81–1,17] | +0,20 [0,14; 0,29] |
  | H3 | perfusione alta, wash-out | 30% | 1,85 [1,61–2,24] | −0,08 [−0,16; 0,01] |

- **Limite: i nomi dipendono dalla tolleranza** (controllo del 29/12/2026, sulle mediane qui sopra). *Decisione*: resta ±5%, fissato prima di vedere i risultati della pCR. Con ±10% H3 (−0,08) diventerebbe "plateau" come H1. Con la definizione di El Khouli 2009, cioè 5 punti rispetto alla pre, H1 diventerebbe "wash-out" (circa −0,08, stimato dalle mediane). Resta vero in ogni caso che H2 sale, H1 cala poco e H3 cala di più. Clustering, feature, modelli e analisi causale non usano questa soglia.
- **Limite: l'accordo con la GMM scende a 0,36** (0,72 su I-SPY1). La GMM divide H1 tra due componenti (66% e 33%), una condivisa con H3 e l'altra con H2. Conferma che lo spazio è un continuo: la suddivisione è riproducibile con K-means, ma dipende dal metodo.
- **Frazioni per paziente** (1.125 incluse, mediana). Gli split sono simili tra loro, le coorti no:

  | Habitat | Train | Val | Test | I-SPY1 | I-SPY2 |
  |---|---|---|---|---|---|
  | H1 | 0,35 | 0,34 | 0,40 | 0,14 | 0,37 |
  | H2 | 0,29 | 0,29 | 0,28 | 0,21 | 0,30 |
  | H3 | 0,27 | 0,29 | 0,25 | 0,52 | 0,25 |

  La differenza segue il PE più basso di I-SPY2. Dai dati non si può dire se dipenda da scanner e protocollo o dai tumori: la **coorte** va tenuta in conto nei modelli, come previsto dal DAG.
- Habitat con almeno il 5% del tumore: 3 in 912 pazienti, 2 in 203, 1 in 10. L'erosione nel piano lascia il 58,6% dei voxel e sposta le frazioni mediane di H2 di −0,10 e di H3 di +0,08.
- **k = 2**: H1 "perfusione bassa, crescita continua" (53%, PE 0,94, variazione tardiva +0,12), H2 "perfusione alta, wash-out" (47%, PE 1,60, variazione tardiva −0,09).
- *Punto aperto per la Fase 5*: nella validazione tra coorti (addestrare su I-SPY2, testare su I-SPY1) il modello degli habitat andrebbe stimato sul solo training I-SPY2, altrimenti le pazienti I-SPY1 hanno contribuito a definire gli habitat (anche se senza pCR).

---

## Fase 4: Estrazione dei biomarcatori (settimana 3)

**Cosa fare.** Per ogni paziente calcola:
- la frazione di volume di ciascun habitat;
- l'**entropia** della distribuzione degli habitat;
- il numero di regioni connesse per ogni habitat, cioè quanto sono frammentate;
- un indice di adiacenza tra habitat, versione semplificata dell'approccio di Wu 2018;
- il volume del tumore (`tum_vol`, già nel CSV).

**Come.** Usa `scipy.ndimage.label` per le regioni connesse e conta i voxel confinanti tra habitat diversi. Poi elimina le feature troppo correlate tra loro (|r| > 0,9).

**Perché.** Queste sono le misure quantitative previste dalla proposta (§3.4). Pochi indicatori interpretabili sono più adatti all'analisi causale di centinaia di feature radiomiche.

**Decisioni prese** (script `src/04_features.py`, test `tests/test_04_features.py`, riepilogo in `outputs/features_report.txt` ed elenco delle feature per i modelli in `outputs/features_selection.csv`)
- **Pazienti e dati**: le 160 pazienti I-SPY1 con `exclude == False` (95 train, 32 val, 33 test), habitat da `outputs/habitats_k3/` (k = 3). Da `cohort.csv` si leggono solo `pid`, `split`, `tum_vol` e `mask_frac_in_crop`: la pCR non viene letta. Le frazioni coincidono con quelle di `habitat_fractions_k3.csv` (controllo).
- **Feature per paziente** (`outputs/features.csv`, una riga per paziente):
  - **frazioni** `frac_h1`, `frac_h2`, `frac_h3`;
  - **entropia** di Shannon delle frazioni divisa per log k (`entropy`): 0 = un solo habitat, 1 = habitat in parti uguali. Normalizzata per confrontare k = 3 e k = 2;
  - per ogni habitat, **numero di regioni connesse** di almeno 50 mm³ (`nreg_h*`, solo descrittivo) e **frammentazione** = 1 − frazione dell'habitat nella sua regione più grande (`frag_h*`, per i modelli): 0 = l'habitat è un blocco unico, vicino a 1 = è sparso;
  - **adiacenza** (`adj`, per i modelli) = quota della superficie di contatto tra voxel validi vicini che separa due habitat diversi. Le quote per coppia (`adj_h1h2`, `adj_h1h3`, `adj_h2h3`, che sommano ad `adj`) restano solo descrittive: sono la versione semplificata della matrice di adiacenza di Wu 2018;
  - **`tum_vol`** dal CSV (cm³); `vol_valid_cm3` (voxel validi × volume del voxel) come controllo; **`crop_flag`** (vedi sotto).
- **Connettività a 26 vicini** (facce, spigoli e angoli). Con fette di 2-4 mm e pixel di 0,4-1,2 mm (rapporto mediano 2,9), il vicino in diagonale sulla fetta accanto è lontano quasi quanto quello dritto sopra (2,6 contro 2,5 mm con 0,78 × 2,5 mm). La connettività a 6 vicini separerebbe invece voxel in diagonale nel piano, distanti 1,1 mm, e trova in media 1.561 regioni per tumore contro 594.
- **Regioni minuscole escluse dal conteggio: soglia 50 mm³** (circa un cubo di 3,7 mm di lato). Il 90% delle regioni ha meno di 10 voxel: è il "puntinato" dell'assegnazione voxel per voxel. Senza soglia un tumore ha in mediana 275 regioni, con la soglia 9 (p5–p95: 3–67). La soglia è in mm³ e non in voxel perché il volume del voxel va da 0,4 a 3,3 mm³ (mediana 1,24). La frammentazione invece usa tutti i voxel dell'habitat. Questi numeri, come quelli dei punti successivi, sono stati guardati su tutte le 160 pazienti, senza pCR, prima di scegliere. Sul solo training si ottiene lo stesso quadro (87% di regioni sotto i 10 voxel, mediana di 9 regioni ≥ 50 mm³), quindi le scelte non dipendono da val e test.
- **Normalizzazione per la dimensione del tumore.** Il numero di regioni cresce con il volume (Spearman 0,84 senza soglia; 0,63–0,71 per habitat con la soglia), mentre il numero per cm³ corregge troppo (−0,58). La frammentazione non dipende dal volume (|ρ| ≤ 0,16 con `tum_vol`), e lo stesso vale per l'adiacenza (0,11).
- **Contatti pesati con l'area della faccia** in mm² (dy·dx tra due fette, dz·dx e dz·dy nel piano). Così l'adiacenza è una vera superficie di contatto e non dipende dallo spessore delle fette, che va da 1,5 a 4 mm.
- **Habitat assente o minuscolo**: la frammentazione è NaN se l'habitat manca o se in tutto è più piccolo di 50 mm³, la stessa soglia delle regioni. Un habitat di pochi voxel non ha una forma da misurare: 4 voxel sparsi darebbero 0,75, 4 voxel attaccati 0. Nei 19 casi con H3 sotto 50 mm³ il valore andava da 0 a 0,86, cioè era rumore. La regola è stata aggiunta nella revisione di fine fase. Valori mancanti:
  - H3 in **19 pazienti** (12 nel training); in 2 di queste H3 è del tutto assente (ISPY1_1189 del train e ISPY1_1216 del val);
  - H2 in 2 pazienti, H1 in nessuna.

  L'imputazione si decide in Fase 5, stimata sul solo training.
- **Pazienti escluse in Fase 2**: le stesse feature (k = 3, maschera intera) sono calcolate anche per le 6 escluse per problemi di acquisizione, in un file a parte (`outputs/features_qc_excluded.csv`), solo per un'eventuale analisi di sensibilità in Fase 5. `features.csv` resta di 160 righe. Come atteso, 4 di loro hanno tutto il tumore in un solo habitat (entropia 0): è l'effetto dell'artefatto di acquisizione.
- **Frazioni che sommano a 1**: tutte e tre restano nel file; **nei modelli si toglie H1**, che diventa il riferimento, e si usano H2 e H3. Il confine instabile del clustering è quello tra H1 e H2: la GMM assegna il 31% di H2 alla componente di H1. Per questo togliere H2 non eliminerebbe l'instabilità. H1 è inoltre l'habitat più grande (il 40% del campione). Niente log-rapporti compositivi: H3 vale 0 in 2 pazienti e meno dell'1% in 21, quindi il logaritmo esploderebbe.
- **Filtro per correlazione**: Spearman sulle sole 95 pazienti del training, soglia |ρ| > 0,9. In una coppia sopra soglia si scarta la feature con priorità più bassa, secondo un ordine fissato prima: `tum_vol` (mai scartato, è un nodo del DAG) > frazioni > entropia > adiacenza > frammentazione; dentro ogni gruppo vale l'ordine degli habitat. **Con k = 3 non si scarta nulla**: la correlazione più alta nel training, in valore assoluto, è 0,79 (`frac_h3` e `frag_h3`).
- **Feature candidate per i modelli (k = 3, 8)**: `tum_vol`, `frac_h2`, `frac_h3`, `entropy`, `adj`, `frag_h1`, `frag_h2`, `frag_h3`.
- **Analisi di sensibilità**:
  - **maschera erosa** (`outputs/features_eroded2d.csv`): stesse feature calcolate solo sui voxel di `eroded2d`, con lo stesso elenco dell'analisi principale (nessun nuovo filtro), per un confronto diretto;
  - **k = 2** (`outputs/features_k2.csv`): candidate `tum_vol`, `frac_h2`, `entropy`, `adj`, `frag_h1`, `frag_h2`, con il filtro ricalcolato sul training di k = 2 (nessuna scartata). Con una sola coppia di habitat le quote per coppia coincidono con `adj` e non sono salvate;
  - **tumori tagliati dal ritaglio**: `crop_flag` = `mask_frac_in_crop` < **0,95**. Segnala 4 pazienti, tutte del training: ISPY1_1120 (0,59), 1205 (0,72), 1025 (0,84) e 1035 (0,92). Restano 1064 (0,999) e 1103 (0,9996), a cui manca una parte trascurabile. L'esclusione si applica in Fase 5. Questo chiude la "soglia da decidere" della Fase 1.
- **Alternative considerate e scartate** (per la discussione):
  - *connettività a 6 vicini*: vedi sopra;
  - *nessuna soglia sulle regioni*, oppure *10 mm³* (mediana 36 regioni): il conteggio misurerebbe soprattutto il rumore;
  - *numero di regioni grezzo*, lasciando al volume nel modello il compito di correggerlo: è in buona parte una copia del volume. *Numero di regioni per cm³*: corregge troppo;
  - *tre adiacenze per coppia nei modelli*: dipendono molto dalle frazioni (`adj_h1h2` ha ρ = −0,83 con `frac_h3`) e insieme all'indice globale sarebbero ridondanti, perché lo sommano;
  - *togliere H2 invece di H1* (H2 è l'habitat meno stabile, diviso in due dalla GMM): scartata perché l'instabilità sta sul confine H1/H2, quindi riguarda entrambe le frazioni; *togliere H3* (si perderebbe l'habitat più interessante dal punto di vista biologico);
  - *correlazione di Pearson*: sensibile agli estremi e limitata alle relazioni lineari;
  - *frammentazione = 0 per un habitat assente*: 0 significherebbe "blocco unico", che non è vero;
  - *frammentazione calcolata anche per gli habitat sotto i 50 mm³*: nessun valore mancante in più, ma in 19 pazienti `frag_h3` sarebbe un numero casuale;
  - *feature delle 6 escluse dentro `features.csv`*, con una colonna `exclude`: ogni analisi dovrebbe ricordarsi di filtrarle;
  - *entropia grezza in bit* e *ogni faccia di contatto con peso 1*;
  - *filtro ricalcolato anche per la maschera erosa*: le feature potrebbero cambiare rispetto all'analisi principale e il confronto diventerebbe indiretto;
  - *soglia "< 1" per il ritaglio*: escluderebbe anche 1064 e 1103.

**Risultati su I-SPY1** (160 pazienti; mediana [IQR] sul training, poi mediana su val e test)

| Feature | Train | Val | Test |
|---|---|---|---|
| `entropy` | 0,73 [0,57–0,87] | 0,70 | 0,66 |
| `adj` | 0,23 [0,16–0,30] | 0,21 | 0,22 |
| `frag_h1` | 0,20 [0,06–0,70] | 0,56 | 0,37 |
| `frag_h2` | 0,39 [0,15–0,64] | 0,28 | 0,38 |
| `frag_h3` | 0,15 [0,03–0,62] | 0,12 | 0,35 |
| `nreg_h1` / `h2` / `h3` | 3 / 4 / 2 | 3 / 4,5 / 3 | 3 / 4 / 2 |

- Le frammentazioni hanno distribuzioni larghe e mediane diverse tra gli split (per esempio `frag_h1`: train 0,20, val 0,56), con IQR che si sovrappongono molto: sono split piccoli (32-33 pazienti). Da tenere presente in Fase 5.
- Correlazioni nel training sotto la soglia, ma da ricordare nell'interpretazione: `frac_h3` con `frag_h1` +0,67 e con `frag_h3` −0,79 (quando un habitat è piccolo è anche sparso), `frac_h2` con `frag_h2` −0,71, `entropy` con `adj` +0,74.
- **Maschera erosa** (restano il 61,8% dei voxel; minimo 109 voxel per paziente). Spearman tra feature intere ed erose: `frac_h2` 0,97, `frac_h3` 0,99, `entropy` 0,93, `adj` 0,91, `frag_h1` 0,94, `frag_h3` 0,96, **`frag_h2` 0,73**. H2 sta soprattutto sul bordo (Fase 3): togliendo il bordo si spezza, e la sua frammentazione mediana passa da 0,37 a 0,68. Con l'erosione la frammentazione è NaN per H1 in 4 pazienti, per H2 in 8 e per H3 in 24.
- **k = 2**: entropia mediana 0,77 e adiacenza 0,15 nel training. Con k = 2 l'entropia è una funzione della sola `frac_h2`, ma non monotona (cresce fino a 0,5 e poi scende), quindi Spearman non la rileva (ρ = 0,36). Nel training ha ρ = 0,82 con l'adiacenza.
- *Punti aperti per la Fase 5*:
  - **dove mettere il volume: deciso il 13/11/2026, prima di guardare la pCR (da rivedere con il relatore)**. Il modello M0 "solo clinico" della proposta è HR, HER2 ed età, senza volume. Nel DAG però il volume è un passaggio separato dagli habitat (sottotipo → volume → habitat → pCR), e la dimensione del tumore prima della terapia è associata alla pCR (cT1-2 contro cT3-4: OR 3,15, Goorts 2017). *Correzione del 28/12/2026*: qui era citata l'AUC 0,70 di Hylton 2012, che però riguarda la variazione del volume dopo un ciclo di terapia (Tabella 5 dell'articolo) e non la risonanza iniziale; la scelta non cambia. Se il volume sta solo in M1, il guadagno M1 − M0 mescola l'effetto del volume con quello dell'eterogeneità. Si dichiarano quindi due versioni:
    - **principale**: M0 = sottotipo + età + volume; M1 = M0 + feature degli habitat. Così M1 − M0 misura solo l'eterogeneità, in modo coerente con il DAG;
    - **secondaria**: M0 come nella proposta (HR, HER2, età) e M1 = M0 + volume + feature degli habitat.

    Le due versioni si riportano entrambe, qualunque sia il risultato. Ancora da decidere, prima di guardare la pCR: se M2 ("solo habitat") include il volume. `tum_vol` è tra le feature candidate di `features_selection.csv`, ma M2 per definizione non dovrebbe contenerlo;
  - imputare la frammentazione mancante (H3 in 19 pazienti, H2 in 2 nell'analisi principale), stimandola sul training;
  - trasformare `tum_vol` (per esempio con il logaritmo), che è molto asimmetrico;
  - nell'analisi k = 2 valutare se togliere l'entropia, ridondante con `frac_h2`;
  - con I-SPY2 ricontrollare le distribuzioni e il filtro di correlazione (**fatto, vedi sotto**).

**Estensione a I-SPY2** (28/12/2026, senza leggere la pCR). Stesse definizioni e soglie, con gli habitat del modello stimato sulle due coorti; questi numeri sostituiscono quelli su I-SPY1.
- **`outputs/features.csv`: 1.125 pazienti** (866 train, 129 val, 130 test; 160 I-SPY1 e 965 I-SPY2), con le versioni `features_eroded2d.csv` e `features_k2.csv`.
- **Filtro di correlazione ricalcolato sul training: non si scarta nulla**, restano le 8 feature. La correlazione più alta è −0,81 (`frac_h3` e `frag_h3`), poi +0,68 (`entropy` e `adj`) e −0,58 (`frac_h2` e `frag_h2`). Il risultato vale anche dentro ogni coorte (massimo 0,85 in I-SPY1, tra `entropy` e `adj`, e 0,82 in I-SPY2). Nessuna scartata nemmeno con k = 2.

| Feature | Train | Val | Test | I-SPY1 | I-SPY2 |
|---|---|---|---|---|---|
| `entropy` | 0,87 [0,73–0,95] | 0,84 | 0,83 | 0,67 | 0,88 |
| `adj` | 0,24 [0,18–0,29] | 0,23 | 0,22 | 0,21 | 0,24 |
| `frag_h1` | 0,26 [0,09–0,62] | 0,29 | 0,25 | 0,50 | 0,24 |
| `frag_h2` | 0,25 [0,12–0,50] | 0,24 | 0,30 | 0,47 | 0,23 |
| `frag_h3` | 0,15 [0,05–0,48] | 0,14 | 0,21 | 0,12 | 0,17 |

- **Frammentazione mancante** (habitat sotto 50 mm³): H1 in 16 pazienti, H2 in 3, H3 in 43 (nel training 10, 3 e 31). Segue la coorte: H1 manca soprattutto in I-SPY1 (15 su 16), H3 in I-SPY2 (37 su 43). Sostituisce i conteggi indicati sopra per l'imputazione.
- **Dimensione del tumore**: le feature dei modelli dipendono poco da `tum_vol` (|ρ| ≤ 0,26), il numero di regioni molto di più (0,66–0,72): confermata la scelta della frammentazione.
- **Risoluzione**: il voxel mediano è 1,24 mm³ in I-SPY1 e 0,79 in I-SPY2. Dentro ogni coorte le feature dipendono poco dal volume del voxel (|ρ| ≤ 0,17).
- **Maschera erosa**: Spearman con la maschera intera tra 0,86 e 0,98, tranne `frag_h2` (0,69), come su I-SPY1. Restano almeno 39 voxel per paziente.
- **Pazienti escluse** (`features_qc_excluded.csv`, 23): per le 13 a bassa captazione le feature usano **tutta la maschera** (colonna `maschera`), per le altre i voxel validi. Nelle 13 H3 è quasi assente (al massimo il 2,9%): è atteso, perché hanno PE basso per costruzione.
- **Effetto del nuovo modello su I-SPY1** (160 pazienti, Spearman tra vecchie e nuove feature): molto alto per `frac_h1` e `frac_h3` (0,98 e 0,99), più basso per `entropy` (0,52) e `adj` (0,57). Queste due dipendono quindi dal modello scelto: da tenere presente nell'interpretazione.
- **Revisione di fine fase**: habitat riassegnati e frazioni, entropia e adiacenza ricalcolate con codice indipendente, tutto coincidente; modello stimato solo sulle 866 pazienti di training; nessuna colonna della pCR nei file.

---

## Fase 5: Modelli predittivi (settimana 4)

**Cosa fare.** Confronta tre modelli per la pCR:
- **M0**, solo clinico: HR, HER2, età;
- **M1**, clinico più habitat;
- **M2**, solo habitat.

Il volume entra in M0 nell'analisi principale. La versione con M0 = HR, HER2, età è l'analisi secondaria (decisione presa in Fase 4, vedi i suoi punti aperti).

**Come**
- Usa la regressione logistica come modello principale, perché è interpretabile; aggiungi una random forest come controllo.
- Addestra sul training set, regola gli iperparametri sul validation set e valuta sul test set una sola volta.
- Riporta AUC, accuratezza, sensibilità e specificità, con intervalli di confidenza al 95% ottenuti con il bootstrap. Confronta M0 e M1 con il test di DeLong.
- Ripeti l'analisi per ciascun sottotipo.
- Fai una validazione incrociata tra coorti: addestri su I-SPY2 e testi su I-SPY1.
- Confronta i risultati con l'AUC del ViT pubblicata da Fridman.

**Perché.** La domanda centrale è se l'eterogeneità aggiunge qualcosa al sottotipo. Solo il confronto M0 contro M1 risponde. Il test tra coorti misura quanto il modello regge su dati diversi, che è il punto debole emerso dalla MAMA-MIA Challenge.

**Decisioni prese prima di guardare la pCR** (28/12/2026)
- **Coorte: una colonna 0/1 (I-SPY1 / I-SPY2) sia in M0 sia in M1**; analisi di sensibilità sulla sola I-SPY2.
  - *Perché*: gli habitat sono diversi tra le coorti (H3 mediana 0,52 in I-SPY1 e 0,25 in I-SPY2) e le 7 feature degli habitat, senza volume, bastano a riconoscere la coorte con AUC 0,84 (logistica, 5 parti, 866 pazienti del training; la pCR non è stata letta). Senza la colonna, M1 potrebbe usare gli habitat come "targhetta" della coorte e il guadagno su M0 non sarebbe eterogeneità. Con la colonna in entrambi i modelli il confronto è alla pari, ed è coerente con il DAG, dove la coorte è un confondente.
  - *Limite*: la colonna corregge solo il livello di partenza e assume che ogni feature pesi allo stesso modo nelle due coorti.
  - *Alternative scartate*: *solo I-SPY2 come principale* (si perdono 160 pazienti e il test scende da 130 a 97); *feature standardizzate dentro ogni coorte* (toglie anche le differenze biologiche, e per una paziente di un nuovo ospedale servirebbero i dati di molte altre); *ignorare la coorte*.
  - Nella validazione tra coorti la colonna non c'è, perché nel training avrebbe sempre lo stesso valore.
  - *Fonti* (abstract letti su PubMed): Wynants 2018 (il modello deve riflettere la struttura dei dati multicentrici) e Falconieri 2020 (ignorare il centro peggiora la calibrazione). Falconieri preferisce un'intercetta casuale per centro; con due sole coorti la variabilità tra coorti non è stimabile bene, quindi si usa la colonna fissa. Chyzhyk 2022: la correzione dei confondenti non va stimata su training e test insieme. Sono studi su ospedali o su dati cerebrali, non su due trial: l'analogia è parziale.
  - *Limite in più*: HR+ vuol dire ≥ 10% in I-SPY1 e ≥ 1% in I-SPY2 (Fridman 2026). La colonna non corregge del tutto questa differenza.
- **M2 ("solo habitat") senza volume**: le 7 feature `frac_h2`, `frac_h3`, `entropy`, `adj`, `frag_h1`, `frag_h2`, `frag_h3`, più la colonna coorte. Accanto si riportano, come riferimento, le AUC della sola coorte e del solo volume.
  - *Perché*: il volume misura la dimensione e non l'eterogeneità; con il volume dentro, una buona AUC non si saprebbe a cosa attribuirla. Le 7 feature dipendono poco dal volume (|ρ| ≤ 0,26).
  - *Fonti*: Welch 2019 (una firma radiomica nota si comportava come il solo volume: il volume va usato come confronto); Zhu 2026 (modello di sola eterogeneità, con due entropie, separato da quello clinico).
  - *Alternativa scartata*: *M2 con il volume* (dice quanto vale tutta la risonanza, ma non l'eterogeneità).
- **Valore aggiunto degli habitat (M0 contro M1): due misure.** Principale: **test del rapporto di verosimiglianza** sulle 866 pazienti del training, per le 7 feature degli habitat tutte insieme. Secondaria: **guadagno di AUC sul test** (M1 − M0) con intervallo al 95% e test di DeLong. Soglia 0,05.
  - *Lettura fissata prima dei risultati*: verosimiglianza significativa e intervallo del guadagno sopra lo zero = gli habitat aggiungono informazione e migliorano la previsione; verosimiglianza significativa e intervallo che comprende lo zero = il legame c'è, il miglioramento non è dimostrato; verosimiglianza non significativa = nessuna prova che aggiungano informazione.
  - *Perché non solo DeLong*: M0 è contenuto in M1, e in questo caso DeLong non è valido sugli stessi dati usati per stimare i modelli (Demler 2012; Seshan 2013, che consigliano la verosimiglianza o Wald). Sul test set si può usare, ma con 130 pazienti e circa 42 pCR ha poca potenza: in una simulazione (AUC di M0 ipotizzata 0,72) un guadagno vero di 0,05 risulta significativo nel 33-57% dei casi, uno di 0,08 nel 75-95%. Collins 2016 consiglia almeno 100 eventi per una validazione.
  - *Limite*: la verosimiglianza dice se c'è un legame, non quanto migliora la previsione su pazienti nuove.
  - *Alternativa scartata*: *solo DeLong sul test*, come nella proposta.
- **Regressione logistica classica (massima verosimiglianza) come modello principale**; logistica penalizzata ridge come sensibilità.
  - *Perché*: serve per il test del rapporto di verosimiglianza e per avere odds ratio con intervalli; non ha iperparametri. Numerosità: 12 variabili in M1, circa 270 pCR nel training (circa 22 per variabile); con i criteri di Riley 2020 servono circa 600 pazienti se l'AUC è 0,75 e circa 970 se è 0,70, ne abbiamo 866. VIF massimo 4,4 (`frac_h3`), calcolato sul training con il volume in logaritmo e la mediana al posto dei valori mancanti.
  - *Fonti* (abstract letti): Van Calster 2020 e Riley 2021 (la penalizzazione non garantisce un modello migliore, e la sua forza è stimata male proprio quando i dati sono pochi); van Smeden 2016 (la regola dei 10 eventi per variabile è poco fondata).
  - *Limite*: con AUC intorno a 0,70 la numerosità è un po' sotto quella consigliata. Si misura l'ottimismo sul training con il bootstrap (Steyerberg 2001).
  - *Alternativa scartata*: *ridge come principale* (il test di verosimiglianza e gli intervalli usuali non valgono più).
  - *Aperto*: nei sottotipi gli eventi sono pochi (circa 54 pCR nelle HR+/HER2− del training). Scelta a parte.
- **Frammentazione mancante: media delle 20 pazienti più simili del training**, cioè quelle con la frazione dello stesso habitat più vicina. Riguarda 61 pazienti su 1.125 (43 nel training). Sensibilità: rifare l'analisi senza le 61.
  - *Perché*: il valore manca quando l'habitat è quasi assente, e gli habitat piccoli sono molto sparsi (H3: mediana 0,15 in tutto il training, 0,78 nel 10% con l'H3 più piccolo ancora misurabile). La mediana inserirebbe quindi valori poco credibili. I valori inseriti sono circa 0,90 (H1), 0,85 (H2) e 0,78 (H3).
  - *Controllo* (solo training, 5 parti, senza pCR): errore medio assoluto nel 10% di pazienti con l'habitat più piccolo, per H1 / H2 / H3: mediana 0,57 / 0,42 / 0,57; regressione lineare sulla frazione 0,20 / 0,23 / 0,24; 20 vicini 0,11 / 0,16 / 0,15. Tra 10 e 50 vicini l'errore cambia poco.
  - *Fonti* (abstract letti): Troyanskaya 2001 (metodo dei vicini, su dati genetici); Donders 2006 (media e indicatore di mancanza danno quasi sempre stime distorte). Nessuna fonte trovata sulla frammentazione degli habitat.
  - *Limite*: il valore inserito è trattato come misurato, quindi l'incertezza è un po' sottostimata.
  - *Alternative scartate*: *mediana*; *togliere le 61* (non sono un gruppo casuale; resta come sensibilità); *colonna "mancante"* (per H2 riguarda 3 pazienti, e la frazione vicina a zero dice già la stessa cosa); *regressione sul logaritmo della frazione* (estrapola e dà sempre 1).
- **Volume in logaritmo (base 2)** in M0 e M1: l'odds ratio si legge "per ogni raddoppio del volume".
  - *Perché*: nel training il volume ha mediana 14,7 cm³ e massimo 495; l'asimmetria scende da 5,0 a 0,13. In cm³ le 9 pazienti con il tumore più grande (1%) fanno il 54% della variabilità (somma dei quadrati degli scarti), in logaritmo l'8%. Se il volume fosse descritto male in M0, gli habitat potrebbero sembrare utili solo perché recuperano quello che manca. Nessun problema con lo zero: il minimo è 0,50 cm³.
  - *Limite*: assume una relazione regolare sulla scala dei raddoppi. **Nessuna fonte specifica trovata** per il logaritmo del volume (cercato in 4 articoli aperti: PMC7695723, PMC10413289, PMC6815231, PMC5061585): la scelta si basa sui nostri dati.
  - *Alternative scartate*: *volume in cm³*; *volume in classi* (Royston 2006: si perde informazione); *curva flessibile (spline)* (più variabili, più difficile da spiegare).
- **Età mancante (3 pazienti I-SPY2, tutte nel training: ISPY2-111004, 149654, 282082): mediana del training, 49 anni**, come dalla Fase 1. Controllo finale: rifare il confronto senza di loro.
  - *Perché*: sono lo 0,3% del training e così la coorte non cambia. A differenza della frammentazione, non si vede un motivo per cui l'età manchi, e la mediana è simile in tutti i sottotipi (48-51 anni).
  - *Limite*: con 3 pazienti non si può dimostrare che l'età manchi per caso. Donders 2006 sconsiglia in generale di riempire con la media.
  - *Alternativa scartata*: *toglierle* (si perdono pazienti complete in tutto il resto).
- **Sottotipi (HR+/HER2−, HER2+, triplo negativo): test di interazione** habitat × sottotipo sul training, con la verosimiglianza (14 termini). In più, solo descrittive, le AUC di M0 e M1 dentro ogni sottotipo sul test; e modelli separati per sottotipo, **dichiarati esplorativi**, con correzione di Holm per i tre test.
  - *Perché*: con tre modelli separati è facile concludere "funziona solo qui" per caso: in Brookes 2004 un effetto generale appare significativo in un solo sottogruppo nel 7-64% delle simulazioni. L'interazione chiede direttamente se il peso degli habitat cambia tra i sottotipi. I numeri sono piccoli (pCR stimate con le percentuali della Fase 1): training 339 / 224 / 303 pazienti con circa 54 / 103 / 117 pCR; test 55 / 28 / 47 con circa 9 / 13 / 18.
  - *Limite, dichiarato prima*: poca potenza. In una simulazione su dati inventati (OR 1,35 per deviazione standard in 2 feature su 7) l'effetto si vede nel 99% dei casi su tutte le pazienti, nel 54-72% con i modelli separati, e un effetto presente solo nelle HR+/HER2− è colto dall'interazione nel 32%. "Non significativo" non vuol dire "uguale in tutti i sottotipi".
  - *Fonti*: Brookes 2004 (abstract letto); Wang 2007 (*N Engl J Med*, senza abstract: da leggere).
  - *Alternativa scartata*: *solo modelli separati*, come nella proposta.
- **Validazione tra coorti: addestramento sulle 771 pazienti del training I-SPY2, prova su tutte le 160 pazienti I-SPY1** (circa 44 pCR), con **habitat ristimati sul solo training I-SPY2** (k = 3) e imputazione stimata sulle stesse 771. M0, M1 e M2 senza colonna coorte; AUC con intervallo, DeLong M0-M1, calibrazione. Si valuta una sola volta, insieme al test principale.
  - *Perché ristimare*: il modello degli habitat attuale ha usato anche 95 pazienti I-SPY1, quindi la coorte di prova non sarebbe del tutto nuova (data leakage sulle immagini, non sulla pCR).
  - *Prova di fattibilità* (senza pCR): habitat con lo stesso significato (PE mediano 1,04 / 0,94 / 1,76; variazione tardiva −0,04 / +0,21 / −0,07); nelle 160 pazienti I-SPY1 in media il 96,5% dei voxel mantiene l'habitat (minimo 89,1%), Spearman delle frazioni ≥ 0,995.
  - *Fonti* (abstract letti): Kapoor 2023 (leakage); Debray 2015 (leggere la validazione esterna alla luce delle differenze tra le pazienti); Collins 2016 (almeno 100 eventi).
  - *Limiti*: 44 pCR sono poche; HR+ è definito in modo diverso nei due trial. Un peggioramento non si potrà attribuire a una causa sola (definizione di HR, scanner, terapie, pazienti).
  - *Alternative scartate*: *habitat attuali* (resta la piccola fuga di informazione); *direzione opposta, da I-SPY1 a I-SPY2* (95 pazienti di training sono poche).
- **Piano delle analisi, approvato prima di mettere in relazione pCR e immagini**
  - *Modelli*: **M0** = HR, HER2, età, volume (log2), coorte; **M1** = M0 + 7 feature degli habitat; **M2** = 7 feature degli habitat + coorte.
  - *Analisi principale (una sola, su cui si basa la conclusione)*: M0 contro M1 con logistica classica, verosimiglianza sul training e guadagno di AUC sul test con DeLong.
  - *Secondarie*: (1) M0 della proposta (HR, HER2, età, più la coorte) contro lo stesso M1; (2) M2, con accanto le AUC del solo volume e della sola coorte; (3) sottotipi; (4) validazione tra coorti; (5) random forest come controllo (Christodoulou 2019: nessun vantaggio medio del machine learning sulla logistica).
  - *Sensibilità*: sola I-SPY2; ridge; k = 2; maschera erosa; senza le 4 con `crop_flag`; con le 23 escluse (18 train, 3 val, 2 test); senza le 61 con frammentazione mancante; senza le 3 con età mancante. Si riportano tutte. Un p-value sotto 0,05 solo in una di queste non cambia la conclusione.
  - *Soglia per classificare la pCR* (accuratezza, sensibilità, specificità): indice di Youden (Youden 1950). Con 0,50 il modello direbbe quasi sempre "no", perché la pCR è circa il 31%.
  - *Dove si scelgono soglia e iperparametri*: **validazione incrociata a 5 parti sul training**, non sulla validation come scritto sopra: con 129 pazienti e circa 42 pCR la scelta dipenderebbe molto dal caso. La validation è la prova generale prima del test.
  - *Intervalli al 95%*: bootstrap con 2.000 ripetizioni sulle pazienti valutate; per il guadagno di AUC, DeLong.
  - *Limite*: le analisi sono molte e qualcuna può risultare significativa per caso; per questo la principale è una sola.
**Risultati del passo 1: training e validation** (28/12/2026, scritti prima di aprire il test; script `src/05_models.py`, test `tests/test_05_models.py`, report `outputs/models_train_report.txt`)
- **Analisi principale**: gli habitat aggiungono informazione, chi² = 24,58 con 7 gradi di libertà, **p = 0,0009** (866 pazienti, 270 pCR). Ricalcolato con codice indipendente: stesso valore.
- **Il guadagno di previsione però è piccolo**: AUC sul training da 0,712 a 0,731; corretta per l'ottimismo (300 bootstrap) da 0,705 a 0,715, cioè **+0,009**.
- **Validation** (129 pazienti, 42 pCR), prova generale: M0 0,689 [0,591–0,786], M1 0,706 [0,608–0,803], M2 0,590 [0,481–0,698]; guadagno M0 → M1 +0,017 [−0,020; +0,055]. Solo volume 0,638, sola coorte 0,490. Random forest: 0,684 e 0,715.
- **Pesi in M1** (odds ratio per 1 DS, descrittivi): `adj` 0,66 [0,50–0,86], `frag_h2` 1,29 [1,03–1,62], `entropy` 1,39 [1,00–1,94]; le altre hanno intervalli che comprendono 1. `entropy` e `adj` sono correlate (ρ = 0,68) e hanno segno opposto: non vanno lette una alla volta. Volume: 0,76 per ogni raddoppio.
- **Secondarie**: M0 della proposta contro M1 chi² = 47,87, p < 0,0001 (comprende il volume); soli habitat oltre la coorte p = 0,013; **interazione con il sottotipo p = 0,74**. Modelli separati (p corretto con Holm): HER2+ 0,12, triplo negativo 0,23, HR+/HER2− 0,30.
- **Sensibilità**: M0 → M1 resta sotto 0,05 in tutte e 7 (p tra 0,0006 e 0,011; la più debole è la maschera erosa).
- **Prova a vuoto del passo 2** con pCR inventate al posto di quelle del test: funziona e rifiuta di ripartire una seconda volta.
**Risultati del passo 2: test** (28/12/2026, aperto una sola volta con l'ok dell'utente; `outputs/models_test_report.txt`, `models_test_auc.csv`, `models_test_predictions.csv`)

| Modello | Test (130 pazienti, 43 pCR): AUC | Tra coorti, I-SPY2 → I-SPY1 (160 pazienti, 43 pCR): AUC |
|---|---|---|
| M0 | **0,749** [0,657–0,827] | **0,767** [0,678–0,844] |
| M1 | **0,710** [0,615–0,795] | **0,732** [0,639–0,815] |
| M2 | 0,452 [0,349–0,565] | 0,505 [0,403–0,606] |
| Guadagno M0 → M1 (DeLong) | **−0,039** [−0,082; +0,004], p = 0,076 | **−0,035** [−0,080; +0,010], p = 0,13 |

- Alla soglia di Youden, sul test (accuratezza / sensibilità / specificità): M0 0,685 / 0,605 / 0,724; M1 0,654 / 0,535 / 0,713.
- **Conclusione, con la lettura fissata prima**: verosimiglianza significativa sul training e intervallo del guadagno che comprende lo zero = *il legame c'è, il miglioramento della previsione non è dimostrato*. **Va detto anche di più**: la tabella di lettura non prevedeva un guadagno negativo. Sulle pazienti nuove le stime vanno nella direzione opposta e gli habitat da soli non distinguono le pCR (AUC circa 0,5). **Il legame visto nel training quindi non è confermato.** Le due prove non sono del tutto indipendenti: 33 pazienti I-SPY1 stanno in entrambe.
- **Secondarie**: M0 della proposta 0,720 → M1 0,710, −0,010 [−0,074; +0,054], p = 0,76; solo volume 0,618; sola coorte 0,499; random forest 0,760 → 0,736, −0,025 [−0,061; +0,012]. Il modello clinico semplice va bene quanto la random forest.
- **Sottotipi** (descrittive): HR+/HER2− (55 pazienti, 7 pCR) 0,690 → 0,717; HER2+ (28, 13) 0,579 → 0,497; triplo negativo (47, 23) 0,621 → 0,558. Intervalli molto larghi.
- **Sensibilità**: il guadagno è negativo in tutte e 8 (da −0,022 con la maschera erosa a −0,045). In due l'intervallo sta tutto sotto lo zero: k = 2 (−0,044, p = 0,029) e senza le 61 con frammentazione mancante (−0,045, p = 0,046). Come fissato prima, non cambiano la conclusione.
- **Calibrazione** (livello, 0 = giusto; pendenza, 1 = giusta): test M0 +0,24 e 1,11, M1 +0,21 e 0,81; I-SPY1 M0 −0,34 e 1,27, M1 −0,30 e 0,90. In I-SPY1 la pCR è sovrastimata.
- **Controllo aggiunto dopo aver visto il risultato (post hoc, solo per capirlo)**: se fosse vero il modello M1 del training, un guadagno così basso si vedrebbe nello 0,2% dei casi; se fosse vero M0, nel 16%. I dati del test somigliano di più a una situazione in cui gli habitat non aggiungono nulla.
- **Spiegazioni possibili, non distinguibili con questi dati**: associazione casuale nel training, legame troppo debole per 7 feature in più (rumore aggiunto), differenze tra le pazienti dei gruppi.
- **Confronto con Fridman 2026** (ViT, stesso dataset e stessi split): AUC 0,78 su 99 pazienti I-SPY2 e 0,68 su 35 I-SPY1; con le variabili cliniche 0,85 su I-SPY2 (DeLong p = 0,06), ma con anche profilo genomico e braccio di terapia. L'articolo non riporta un modello solo clinico, quindi non risponde alla domanda M0 contro M1. Il nostro M0 sulle 97 pazienti I-SPY2 dà 0,759 (modello stimato sulla sola I-SPY2). Pazienti non del tutto coincidenti: confronto indicativo.
- **Revisione di fine fase**: verosimiglianza e AUC del test ricalcolate con codice indipendente (scikit-learn), previsioni identiche; intervallo del guadagno ricalcolato con il bootstrap [−0,086; +0,004]; nessuna paziente in comune tra training e test; split coerenti con la Fase 1 e nessuna esclusa nell'analisi principale; 58 test superati (43 + 15).
- **Regola da qui in avanti**: il test è stato usato. Modelli e feature non si cambiano più per migliorarne il risultato.
- *Punti aperti per la Fase 6*: se gli habitat aggiungono poco o nulla alla pCR oltre a sottotipo e volume, l'effetto del sottotipo che passa dagli habitat sarà probabilmente piccolo. Resta da stimare con il suo intervallo, ed è un risultato legittimo.
**Analisi aggiunte DOPO aver visto il test** (decise il 28/12/2026; regole scritte prima di calcolarle)

Servono a capire il risultato, non a sostituirlo: **la conclusione della Fase 5 resta quella del test**. Il test resta chiuso: si usano solo training e validation (995 pazienti). Valgono meno delle analisi fissate prima, perché sono state scelte conoscendo già il risultato.
1. **M0 contro M1 in validazione incrociata** (5 parti, ripetuta), con la stessa logistica. In ogni giro si ristima tutto sulle sole pazienti di addestramento: habitat (K-means, k = 3), imputazione, standardizzazione, modelli. *Perché*: il test ha solo 43 pCR, e qui ogni paziente è prevista da un modello che non l'ha vista. *Limite*: 866 di queste pazienti sono quelle in cui il legame era già stato visto; l'intervallo è approssimato, perché i giri condividono molte pazienti.
2. **Quanto gli habitat dipendono dal sottotipo**, senza pCR: mediane per sottotipo, quota della variabilità di ogni feature spiegata da sottotipo, volume, età e coorte, e capacità delle 7 feature di riconoscere HR e HER2. *Lettura*: se la dipendenza è forte, gli habitat ripetono ciò che M0 sa già; se è debole, portano informazione diversa ma poco legata alla pCR.
3. **Habitat contro misure semplici**: **MS** = M0 + media nel tumore di log(PE) e della variazione tardiva (voxel validi), cioè le due misure da cui nascono gli habitat. Stessa validazione incrociata e verosimiglianza sul training. *Lettura*: se MS vale quanto M1, dividere il tumore in habitat non dà nulla in più di due medie.
**Risultati delle analisi aggiunte dopo il test** (script `src/05_models_extra.py`, test `tests/test_05_models_extra.py`, report `outputs/models_extra_report.txt`; 995 pazienti, 312 pCR; 5 parti × 4 ripetizioni)
- **1. Validazione incrociata**: M0 0,702, M1 0,710, M2 0,567. Guadagno M0 → M1 **+0,008 [−0,009; +0,025]**, tra +0,006 e +0,011 nelle 4 ripetizioni. È lo stesso ordine di grandezza della stima corretta per l'ottimismo (+0,009): un guadagno minimo, che può essere zero. L'intervallo è probabilmente troppo stretto (Bates 2024).
- **2. Gli habitat quasi non dipendono dal sottotipo**: il sottotipo (4 categorie) spiega **meno dell'1%** della variabilità di ognuna delle 7 feature (da 0,08% a 0,86%). Sottotipo, volume, età e coorte insieme ne spiegano dal 2% al 17%; la parte maggiore viene dalla coorte (fino al 13% per l'entropia) e dal volume (fino al 5%). Le 7 feature non riconoscono HR (AUC 0,503) né HER2 (0,518). **Quindi gli habitat non ripetono ciò che M0 sa già: misurano altro, ma questo altro è poco legato alla pCR.**
- **3. Due medie semplici non aiutano**: M0 → MS −0,004 [−0,011; +0,004], verosimiglianza sul training p = 0,14. Aggiungere gli habitat a MS migliora la verosimiglianza sul training (p = 0,003), ma il guadagno di AUC MS → M1 è +0,012 [−0,004; +0,028]. La forma e la disposizione degli habitat contengono quindi qualcosa in più delle medie, senza un miglioramento dimostrato della previsione. MS non è stato provato sul test.
- **La conclusione della Fase 5 non cambia.**
- *Fonti* (abstract letti): Krstajic 2014 (ripetere la validazione incrociata); LeDell 2015 (intervalli per l'AUC in validazione incrociata); Bates 2024 (gli intervalli usuali sono troppo stretti).
- *Controlli*: AUC della prima ripetizione e quote spiegate ricalcolate con codice indipendente, coincidenti; 5 test nuovi superati (63 in tutto).
- *Conseguenza importante per la Fase 6*: se il sottotipo quasi non cambia gli habitat, la freccia sottotipo → habitat è molto debole nei nostri dati, e **l'effetto del sottotipo sulla pCR che passa dagli habitat sarà con ogni probabilità vicino a zero**. Da discutere con i relatori prima di impostare la mediazione. Il DAG non si cambia per questo motivo senza una decisione.

**Checkpoint con il relatore.** Mostragli i risultati prima di passare all'analisi causale.

---

## Fase 6: Analisi causale (settimane 4-5)

**Cosa fare**
1. **DAG.** Disegna il grafo: sottotipo (HR, HER2) → habitat → pCR; sottotipo → pCR; età come confondente.
2. **Effetto aggiustato.** Con DoWhy stima l'effetto dell'eterogeneità sulla pCR, aggiustando per sottotipo, età, **volume e coorte** (nel DAG il volume e la coorte influenzano sia gli habitat sia la pCR).
3. **Mediazione.** Stima l'effetto naturale diretto e indiretto: quanta parte dell'effetto del sottotipo sulla pCR passa attraverso gli habitat. I mediatori sono due in sequenza (volume → habitat), quindi `statsmodels.stats.mediation`, che ne gestisce uno solo, non basta. *Proposta, da approvare con il relatore*: scomporre l'effetto totale in via volume, via habitat oltre il volume e diretto (che comprende la terapia), in differenze di probabilità, con due modelli logistici per la pCR (senza e con gli habitat) e pesi per età e coorte (VanderWeele e Vansteelandt 2014; Steen 2017). Sensibilità: effetti interventional (Vansteelandt e Daniel 2017).
4. **Robustezza**: test di confutazione di DoWhy (placebo treatment, random common cause, data subset), E-value e intervalli di confidenza con il bootstrap.

**Come**
- Definisci il DAG come stringa `networkx`/`gml` e passalo a `dowhy.CausalModel`. Segui i quattro passi della libreria: model, identify, estimate, refute.
- Lavora su tutta la coorte I-SPY. Qui non stai predicendo, stai stimando effetti, quindi non serve lo split.

**Decisioni prese DOPO i risultati della Fase 5 e PRIMA di calcolare qualunque effetto causale** (28/12/2026)

Queste scelte arrivano quando si sa già che gli habitat non migliorano la previsione sul test e che il sottotipo spiega meno dell'1% della loro variabilità. Valgono quindi meno di scelte fatte alla cieca, e va detto.
- **1. Domanda causale: resta quella prevista**, sottotipo → volume → habitat → pCR. L'effetto si riporta con il suo intervallo anche se è vicino a zero.
  - *Perché*: è la domanda fissata prima dei risultati e la parte più originale del lavoro. Cambiarla ora vorrebbe dire scegliere l'ipotesi conoscendo già i dati (HARKing, Kerr 1998, PMID 15647155, abstract letto).
  - *Cosa ci si aspetta*: un effetto via habitat quasi nullo, perché sono deboli sia sottotipo → habitat sia habitat → pCR. Un intervallo stretto intorno a zero risponde comunque alla domanda; uno largo vuol dire che i dati non bastano.
  - *Limite*: il sottotipo non si può assegnare come una terapia. "Effetto" va letto come scomposizione di una differenza sotto le ipotesi del DAG (VanderWeele e Robinson 2014, PMID 24887159, stesso problema per la razza).
  - *Alternativa scartata*: *cambiare domanda causale* dopo aver visto la Fase 5.
- **2. Esposizione: sottotipo in tre gruppi, con HR+/HER2− come riferimento.** Due confronti: HER2+ contro HR+/HER2− e triplo negativo contro HR+/HER2−. Controllo con quattro gruppi (HER2+ diviso in HR+/HER2+ e HR−/HER2+).
  - *Perché*: sono i gruppi della Tabella 1 e quelli usati per la pCR in I-SPY 1 (Esserman 2012, PMID 22649152, abstract letto). Il riferimento è il gruppo più numeroso e con meno pCR: 440 pazienti (71 pCR), contro 288 HER2+ (131) e 397 triplo negative (153). Ogni sottotipo è presente in tutte e due le coorti (minimo 43 pazienti) e in tutte le fasce d'età (minimo 41).
  - *Limite*: HER2+ mescola HR+/HER2+ (174 pazienti, 61 pCR) e HR−/HER2+ (114, 70 pCR). Per questo c'è il controllo a quattro gruppi. La Fase 5 usava HR e HER2 come due variabili: qui servono gruppi da confrontare.
  - *Alternativa scartata*: *HR e HER2 separati* (risponde a un'altra domanda, l'effetto di un recettore a parità dell'altro; senza interazione assume che HR pesi uguale nelle HER2+ e nelle HER2−).
- **3. Metodo di mediazione: due mediatori in fila (volume → habitat), habitat come blocco unico, risultato in punti percentuali di pCR.** Per ogni confronto l'effetto totale si divide in tre parti che, sommate, danno il totale: *via volume* (compreso volume → habitat), *via habitat oltre il volume*, *diretto* (compresa la terapia). Si riporta anche la somma delle due parti mediate (volume e habitat insieme).
  - *Come si calcola*: pesi per età e coorte, stimati sui tre gruppi, che rendono i gruppi confrontabili; pCR media pesata per i due estremi; due logistiche per la pCR (con sottotipo, volume, età e coorte; senza e con le 7 feature degli habitat, senza interazioni) per i passi intermedi, applicate alle pazienti HR+/HER2− come se avessero l'altro sottotipo. Intervalli al 95% con il bootstrap sulle pazienti, rifacendo pesi e modelli ogni volta.
  - *Perché*: il volume influenza gli habitat, quindi analizzare un mediatore alla volta non è valido (VanderWeele e Vansteelandt 2014, PMID 25580377, passaggi sul metodo letti nel testo; Steen 2017, PMID 28472328, abstract). Differenze di probabilità e non odds ratio, perché la pCR non è rara (31%). Media sulla popolazione: Muller e MacLehose 2014 (PMID 24603316, abstract).
  - *Prova prima di usarlo*, con pCR inventata e struttura dei dati simile alla nostra (1.125 pazienti, 240 ripetizioni, 200 bootstrap ciascuna; HER2+): effetto via habitat vero 0 / 0,3 / 9,5 punti, stima media 0,0 / 0,3 / 9,4, semiampiezza dell'intervallo 1,4 / 1,5 / 6,2; copertura degli intervalli 92-98%.
  - *Limiti*: serve che non ci siano cause comuni non misurate; la più dubbia è la proliferazione (Ki-67, grado), che non abbiamo. Separare volume e habitat richiede anche che i due non abbiano cause comuni non misurate; la loro somma no. Senza interazioni si assume che gli habitat pesino allo stesso modo in tutti i sottotipi (in Fase 5 interazione p = 0,74): la versione con interazioni è un controllo, più incerto.
  - *Alternative scartate*: *`statsmodels` con un mediatore alla volta* (non valido qui); *solo volume e habitat insieme* (non risponde alla domanda sugli habitat).
- **4. Pazienti: tutte le 1.125** (440 HR+/HER2−, 288 HER2+, 397 triplo negative), test compreso, come previsto dalla roadmap.
  - *Perché*: qui si stima un effetto, non si valuta una previsione, quindi servono più pazienti possibile e l'intera coorte. Il test è anche il gruppo in cui il legame habitat → pCR non è stato confermato: toglierlo vorrebbe dire tenere quasi solo i dati favorevoli. I modelli della Fase 5 e la loro valutazione non cambiano. Fonti sulla differenza tra previsione e causalità: van Diepen 2017 (PMID 28339854) e Ramspek 2021 (PMID 34392488), abstract letti; il ragionamento sul test è nostro.
  - *Limite*: sono le stesse pazienti della Fase 5, quindi **la Fase 6 non è una conferma indipendente**.
  - Valori mancanti riempiti come in Fase 5, con le stesse regole stimate sul training (età 49 anni per 3 pazienti, frammentazione dalle 20 più simili per 61); sono trattati come misurati.
  - *Alternativa scartata*: *senza il test* (995 pazienti: si perde precisione senza un vantaggio, perché non c'è un modello da mettere alla prova).
- **5. Effetto aggiustato habitat → pCR: entropia come misura principale**, le altre sei feature degli habitat come secondarie, una alla volta, con correzione di Holm. Effetto = pCR media attesa con l'entropia al 75° percentile (0,94, per esempio 50% / 25% / 25%) meno quella attesa al 25° (0,72, per esempio 70% / 22% / 8%), in punti percentuali, con una logistica.
  - *Aggiustamento*: sottotipo, età, volume, coorte. È l'insieme che DoWhy ricava dal DAG. Le altre feature degli habitat restano fuori, perché descrivono la stessa cosa.
  - *Perché l'entropia*: misura direttamente quanto gli habitat sono mescolati, in un solo numero, ed è una misura già usata per la pCR (Zhu 2026, con habitat costruiti in modo diverso).
  - *Limiti*: non dice quale habitat prevale; dipende dal modello degli habitat (in I-SPY1 Spearman 0,52 tra il vecchio e il nuovo modello, Fase 4). Nessuno può assegnare un'entropia: è un'associazione aggiustata, causale solo se il DAG è giusto (Hernán e Taubman 2008, PMID 18695657, abstract, stesso problema per l'obesità). La scelta non è alla cieca: in M1 (Fase 5) l'odds ratio dell'entropia era 1,39 [1,00–1,94].
  - *Alternativa scartata*: *adiacenza* (tiene conto dello spazio, ma è la feature con il legame più netto in Fase 5: sceglierla ora vorrebbe dire scegliere il risultato migliore).
- **6. Controlli di robustezza, elenco chiuso: si riportano tutti.**
  - *Mediazione*: sola I-SPY2; k = 2; quattro sottotipi; volume e habitat con peso diverso in ogni sottotipo (interazioni); con le 23 escluse; effetti *interventional* (Vansteelandt e Daniel 2017, PMID 27922534, parti sul metodo lette nel testo).
  - *Effetto dell'entropia*: sola I-SPY2; k = 2; relazione curva (termine al quadrato); tre test di DoWhy (placebo, causa comune casuale, sottoinsieme dell'80%; Sharma e Kiciman 2020, arXiv 2011.04216).
  - *Confondente nascosto*: E-value per l'effetto dell'entropia (VanderWeele e Ding 2017, PMID 28693043) e per quello via habitat (Smith e VanderWeele 2019, PMID 31348008), abstract letti.
  - *Lettura fissata prima dei risultati*, sulla sola analisi principale: intervallo tutto da una parte dello zero = effetto compatibile con il DAG, se ne dice la dimensione; intervallo che comprende lo zero = **effetto non dimostrato**, e si dice il più grande ancora compatibile con i dati. I controlli non cambiano la conclusione.
  - *Limiti*: superare i test di DoWhy non dimostra che il DAG è giusto; con un effetto quasi nullo l'E-value dice poco; con tanti controlli uno può risultare significativo per caso.
  - *Nota tecnica*: DoWhy 0.8 è la versione più recente installabile con Python 3.14 e non è compatibile con `networkx` 3.7 e `pandas` 3.1. Si usa con un adattatore per una funzione rinominata e uno stimatore nostro (logistica e differenza di probabilità medie).

**Risultati** (28/12/2026; script `src/06_causal.py`, test `tests/test_06_causal.py`, report `outputs/causal_report.txt`, tabella `outputs/causal_effects.csv`; 1.125 pazienti, 355 pCR, 2.000 bootstrap)

*Mediazione, analisi principale* (punti percentuali di pCR, intervallo al 95%)

| | HER2+ contro HR+/HER2− | Triplo negativo contro HR+/HER2− |
|---|---|---|
| Totale | **+29,2** [+22,2; +35,7] | **+22,1** [+16,4; +27,7] |
| Via volume | −0,5 [−2,2; +1,1] | −1,0 [−2,4; +0,2] |
| **Via habitat, oltre il volume** | **+0,1 [−1,4; +1,7]** | **−0,1 [−1,5; +1,2]** |
| Diretto (compresa la terapia) | +29,6 [+22,9; +35,9] | +23,2 [+17,3; +28,9] |
| Volume + habitat insieme | −0,4 [−2,5; +1,8] | −1,2 [−3,0; +0,6] |

- **Conclusione, con la lettura fissata prima**: l'intervallo comprende lo zero, quindi **un effetto del sottotipo che passa dagli habitat non è dimostrato**. Il più grande ancora compatibile con i dati è circa +1,7 punti su 29 per HER2+ e circa 1,5 punti in valore assoluto su 22 per il triplo negativo. Quasi tutta la differenza di pCR tra i sottotipi è "diretta", cioè non passa né dal volume né dagli habitat misurati qui.
- **È un risultato informativo**, perché gli intervalli sono stretti: vale però per *questi* habitat e se le ipotesi del DAG sono vere. "Diretto" non vuol dire "solo biologia": comprende la terapia, che cambia con il sottotipo.
- **Controlli**: via habitat sempre tra −0,5 e +0,5 punti e intervallo che comprende sempre lo zero (sola I-SPY2, k = 2, quattro sottotipi, interazioni, con le 23 escluse, effetti interventional). L'intervallo più largo è quello con le interazioni per HER2+: −0,4 [−2,8; +2,0].
- **Quattro sottotipi**: l'effetto totale è molto diverso dentro le HER2+, +18,9 [+10,7; +26,4] per HR+/HER2+ e +44,9 [+34,5; +54,8] per HR−/HER2+. Via habitat −0,3 e +0,5.
- **Pesi**: età media e quota di I-SPY1 uguali nei tre gruppi dopo la pesatura (48,6-48,7 anni; 14,2%); peso massimo 5,4, numerosità efficace almeno il 98%.

*Effetto aggiustato dell'entropia* (75° contro 25° percentile)
- Principale: pCR attesa da 31,8% a 31,1%, **−0,7 [−4,1; +2,8]**: **non dimostrato**. Sola I-SPY2 −0,2 [−4,1; +3,6]; k = 2 +1,0 [−1,6; +3,7]; relazione curva −0,7 [−6,0; +4,6].
- DoWhy ricava dal DAG lo stesso aggiustamento (sottotipo, età, volume, coorte) e la stessa stima (−0,74). Placebo +0,06; causa comune casuale −0,73; sottoinsieme dell'80% −0,61: superati, ma con un effetto quasi nullo dicono poco.
- **Secondarie** (una feature alla volta, p corretto con Holm): `adj` −4,8 [−8,6; −1,2], p = 0,0099, **Holm 0,060**; `frag_h2` +5,0 [+0,9; +9,3], Holm 0,11; `frag_h1` +4,6 [−0,3; +9,3], Holm 0,24; `frac_h3` +2,6, `frac_h2` −1,5 e `frag_h3` −2,1, Holm tra 0,65 e 0,70. Nessuna resta sotto 0,05 dopo la correzione. `adj` e `frag_h2` sono le stesse due viste in Fase 5 e le pazienti sono in gran parte le stesse: non è una conferma.
- **Coerenza con la Fase 5**: in M1 l'entropia aveva odds ratio 1,39, qui da sola è vicina a zero. Non è una contraddizione: in M1 il peso è a parità delle altre feature degli habitat, tra cui l'adiacenza, che è correlata con l'entropia e ha segno opposto.

*E-value*: entropia 1,18; via habitat 1,04 (HER2+) e 1,07 (triplo negativo); per tutti l'estremo dell'intervallo dà 1. Vuol dire che non c'è un effetto da "spiegare via", non che il risultato sia fragile. Un confondente nascosto potrebbe anche mascherare un effetto vero, e questi controlli non lo escludono.

*Revisione di fine fase*: stime ricalcolate con codice indipendente (scikit-learn, preparazione dei dati rifatta), uguali al centesimo di punto; intervalli ricalcolati con un'altra implementazione e un altro seme (1.500 bootstrap), differenze entro 0,5 punti (entro 0,1 per la parte via habitat); 75 test superati (63 + 12), quelli nuovi su dati inventati con effetto noto; file della Fase 5 invariati; nessuna esclusa nell'analisi principale.

*Limiti da dichiarare*: scelte fatte dopo la Fase 5; stesse pazienti della Fase 5; DAG non dimostrabile; proliferazione (Ki-67, grado) e terapia non osservate; HR+ definito in modo diverso nelle due coorti; valori mancanti trattati come misurati; la mediazione con un'esposizione non assegnabile è una scomposizione, non l'effetto di un intervento.

**Perché.** È la parte "Causal AI" della proposta, riformulata in modo difendibile. Mette per iscritto le ipotesi (il DAG) e verifica quanto i risultati reggono se quelle ipotesi sono sbagliate. Nella mia ricerca è anche l'aspetto più nuovo del tuo lavoro.

---

## Rischi principali

- **Spazio su disco.** È il blocco più probabile: risolvilo nella Fase 0.
- **Ritardo nelle fasi 2-3.** Inizia da I-SPY1, che conta 172 pazienti e pesa 1,3 GB. Metti a punto tutta la pipeline lì, poi estendila a I-SPY2.
- **La parte causale dà risultati deboli.** Va bene così. Un effetto indiretto piccolo, con analisi di robustezza fatta bene, è un risultato legittimo e coerente con la letteratura.

