# Letteratura – verifica di originalità e lavori di confronto

Ricerca fatta il 12/11/2026 (3 ricerche web mirate) e completata il 28/12/2026 con PubMed, Europe PMC, OpenAlex e Google Scholar.
**NON è una revisione sistematica**: Embase e Scopus non sono stati consultati e di alcune ricerche sono stati visti solo i primi risultati.

## Esito in breve

- **Mediazione causale sottotipo → habitat → pCR: nessuno studio trovato**, per quanto a nostra conoscenza. È la parte più originale della tesi.
- **La mediazione con feature DCE-MRI in sé non è nuova** (Liu e Hu 2022): va citata, e non si può scrivere "prima analisi di mediazione con la risonanza nel tumore al seno".
- **Habitat DCE-MRI per la pCR: esistono**, anche con il confronto con un modello clinico (Zhu 2026) e anche su I-SPY2 (Yu 2026). In questi studi non abbiamo trovato una mediazione che parta dal sottotipo.
- *Correzione del 28/12/2026*: prima qui c'era scritto che gli studi sugli habitat usavano solo coorti diverse da I-SPY e non si confrontavano con un modello clinico. Non è vero.
- **Valore aggiunto rispetto al sottotipo: evidenza contrastante** (alcuni sì, altri no), quindi M0 vs M1 su >1.100 pazienti con test tra coorti è una domanda aperta.

## Lavori da citare

### Più vicino al nostro (letto l'abstract)
- **Kantha & Loew 2026**, *Pretreatment DCE-MRI Resolves Response Quality Within Pathologic Endpoints in Neoadjuvant Breast Cancer*, arXiv:2608.22097 (preprint, non revisionato). https://arxiv.org/abs/2608.22097
  - Dati: I-SPY1, I-SPY2, Duke e altri (~1.200 pazienti).
  - Feature: **entropia** dell'enhancement pre-trattamento con una soglia (stato "favorevole"/"avverso"), **niente habitat né clustering**.
  - Outcome: **recidiva** tra le pazienti che hanno risposto (pCR/RCB come riferimento), **non predizione della pCR**.
  - Nessuna analisi causale/mediazione; analisi soprattutto nel sottogruppo HER2+.
  - → **Non si sovrappone** al nostro lavoro; utile come conferma che l'eterogeneità pre-trattamento sui dati I-SPY ha valore informativo.

### Habitat per la pCR
- **Zhu et al. 2026**, *J Magn Reson Imaging* (testo letto): 363 pazienti, 3 centri, non I-SPY. Habitat da immagini PE con supervoxel + K-means, entropia di volume e di intensità. **Confronta un modello clinico, uno di sola eterogeneità e uno integrato** (test di DeLong a favore dell'integrato). Il volume del tumore non è considerato; nessuna analisi causale. https://pubmed.ncbi.nlm.nih.gov/41965129/
- **Yu et al. 2026**, *J Immunother Cancer* (testo consultato): habitat intratumorali e peritumorali con radiomica, addestrati per prevedere le strutture linfoidi terziarie; il punteggio è poi valutato sulla risposta alla terapia, anche su **I-SPY2** (pCR). Nessuna mediazione. https://pubmed.ncbi.nlm.nih.gov/42692536/
- **Wang P et al. 2026**, *Acad Radiol* (abstract): 658 pazienti, 4 centri; radiomica del tumore intero, habitat, zona peritumorale e variabili cliniche. https://pubmed.ncbi.nlm.nih.gov/42570910/
- **Zhang B et al. 2026**, *Acad Radiol* (abstract): 301 pazienti, multicentrico; habitat intratumorali e zone peritumorali, con anche un modello clinico. https://pubmed.ncbi.nlm.nih.gov/41456995/

### Mediazione con la risonanza nel tumore al seno
- **Liu e Hu 2022**, *Comput Struct Biotechnol J* (metodi e risultati sulla mediazione letti): mediazione genomica → feature DCE-MRI (deep learning) → **sopravvivenza**, dati TCGA. Stessa struttura della nostra idea, ma l'esposizione non è il sottotipo HR/HER2, le feature non sono habitat e l'esito non è la pCR. https://pubmed.ncbi.nlm.nih.gov/35664228/

### Eterogeneità oltre HR/HER2
- **Wu et al. 2018**, eterogeneità spaziale della perfusione su I-SPY1: aggiunge informazione oltre ER/PR/HER2, ma per la **sopravvivenza libera da recidiva** e non per la pCR. https://ncbi.nlm.nih.gov/pmc/articles/PMC6029132
- I-SPY2, indice di eterogeneità per i responder all'inibitore di AKT (multi-omica). https://pmc.ncbi.nlm.nih.gov/articles/PMC12874905/

### Radiomica contro sottotipo (evidenza contrastante)
- A favore: radiomica + sottotipo meglio del solo sottotipo. https://link.springer.com/article/10.1186/s13058-020-01291-w
- Contro: nessun valore aggiunto rispetto al modello clinico (multicentrico). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8157878/
- Radiomica per classificare il sottotipo (gli habitat dipendono dal sottotipo: freccia sottotipo → habitat nel DAG). https://pmc.ncbi.nlm.nih.gov/articles/PMC12634091/

## Per il DAG
- Un preprint recente tratta il sottotipo come **confondente** tra radiomica e pCR (influenza sia l'aspetto in risonanza sia la risposta). È coerente con il nostro DAG: il sottotipo sta a monte, gli habitat in mezzo (mediatore). Riferimento esatto da recuperare.

## Riferimenti da recuperare

Ogni scelta di metodo presa finora che ha bisogno di una fonte nella tesi. I riferimenti proposti vengono **dalla memoria e non sono ancora verificati**: prima di citarli, controlla autori, anno e rivista su PubMed o Google Scholar.

| Fase | Scelta da giustificare | Riferimento proposto (da verificare) |
|---|---|---|
| 0-1 | Dati I-SPY1 su TCIA e trial ACRIN 6657 | Hylton et al. 2012 (già letto); Hylton et al. 2016, *Radiology* (FTV e sopravvivenza libera da recidiva, I-SPY 1); Clark et al. 2013, *J Digit Imaging* (TCIA) |
| 2 | Soglia PE ≥ 70% per i voxel validi (FTV) | Hylton et al. 2012 (già letto) |
| 2-3 | Tolleranza ±5% per wash-out, plateau e crescita continua | **Fonte da trovare.** Attenzione: il lessico ACR BI-RADS per la RM usa probabilmente ±10% per la fase tardiva. Serve una fonte per ±5%, oppure va detto che la soglia è solo descrittiva (frazioni e nomi degli habitat) e non entra nel clustering |
| 2 | Forme della curva (tipo I, II, III) | Kuhl et al. 1999 (già letto) |
| 3 | Concetto di "habitat" tumorali | Gatenby, Grove e Gillies 2013, *Radiology* ("Quantitative imaging in cancer evolution and ecology"); Napel et al. 2018, *Cancer* (radiomica e habitat) |
| 3 | Habitat DCE-MRI per la pCR, clustering dei voxel tra pazienti | Wu et al. 2016, *J Magn Reson Imaging* (partizione intratumorale della DCE-MRI per la risposta alla NAC); Wu et al. 2018 (già in elenco); i due studi sugli habitat per la pCR già in elenco |
| 3 | K-means e inizializzazione k-means++ | Lloyd 1982 o MacQueen 1967; Arthur e Vassilvitskii 2007 |
| 3 | GMM e BIC | Schwarz 1978 (BIC) |
| 3 | Silhouette | Rousseeuw 1987, *J Comput Appl Math* |
| 3 | ARI | Hubert e Arabie 1985, *J Classification* |
| 3 | Scelta di k tramite la stabilità su sotto-campioni | Lange et al. 2004, *Neural Computation*; Ben-Hur et al. 2002 |
| 3 | scikit-learn | Pedregosa et al. 2011, *JMLR* |
| 3-5 | Adattare tutto solo sul training (data leakage) | Kapoor e Narayanan 2023, *Patterns* |
| 6 | Preprint che tratta il sottotipo come confondente | Riferimento esatto da recuperare (vedi "Per il DAG") |
| 6 | Una fonte per ogni freccia del DAG (`src/dag.py`), soprattutto età → sottotipo (tripli negativi più frequenti nelle giovani), età → volume, età → habitat, età → pCR, sottotipo → volume, coorte → habitat (scanner e protocollo) | **Fonti da trovare.** Già indicate: sottotipo → habitat (studio di radiomica per il sottotipo, in "Radiomica contro sottotipo"); volume → pCR (Goorts 2017, *Breast Cancer Res Treat*, PMID 28205044; Hylton 2012 solo per la variazione del volume durante la terapia) |
| 6 | E-value per la sensibilità al confondimento non misurato | VanderWeele e Ding 2017, *Ann Intern Med* (PMID 28693043); per la mediazione Smith e VanderWeele 2019, *Epidemiology* (PMID 31348008). Abstract letti |
| 6 | Mediazione con due mediatori in fila | VanderWeele e Vansteelandt 2014, *Epidemiol Methods* (PMID 25580377, parti sul metodo lette nel testo); Steen 2017, *Am J Epidemiol* (PMID 28472328, abstract). Come riportarla: AGReMA, Lee 2021, *JAMA* (PMID 34546296, abstract) |
| 6 | Effetti interventional | Vansteelandt e Daniel 2017, *Epidemiology* (PMID 27922534, parti sul metodo lette nel testo) |
| 6 | Differenze di probabilità medie dopo una logistica | Muller e MacLehose 2014, *Int J Epidemiol* (PMID 24603316). Abstract letto |
| 6 | Domanda causale non cambiata dopo i risultati (HARKing) | Kerr 1998, *Pers Soc Psychol Rev* (PMID 15647155). Abstract letto |
| 6 | Esposizioni che non si possono assegnare (sottotipo, entropia) | VanderWeele e Robinson 2014, *Epidemiology* (PMID 24887159); Hernán e Taubman 2008, *Int J Obes* (PMID 18695657). Abstract letti |
| 6 | Tre gruppi di sottotipo per la pCR | Esserman 2012, *J Clin Oncol* (PMID 22649152). Abstract letto |
| 6 | Tutta la coorte: stimare un effetto non è prevedere | van Diepen 2017, *Nephrol Dial Transplant* (PMID 28339854); Ramspek 2021, *Eur J Epidemiol* (PMID 34392488). Abstract letti; non parlano di split |
| 6 | DoWhy | Sharma e Kiciman 2020, arXiv 2011.04216 (titolo e autori controllati) |
| 4 | Entropia di Shannon delle frazioni degli habitat | Shannon 1948, *Bell System Technical Journal* |
| 4 | Regioni connesse a 26 vicini (convenzione nella radiomica) | van Griethuysen et al. 2017, *Cancer Research* (pyradiomics; verificare che la connettività predefinita delle zone sia a 26 vicini) |
| 4 | Adiacenza tra habitat (matrice di interazione spaziale) | Wu et al. 2018 (già in elenco) |
| 4 | Filtro delle feature correlate con \|r\| > 0,9 | **Fonte da trovare** (soglia comune negli studi di radiomica) |
| 5 | Coorte come variabile nei modelli | Wynants 2018, *Stat Methods Med Res* (PMID 27647815); Falconieri 2020, *Biom J* (PMID 31957077); Chyzhyk 2022, *GigaScience* (PMID 35277962). Abstract letti |
| 5 | Verosimiglianza per il valore aggiunto, DeLong solo sul test | Demler 2012, *Stat Med* (PMID 22415937); Seshan 2013, *Stat Med* (PMID 23034816); Collins 2016, *Stat Med* (PMID 26553135, almeno 100 eventi). Abstract letti |
| 5 | Logistica classica, ridge come sensibilità; numerosità | Van Calster 2020 (PMID 32401702) e Riley 2021 (PMID 33307188); Riley 2020, *BMJ* (PMID 32188600); van Smeden 2016 (PMID 27881078). Letti gli abstract, tranne Riley 2020 (criteri da una fonte secondaria): da aprire |
| 5 | Ottimismo del modello con il bootstrap | Steyerberg 2001, *J Clin Epidemiol* (PMID 11470385). Abstract letto |
| 5 | Frammentazione mancante riempita con le pazienti più simili | Troyanskaya 2001, *Bioinformatics* (PMID 11395428); Donders 2006, *J Clin Epidemiol* (PMID 16980149). Abstract letti |
| 5 | Logaritmo del volume | **Fonte da trovare** (nessuna negli studi I-SPY controllati). Contro la divisione in classi: Royston 2006, *Stat Med* (PMID 16217841), abstract letto |
| 5 | Sottotipi con il test di interazione | Brookes 2004, *J Clin Epidemiol* (PMID 15066682), abstract letto; Wang 2007, *N Engl J Med* (PMID 18032770), da leggere |
| 5 | Validazione tra coorti con habitat ristimati | Kapoor 2023, *Patterns* (PMID 37720327); Debray 2015, *J Clin Epidemiol* (PMID 25179855). Abstract letti |
| 5 | DeLong, indice di Youden, random forest come controllo, come riportare i risultati | DeLong 1988 (PMID 3203132); Youden 1950 (PMID 15405679, senza abstract); Christodoulou 2019 (PMID 30763612); TRIPOD+AI, Collins 2024 (PMID 38626948) |
| 5 | Validazione incrociata ripetuta e suoi intervalli | Krstajic 2014, *J Cheminform* (PMID 24678909); LeDell 2015, *Electron J Stat* (PMID 26279737); Bates 2024, *J Am Stat Assoc* (PMID 39308484, gli intervalli usuali sono troppo stretti). Abstract letti |
| 5 | Volume tenuto separato dalle feature di eterogeneità | Welch 2019, *Radiother Oncol* (PMID 30416044); Zhu 2026 (PMID 41965129). Abstract letti |
| — | Esclusione di pazienti per problemi di acquisizione (rapporto del fondo) | Nessuna fonte specifica: è una regola nostra, motivata dai dati (roadmap, Fase 2) |
