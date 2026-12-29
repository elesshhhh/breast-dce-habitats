# Letteratura – verifica di originalità e lavori di confronto

Ricerca fatta il 12/11/2026 (3 ricerche web mirate), completata il 28/12/2026 con PubMed, Europe PMC, OpenAlex e Google Scholar, e controllata sulle fonti il 29/12/2026.
**NON è una revisione sistematica**: Embase e Scopus non sono stati consultati e di alcune ricerche sono stati visti solo i primi risultati.

## Esito in breve

- **Mediazione causale sottotipo → habitat → pCR: nessuno studio trovato**, per quanto a nostra conoscenza. È la parte più originale della tesi.
- **La mediazione con feature DCE-MRI in sé non è nuova** (Liu e Hu 2022): va citata, e non si può scrivere "prima analisi di mediazione con la risonanza nel tumore al seno".
- **Habitat DCE-MRI per la pCR: esistono**, anche con il confronto con un modello clinico (Zhu 2026) e anche su I-SPY2 (Yu 2026). In questi studi non abbiamo trovato una mediazione che parta dal sottotipo.
- **Eterogeneità e pCR su I-SPY2, insieme alle variabili cliniche: esiste** (Shi 2023, risultato positivo; risultato positivo anche in Huang 2025, su 9 centri). **Anche la prova da I-SPY2 a I-SPY1 con il volume nel modello di base esiste** (Tripathi 2026, preprint, nessun miglioramento). Non si possono presentare come novità.
- *Correzione del 28/12/2026*: prima qui c'era scritto che gli studi sugli habitat usavano solo coorti diverse da I-SPY e non si confrontavano con un modello clinico. Non è vero.
- **Valore aggiunto rispetto al sottotipo: evidenza contrastante** (alcuni sì, altri no), quindi il confronto M0 contro M1 riguarda una domanda ancora aperta.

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
- **Xu et al. 2025**, *Cancer Imaging* (abstract e alcuni passaggi): 203 pazienti; habitat con K-means insieme a radiomica di T2, DWI e DCE. AUC 0,91, ma su sole 41 pazienti di test. https://pmc.ncbi.nlm.nih.gov/articles/PMC12395702/
- **Ramtohul et al. 2024**, *Radiology* (abstract): solo triplo negativo con chemio-immunoterapia, 112 pazienti di training e 83 di test; radiomica da mappe di perfusione, AUC 0,80. https://pubmed.ncbi.nlm.nih.gov/39225608/
- **Shi et al. 2023** e **Huang et al. 2025**, *Radiology*: eterogeneità da sotto-regioni del tumore. Dettagli in "Valore aggiunto oltre il modello clinico".

### Mediazione con la risonanza nel tumore al seno
- **Liu e Hu 2022**, *Comput Struct Biotechnol J* (metodi e risultati sulla mediazione letti): mediazione genomica → feature DCE-MRI (deep learning) → **sopravvivenza**, dati TCGA. Stessa struttura della nostra idea, ma l'esposizione non è il sottotipo HR/HER2, le feature non sono habitat e l'esito non è la pCR. https://pubmed.ncbi.nlm.nih.gov/35664228/

### Eterogeneità oltre HR/HER2
- **Wu et al. 2018**, eterogeneità spaziale della perfusione su I-SPY1: aggiunge informazione oltre ER/PR/HER2, ma per la **sopravvivenza libera da recidiva** e non per la pCR. https://ncbi.nlm.nih.gov/pmc/articles/PMC6029132
- I-SPY2, indice di eterogeneità per i responder all'inibitore di AKT (multi-omica). https://pmc.ncbi.nlm.nih.gov/articles/PMC12874905/

### Valore aggiunto oltre il modello clinico (evidenza contrastante)

*Correzione del 29/12/2026*: come studio "a favore" qui era citato Sutton 2020 (PMID 32466777), che però classifica la pCR usando anche la risonanza **dopo** la chemioterapia. Non riguarda la previsione prima della terapia: tolto.

**Nessun miglioramento**
- **Granzier et al. 2021**, *Cancers* (testo consultato): 320 tumori, 2 ospedali, risonanza pre-trattamento. AUC in validazione, in tre diverse divisioni dei dati: radiomica 0,50-0,55; clinico 0,71-0,77; combinato 0,69-0,73. Nessun valore aggiunto. Gli autori precisano che questo non dimostra che la radiomica sia inutile (scanner e protocolli diversi, poche pazienti per sottotipo). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8157878/
- **Tripathi 2026**, Research Square (**preprint, non revisionato, un solo autore**; testo consultato): **stesso dataset nostro** (BreastDCEDL), modelli stimati su I-SPY2 e provati su I-SPY1 e Duke. Base = età, HR, HER2 e logaritmo del volume; aggiunge tre misure semplici del contrasto. Su I-SPY1 l'errore (Brier) non migliora: +0,0093 [−0,0022; +0,0225]. Niente habitat, niente mediazione. https://doi.org/10.21203/rs.3.rs-11896812/v1
- **Demirel e Coskun 2026**, *Rev Assoc Med Bras* (testo consultato): Duke, 299 pazienti. AUC sul test: clinico 0,700, combinato 0,723, differenza non significativa (p = 0,78). https://pubmed.ncbi.nlm.nih.gov/42987080/
- **Drukker et al. 2019**, *J Med Imaging* (abstract): 158 pazienti con linfonodi positivi; le feature del tumore prima della terapia sono in genere poco informative, quelle dei linfonodi di più. https://pubmed.ncbi.nlm.nih.gov/31592438/

**Miglioramento**
- **Shi et al. 2023**, *Radiology* (testo consultato; appendice e nota di correzione, PMID 37489997, non accessibili: non sappiamo se la correzione tocca questi numeri): **è lo studio positivo più vicino al nostro**. Indice di eterogeneità da sotto-regioni del tumore, prima della terapia; 335 pazienti di training e 1.254 di test, tra cui **I-SPY2 (384) e Duke (280)**. Su I-SPY2: solo indice AUC 0,75 [0,70-0,80]; clinico + radiomica 0,78, che sale a 0,83 [0,79-0,88] aggiungendo l'indice (nel testo principale nessun test sulla differenza). La pCR va con l'eterogeneità **bassa**, come in Zhu 2026. Differenze da noi: l'indice è un punteggio **addestrato sulla pCR** a partire da molte feature radiomiche, una sola fase del contrasto, nessuna analisi causale; il volume del tumore non risulta tra le variabili nel testo principale. https://pubmed.ncbi.nlm.nih.gov/37432083/
- **Huang et al. 2025**, *Radiology* (**solo abstract**): 1.448 donne, 9 centri. Punteggio di eterogeneità da zone del tumore raggruppate, unito alle variabili cliniche: AUC 0,82, 0,81 e 0,79 in tre gruppi esterni; il terzo (384) è lo stesso sottogruppo di I-SPY2 di Shi, secondo Fridman 2026. Più eterogeneità, meno pCR (OR 0,12 [0,03-0,43]). L'abstract non riporta il modello solo clinico, né se è considerato il volume. https://pubmed.ncbi.nlm.nih.gov/40232145/
- **Liu Z et al. 2019**, *Clin Cancer Res* (abstract): 586 pazienti, 4 ospedali, risonanza multiparametrica pre-trattamento; meglio del modello clinico in 2 coorti esterne su 3. https://pubmed.ncbi.nlm.nih.gov/30842125/
- **Zhu et al. 2026**: vedi "Habitat per la pCR".

**Rassegne**
- **Kessler et al. 2026**, *Eur J Radiol* (abstract): 35 studi, AUC media 0,813, ma l'86% ha troppo poche pazienti e la validazione esterna è rara. https://pubmed.ncbi.nlm.nih.gov/42541995/
- **Netti et al. 2025**, *Eur Radiol* (abstract): 42 studi, AUC media 0,77; scende a 0,70 quando gli scanner sono di marche diverse. https://pubmed.ncbi.nlm.nih.gov/39702630/

### Deep learning sullo stesso dataset
- **Fridman et al. 2026**, *Acad Radiol* (testo intero letto): Vision Transformer su BreastDCEDL, stessi split nostri. Sole immagini: AUC 0,72 [0,64-0,80] sul test; I-SPY2 0,78, I-SPY1 0,68, Duke 0,54. Con i dati clinici, su I-SPY2: 0,85, differenza +0,07 [−0,003; +0,149], p = 0,06. **Non riporta un modello solo clinico**, quindi non misura quanto le immagini aggiungano alla clinica. Il volume è la variabile più importante del modello. https://pubmed.ncbi.nlm.nih.gov/42833970/

### Radiomica per riconoscere il sottotipo
- **Cheng et al. 2025**, *Front Mol Biosci* (metodi, tabelle e limiti letti): 124 pazienti, 2 ospedali. Tumore diviso in crescita, plateau e wash-out (±10%); l'**entropia delle tre frazioni, calcolata come la nostra**, distingue poco i sottotipi (AUC 0,55-0,58). La radiomica della zona di wash-out va meglio (luminali 0,85, HER2 positivo 0,74, su 37 pazienti di test). Solo 11 tumori basal-like. https://pmc.ncbi.nlm.nih.gov/articles/PMC12313481/
- **Hue et al. 2025**, *Acta Inform Med* (abstract): 169 pazienti; AUC 0,84 per il triplo negativo, 0,79 per HER2, 0,64-0,66 per i luminali. Sostiene la freccia sottotipo → habitat del DAG. https://pmc.ncbi.nlm.nih.gov/articles/PMC12634091/

## Per il DAG
- **Sottotipo come confondente tra radiomica e pCR**: Demirel e Coskun 2026 lo discutono apertamente (il sottotipo è legato sia alla pCR sia all'aspetto in risonanza). È coerente con il nostro DAG: il sottotipo sta a monte, gli habitat in mezzo (mediatore). Il preprint annotato qui il 12/11/2026 senza riferimento non è stato ritrovato: non va citato, questo articolo lo sostituisce.
- **Sottotipo → volume**: Howlader 2014, *J Natl Cancer Inst* (PMID 24777111, tabella letta): tumori ≥ 5 cm nel 7,6% delle HR+/HER2−, 11,1% delle HR+/HER2+, 16,2% delle HR−/HER2+ e 13,7% delle triplo negative (percentuali calcolate da noi sui casi con dimensione nota). Choudhery 2022, *Acad Radiol* (PMID 33160859, testo consultato): 259 pazienti in terapia neoadiuvante, il volume in risonanza cambia tra i sottotipi (p = 0,008), ma lì le HER2+ hanno i tumori più **piccoli**. Il legame c'è; la direzione dipende da come sono selezionate le pazienti.
- **Coorte → pCR**: nessuna fonte specifica per I-SPY1 contro I-SPY2. Sostegno indiretto: negli Stati Uniti la pCR è salita dal 15,1% (2010) al 27,2% (2017) in 104.161 pazienti (Ma 2022, *Cancers*, PMID 35158802, abstract). Può dipendere da terapie e selezione: la freccia resta un'ipotesi prudente nostra.
- **Sottotipo → habitat**: Kim 2022, *Eur Radiol* (PMID 34345946, abstract): eterogeneità cinetica più alta in HER2 e triplo negativo (248 pazienti). Nei nostri dati il legame è molto più debole, e anche in Cheng 2025 (PMID 40756942) l'entropia distingue poco i sottotipi.

## Riferimenti da recuperare

Ogni scelta di metodo presa finora che ha bisogno di una fonte nella tesi. I riferimenti proposti senza PMID e senza la scritta "verificato" vengono **dalla memoria**: prima di citarli, controlla autori, anno e rivista su PubMed o Google Scholar.

| Fase | Scelta da giustificare | Riferimento proposto (da verificare) |
|---|---|---|
| 0-1 | Dati I-SPY1 su TCIA e trial ACRIN 6657 | Hylton et al. 2012 (già letto); Hylton et al. 2016, *Radiology* (PMID 26624971, FTV e sopravvivenza libera da recidiva, I-SPY 1); Clark et al. 2013, *J Digit Imaging* (TCIA, PMID 23884657, verificato che esista) |
| 2 | Soglia PE ≥ 70% per i voxel validi (FTV) | Hylton et al. 2012 (già letto) |
| 2-3 | Tolleranza ±5% per wash-out, plateau e crescita continua | **El Khouli 2009**, *AJR* (PMID 19770298, PMC3034220, testo consultato): 96 pazienti, plateau tra −5% e +5%, soglia scelta tra più valori perché dà l'AUC più alta. **Non è identica alla nostra**: loro calcolano la differenza rispetto alla pre, noi rispetto alla early. Altri usano ±10% rispetto alla early (Leong 2015, PMC4851553; Partridge 2014, PMC4166542). La soglia serve solo per i nomi degli habitat e le frazioni descrittive, non entra nel clustering, ma **i nomi ne dipendono** (vedi roadmap, Fase 3) |
| 2 | Forme della curva (tipo I, II, III) | Kuhl et al. 1999 (già letto) |
| 3 | Concetto di "habitat" tumorali | Gatenby, Grove e Gillies 2013, *Radiology* (PMID 24062559, abstract letto): regioni distinte dentro il tumore, chiamate "habitats"; Napel et al. 2018, *Cancer* (PMID 30383900, parte sugli habitat letta) |
| 3 | Habitat DCE-MRI per la pCR, clustering dei voxel tra pazienti | Wu et al. 2016, *J Magn Reson Imaging* (partizione intratumorale della DCE-MRI per la risposta alla NAC); Wu et al. 2018 (già in elenco); i due studi sugli habitat per la pCR già in elenco |
| 3 | K-means e inizializzazione k-means++ | Lloyd 1982 o MacQueen 1967; Arthur e Vassilvitskii 2007. Per l'uso negli habitat: Li 2024, *Cancer Imaging* (PMID 39148139, rassegna, parti sul metodo lette), che porta il K-means come esempio tipico. **Non** c'è una fonte per "il più usato": si scrive "molto usato" |
| 3 | GMM e BIC | Schwarz 1978 (BIC) |
| 3 | Silhouette | Rousseeuw 1987, *J Comput Appl Math* |
| 3 | ARI | Hubert e Arabie 1985, *J Classification* |
| 3 | Scelta di k tramite la stabilità su sotto-campioni | Lange et al. 2004, *Neural Comput* (PMID 15130251); Ben-Hur et al. 2002, *Pac Symp Biocomput* (PMID 11928511). Abstract letti: sostengono il metodo, **non** la soglia 0,8, che è nostra |
| 3 | scikit-learn | Pedregosa et al. 2011, *JMLR* |
| 3-5 | Adattare tutto solo sul training (data leakage) | Kapoor e Narayanan 2023, *Patterns* (PMID 37720327) |
| 6 | Sottotipo come possibile confondente tra radiomica e pCR | Demirel e Coskun 2026, *Rev Assoc Med Bras* (PMID 42987080), testo consultato |
| 6 | Una fonte per ogni freccia del DAG (`src/dag.py`) | Sottotipo → volume, sottotipo → habitat e coorte → pCR: vedi "Per il DAG". Volume → pCR: Goorts 2017, *Breast Cancer Res Treat* (PMID 28205044). Età → sottotipo e volume: Kim 2021 (PMID 33604714). Età → pCR: Loibl 2015 (PMID 26109347). Coorte → habitat: Saha 2017 (PMID 30319179). **Deboli**: volume → habitat (Zhang 2022, PMID 34339256), età → habitat (Gundogdu 2026, PMID 42257534), coorte → pCR |
| 6 | E-value per la sensibilità al confondimento non misurato | VanderWeele e Ding 2017, *Ann Intern Med* (PMID 28693043); per la mediazione Smith e VanderWeele 2019, *Epidemiology* (PMID 31348008). Abstract letti |
| 6 | Mediazione con due mediatori in fila | VanderWeele 2016, *Annu Rev Public Health* (PMID 26653405, parti su ipotesi e più mediatori lette nel testo); VanderWeele e Vansteelandt 2014, *Epidemiol Methods* (PMID 25580377, parti sul metodo lette nel testo); Steen 2017, *Am J Epidemiol* (PMID 28472328, abstract). Come riportarla: AGReMA, Lee 2021, *JAMA* (PMID 34546296, abstract) |
| 6 | Effetti interventional | Vansteelandt e Daniel 2017, *Epidemiology* (PMID 27922534, parti sul metodo lette nel testo) |
| 6 | Differenze di probabilità medie dopo una logistica | Muller e MacLehose 2014, *Int J Epidemiol* (PMID 24603316). Abstract letto |
| 6 | Domanda causale non cambiata dopo i risultati (HARKing) | Kerr 1998, *Pers Soc Psychol Rev* (PMID 15647155). Abstract letto |
| 6 | Esposizioni che non si possono assegnare (sottotipo, entropia) | VanderWeele e Robinson 2014, *Epidemiology* (PMID 24887159); Hernán e Taubman 2008, *Int J Obes* (PMID 18695657). Abstract letti |
| 6 | Tre gruppi di sottotipo per la pCR | Esserman 2012, *J Clin Oncol* (PMID 22649152). Abstract letto |
| 6 | Tutta la coorte: stimare un effetto non è prevedere | van Diepen 2017, *Nephrol Dial Transplant* (PMID 28339854); Ramspek 2021, *Eur J Epidemiol* (PMID 34392488). Abstract letti; non parlano di split |
| 6 | DoWhy | Sharma e Kiciman 2020, arXiv 2011.04216 (titolo e autori controllati) |
| 4 | Entropia di Shannon delle frazioni degli habitat | Shannon 1948, *Bell System Technical Journal* |
| 4 | Regioni connesse a 26 vicini (convenzione nella radiomica) | van Griethuysen et al. 2017, *Cancer Res* (PMID 29092951) per pyradiomics; i 26 vicini in 3D sono nella **documentazione** del programma (zone GLSZM), non nell'articolo: citare tutte e due. https://pyradiomics.readthedocs.io/en/latest/features.html |
| 2 | Wash-out come segno di molti vasi | Esserman 1999, *Breast J* (PMID 11348250, abstract): 32 pazienti, wash-out rapido associato a una maggiore densità di vasi. Non parla di vasi "immaturi" |
| 5 | Regola dei 10 eventi per variabile | Peduzzi 1996, *J Clin Epidemiol* (PMID 8970487, abstract). Superata da criteri più recenti (van Smeden 2016, Riley 2020) |
| 4 | Adiacenza tra habitat (matrice di interazione spaziale) | Wu et al. 2018 (già in elenco) |
| 4 | Filtro delle feature correlate con \|r\| > 0,9 | Granzier 2021, *Cancers* (PMC8157878): Spearman \|r\| > 0,90, testo consultato |
| 5 | Coorte come variabile nei modelli | Wynants 2018, *Stat Methods Med Res* (PMID 27647815); Falconieri 2020, *Biom J* (PMID 31957077); Chyzhyk 2022, *GigaScience* (PMID 35277962). Abstract letti |
| 5 | Verosimiglianza per il valore aggiunto, DeLong solo sul test | Demler 2012, *Stat Med* (PMID 22415937); Seshan 2013, *Stat Med* (PMID 23034816); Collins 2016, *Stat Med* (PMID 26553135, almeno 100 eventi). Abstract letti |
| 5 | Logistica classica, ridge come sensibilità; numerosità | Van Calster 2020 (PMID 32401702) e Riley 2021 (PMID 33307188); Riley 2020, *BMJ* (PMID 32188600); van Smeden 2016 (PMID 27881078). Letti gli abstract, tranne Riley 2020 (criteri da una fonte secondaria): da aprire |
| 5 | Ottimismo del modello con il bootstrap | Steyerberg 2001, *J Clin Epidemiol* (PMID 11470385). Abstract letto |
| 5 | Frammentazione mancante riempita con le pazienti più simili | Troyanskaya 2001, *Bioinformatics* (PMID 11395428); Donders 2006, *J Clin Epidemiol* (PMID 16980149). Abstract letti |
| 5 | Logaritmo del volume | Scelta nostra, per la distribuzione molto asimmetrica. Usato allo stesso modo, sullo stesso dataset, da Tripathi 2026 (preprint). Contro la divisione in classi: Royston 2006, *Stat Med* (PMID 16217841), abstract letto |
| 5 | Sottotipi con il test di interazione | Brookes 2004, *J Clin Epidemiol* (PMID 15066682), abstract letto; Wang 2007, *N Engl J Med* (PMID 18032770), da leggere |
| 5 | Validazione tra coorti con habitat ristimati | Kapoor 2023, *Patterns* (PMID 37720327); Debray 2015, *J Clin Epidemiol* (PMID 25179855). Abstract letti |
| 5 | DeLong, indice di Youden, random forest come controllo, come riportare i risultati | DeLong 1988 (PMID 3203132); Youden 1950 (PMID 15405679, senza abstract); Christodoulou 2019 (PMID 30763612); TRIPOD+AI, Collins 2024 (PMID 38626948) |
| 5 | Validazione incrociata ripetuta e suoi intervalli | Krstajic 2014, *J Cheminform* (PMID 24678909); LeDell 2015, *Electron J Stat* (PMID 26279737); Bates 2024, *J Am Stat Assoc* (PMID 39308484, gli intervalli usuali sono troppo stretti). Abstract letti |
| 5 | Volume tenuto separato dalle feature di eterogeneità | Welch 2019, *Radiother Oncol* (PMID 30416044); Zhu 2026 (PMID 41965129). Abstract letti |
| — | Esclusione di pazienti per problemi di acquisizione (rapporto del fondo) | Nessuna fonte specifica: è una regola nostra, motivata dai dati (roadmap, Fase 2) |
