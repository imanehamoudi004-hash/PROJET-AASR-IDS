# AASR-IDS - Detection d'intrusions multi-classes par Machine Learning

Projet de Systeme de Detection d'Intrusions (IDS) applicatif, base sur un
echantillon de **CIC-IDS2017** (compatible **CSE-CIC-IDS2018**), avec une
demarche orientee securite : metriques adaptees au desequilibre, controle des
fuites de donnees, analyse des faux positifs et proposition de deploiement.

> **Etat actuel : etapes 1 a 7 livrees et testees.**
> - Etape 1 : acquisition, audit qualite, EDA, figures et rapport automatique.
> - Etape 2 : nettoyage, split train/val/test, pipeline de pretraitement,
>   gestion du desequilibre, artefacts d'inference.
> - Etape 3 : selection de variables (variance, correlation, information
>   mutuelle, importance Random Forest, ANOVA F, ablation) et artefacts.
> - Etapes 4-5 : comparaison de trois modeles, choix sur validation, evaluation
>   orientee securite sur le test (F1 macro, PR-AUC, FPR, seuil, latence).
>   **Reserve methodologique** : le seuil 0,12 est calibre par `fpr_maximal`
>   sur la table de seuils de test et non sur la validation ; revalidation
>   requise avant exploitation (voir `reports/rapport_ids_asr.pdf`, §5.1 et §7.3).
> - Etape 6 : analyse FP/FN, explicabilite SHAP et audit anti-fuite
>   (`leakage.status = "blocked"` : experience de fuite controlee non rejouee).
> - Etape 7 : inference sur flux, alertes CEF/Syslog vers SIEM, figure
>   d'architecture, interface graphique et rapport de deploiement.
>
> **Rapport principal** : `reports/rapport_ids_asr.tex` / `.pdf` (27 pages,
> plan 1--8 + Annexes A/B), synchronise vers
> `C:\Users\hp\Desktop\REMISE PROJET AASR\RAPPORT PROJET AASR.pdf`.

---

## 1. Demarrage rapide

### Prerequis

- Python 3.10+ (le projet a ete valide avec Python 3.12)
- ~2 Go d'espace disque pour les artefacts et figures
- [uv](https://docs.astral.sh/uv/) (recommande) ou pip/venv

### Installation

```powershell
cd "C:\projet AASR"
uv venv .venv --python 3.12
uv pip install -e ".[dev]"
uv pip install -e ".[packaging]"   # optionnel : construction du .exe
```

Sous Linux/macOS :

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Option hors perimetre : generateur synthetique (non utilise pour les resultats)

Le code conserve un generateur synthetique de secours (`--data synthetic`,
marque `SYNTHETIC_DEMO`) pour tester le schema sans donnees reelles.
**Aucun resultat de ce projet n'en provient** : tous les chiffres livrees
sont calcules sur l'echantillon reel `CIC_IDS`.

```powershell
.venv\Scripts\python.exe scripts\run_all.py --data synthetic
```

Cela produit :

```
reports/eda/eda_report.md              # rapport EDA complet
reports/eda/feature_selection_report.md # rapport de selection de variables
reports/models/model_report.md         # comparaison + metriques par famille
reports/models/error_analysis.md       # faux positifs / faux negatifs (etape 6)
reports/models/anti_leakage_audit.json # audit anti-fuite (scripts/audit_antileak.py)
reports/models/explain_summary.json    # resume de l'etape 6 (genere par explain)
reports/deployment/deployment_report.md # demo d'inference + alertes CEF
reports/deployment/cicids_alerts.cef   # alertes pretes pour un SIEM
reports/figures/*.png                  # figures pretes pour le rapport
reports/tables/*.csv                   # tableaux, nettoyage, selection, modeles
data/processed/train|val|test.parquet  # splits transformes
artifacts/preprocessor.joblib          # pipeline ajuste sur le train
artifacts/label_mapping.json           # classes et encodage
artifacts/selected_features.json       # variables retenues (etape 3)
artifacts/model.joblib                 # meilleur modele (etapes 4-5)
artifacts/best_params.json             # hyperparametres et metadonnees
```

> Les etapes 4-7 sont des commandes distinctes : `run_all.py` ne couvre que les
> etapes 1-2. Voir les commandes ci-dessous.

> **Origine des resultats** : tous les resultats et rapports du projet sont
> produits exclusivement sur les CSV reels CIC-IDS2017
> (`dataset_origin: CIC_IDS`) ; l'origine est systematiquement verifiee dans les
> artefacts et les rapports (`scripts/audit_antileak.py`).

### Avec le vrai dataset (CIC-IDS2017)

La source officielle <https://www.unb.ca/cic/datasets/ids-2017.html> renvoie vers
`https://cicresearch.ca/CICDataset/CIC-IDS-2017/`, qui exige un formulaire
d'enregistrement (nom, email, organisation, poste, pays). Le telechargement
automatique a donc ete effectue depuis un miroir public verifiable de
`MachineLearningCSV.zip` (Hugging Face `bencorn/CICIDS2017`, LFS SHA-256
publie `c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928`,
taille 235 102 953 octets), et les 8 CSV extraits ont ete corrobores octet par
octet avec les SHA-256 publies par un second miroir (`c01dsnap/CIC-IDS2017`).

Les fichiers sont places hors Git/GitHub dans `data/raw_external/` (exclus par
`.gitignore` : `data/raw_external/`, `*.csv`, `*.zip`, `*.parquet`) :

```
data/raw_external/
├── MachineLearningCSV.zip                       # archive officielle, SHA-256 verifie
└── cicids2017/                                  # 8 CSV (2 830 743 lignes au total)
    ├── Monday-WorkingHours.pcap_ISCX.csv
    ├── Tuesday-WorkingHours.pcap_ISCX.csv
    ├── Wednesday-workingHours.pcap_ISCX.csv
    ├── Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
    ├── Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
    ├── Friday-WorkingHours-Morning.pcap_ISCX.csv
    ├── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
    └── Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
```

`configs/config.yaml` pointe `data.raw_dir` vers `data/raw_external/cicids2017`.
La lecture se fait par chunks avec echantillonnage stratifie
(`max_rows_per_file: 80000`, `sample_rows: 400000`) pour rester compatible avec
une machine de 8 Go de RAM. Les SHA-256 des 8 CSV sont consignes dans
`data/samples/cicids_sample.meta.json`.

Lancer :

```powershell
.venv\Scripts\python.exe scripts\run_all.py --data real
```

Pour un premier essai rapide sur une machine modeste :

```powershell
.venv\Scripts\python.exe scripts\run_all.py --data real --max-rows-per-file 100000
```

Le cache Parquet est invalide automatiquement si les fichiers changent.
Forcer une reconstruction : `--force-raw --force-clean`.

### CLI

```powershell
.venv\Scripts\ids-aasr.exe eda --data real
.venv\Scripts\ids-aasr.exe preprocess --data real
.venv\Scripts\ids-aasr.exe select --data real
.venv\Scripts\ids-aasr.exe models --data real
.venv\Scripts\ids-aasr.exe explain --data real
.venv\Scripts\ids-aasr.exe score --input data\samples\cicids_sample.csv --limit 200
.venv\Scripts\ids-aasr.exe deploy --rows 2000
.venv\Scripts\ids-aasr.exe gui
.venv\Scripts\ids-aasr.exe all --data real
.venv\Scripts\ids-aasr.exe info
```

### Notebooks

```powershell
.venv\Scripts\python.exe -m jupyter lab
```

- `notebooks/01_eda.ipynb` : exploration pas a pas, commentaires a reporter.
- `notebooks/02_preprocessing.ipynb` : split, normalisation, desequilibre.
- `notebooks/03_feature_selection.ipynb` : scores, courbe, ablation.
- `notebooks/04_models.ipynb` : comparaison, metriques par famille, seuil, latence.
- `notebooks/05_explainability.ipynb` : erreurs FP/FN, SHAP, audit anti-fuite.

### Interface graphique de test

Une interface Tkinter permet de tester le projet sans ligne de commande :
analyse d'un CSV de flux, verification des artefacts, demonstration et (depuis
les sources) execution des etapes du pipeline. Elle affiche un bandeau
DPI-aware, une severite d'affichage deterministe (Critique >= 0,99 / Elevee >=
0,90 / Moyenne), `N/A (masque)` pour les IP absentes, ainsi qu'une legende et
des info-bulles rappelant que les identifiants sont exclus de l'entree du
modele (anti-fuite).

```powershell
.venv\Scripts\python.exe scripts\run_gui.py
# ou
.venv\Scripts\ids-aasr.exe gui
```

### Executable autonome (.exe)

Un unique fichier `dist/AASR-IDS.exe` embarque la configuration, les artefacts
du modele et l'echantillon de demonstration. Il ouvre l'interface et ecrit ses
exports dans un dossier `reports/` cree a cote de lui.

```powershell
uv pip install -e ".[packaging]"          # PyInstaller
.venv\Scripts\python.exe scripts\build_exe.py
```

Verification du bundle (sans interface ni Python installe) :

```powershell
dist\AASR-IDS.exe --selftest   # ecrit exe_selftest.json a cote de l'executable
```

> Le bundle embarque un *runtime hook* PyInstaller
> (`scripts/pyi_rth_preload_runtimes.py`) qui precharge scikit-learn — et donc
> ses runtimes natifs `sklearn/.libs/vcomp140.dll` et `msvcp140.dll` — **avant**
> LightGBM. Sans cela, `lib_lightgbm.dll` lierait son OpenMP a
> `_MEIPASS/VCOMP140.DLL` puis scikit-learn chargerait sa propre copie : deux
> runtimes OpenMP coexisteraient et la prediction planterait (violation
> d'acces). Ce point n'affecte pas l'execution depuis les sources.

### Verification statique

```powershell
.venv\Scripts\python.exe -m ruff check src scripts
```

> Aucune suite de tests automates n'est presente dans le livrable :
> `pytest -q` retourne `no tests ran`. Les 59 tests unitaires ont ete archives
> (voir `aasr_tests_backup_*.zip` a la racine du profil utilisateur) puis
> retires du projet a la demande. La verification repose sur `ruff`, les imports
> et le test de fumee `dist\AASR-IDS.exe --selftest`.

---

## 2. Ce que fait le pipeline (etapes 1-6)

```
data/raw_external/cicids2017/*.csv
      │  lecture robuste (encodage), normalisation des colonnes,
      │  ajout source_file / capture_day, echantillonnage stratifie
      │  (80 000 lignes/fichier, plafond 400 000)
      ▼
data/interim/raw_combined_*.parquet
      │  nettoyage trace :
      │   - suppression IP / ports source / timestamps / Flow ID
      │   - libelles -> 8 familles (6 modelees ; Infiltration 6 et Heartbleed 1 exclues)
      │   - inf -> NaN
      │   - colonnes dupliquees et constantes
      │   - doublons exacts + doublons a labels contradictoires
      │   - classes rares (< 30)
      ▼
data/interim/cleaned.parquet  +  reports/tables/cleaning_report.json
      │  split stratifie 70/10/20 + purge inter-splits
      ▼
train / validation / test
      │  SimpleImputer(mediane) -> log1p signe -> RobustScaler(5-95)
      │  (ajuste sur le train uniquement)
      ▼
data/processed/*.parquet + artifacts/*.joblib/json
      │  selection ajustee sur le train uniquement :
      │   - variance nulle, correlation de Spearman > 0.98
      │   - information mutuelle + importance Random Forest + ANOVA F
      │   - courbe F1 macro vs nombre de variables (CV train)
      │   - ablation Destination Port / Init_Win_bytes_*
      ▼
artifacts/selected_features.json + reports/eda/feature_selection_report.md
      │  etapes 4-5 :
      │   - RandomizedSearchCV sur le train (3 folds stratifies, 3 tirages)
      │   - reentrainement, comparaison sur la validation
      │   - evaluation finale unique sur le test : F1 macro, PR-AUC, FPR, latence
      │   - seuil 0,12 issu de fpr_maximal sur la table de seuils de test
      │     (a revalider hors test ; cf. rapport §5.1 et §7.3)
      ▼
artifacts/model.joblib + reports/models/model_report.md + figures 09-12
      │  etape 6 :
      │   - aggregation FP / FN / confusions attaque-attaque (argmax)
      │   - SHAP global, par famille et local sur les cas d'erreur
      │   - audit anti-fuite (scripts/audit_antileak.py)
      │   - experience de fuite controlee : leakage.status = "blocked"
      ▼
reports/models/{error_analysis.md,explain_summary.json,anti_leakage_audit.json} + figures 13-15
```

### Choix methodologiques importants

| Risque | Traitement | Pourquoi |
|---|---|---|
| Doublons train/test | Deduplication **avant** le split, puis purge inter-splits | Cause n°1 des scores proches de 100 % sur CIC-IDS |
| Labels contradictoires | Suppression de tout groupe de features identiques avec familles differentes | Frontiere non identifiable, label noise |
| Fuite par IP/timestamp | Colonnes exclues de X, conservees seulement comme metadonnees de groupe | Elles identifient la machine/le scenario, pas l'attaque |
| Fuite de normalisation | Imputer/scaler ajustes sur le train seul | Le test ne doit jamais influencer les parametres |
| Desequilibre | Metriques par classe, `imbalance.strategy: "class_weight"` (ratio 603,78) ; SMOTE disponible mais non utilise sur ce run | L'accuracy est trompeuse ; SMOTE sur le test = fuite |
| Decoupage | Split stratifie 70/10/20 + purge inter-splits (option `group` non rejouee sur ce run) | 0 chevauchement exact de features entre train/val/test |
| Classes rares | Seuil `min_class_count` (30 par defaut), politique `drop` | Infiltration (6 flux) et Heartbleed (1 flux) exclues : effectif insuffisant |
| Optimisme de la selection du modele | Hyperparametres par CV train (3 folds), modele choisi sur validation ; **reserve** : seuil 0,12 calibre sur la table de seuils de test (`choose_operating_point`), a revalider hors test | Eviter que le test participe au choix des hyperparametres ; documenter explicitement le biais du seuil |
| Accuracy trompeuse | F1 macro, PR-AUC par classe, FPR/FNR, alertes par million de flux | Le F1 weighted reste domine par la classe `Normal` |
| Fuite par metadonnees | Identifiants exclus de X ; audit `scripts/audit_antileak.py` ; `leakage.status = "blocked"` | 0 colonne interdite, 0 chevauchement ; experience controlee non rejouee faute d'identifiants dans le cache brut |
| Variables sensibles | Ablation `Destination Port` / `Init_Win_bytes_*` a l'etape 3 et dans l'etape 6 | Distinguer signal reseau legitime et artefact de banc d'essai |
| Explicabilite | SHAP global, par famille et local sur les FP/FN | Justifier une alerte, pas seulement la produire |

### Interpretations a garder en tete

- Une **AUC mono-variable elevee** n'est pas forcement une fuite : l'EDA relev
  **1 couple (famille, variable)** avec |AUC| >= 0,98 (`Brute Force` /
  `Destination Port`, AUC direction `low` 0,003271). C'est un signal a
  investiguer, pas une conclusion ; le protocole d'evaluation utilise un seuil
  et l'ablation des variables sensibles.
- Le **split stratifie** mesure la performance sur des flux du meme scenario
  (0 chevauchement exact apres purge). La variante `split.strategy=group` par
  jour de capture est disponible dans la config mais **n'a pas ete rejouee sur
  ce run** : la generalisation inter-jours n'est donc pas mesuree ici.
- `Destination Port` est conservee (feature legitime) mais surveillee : elle peut
  porter une partie de l'artefact de banc d'essai. L'ablation (CV train, 30 000
  lignes, `reports/eda/feature_selection_report.md`) donne F1 macro
  `ranked_selected` 0,9324 (32 variables), `selected_no_destination_port`
  0,9255 (31), `selected_no_init_windows` 0,9054 (30) et
  `selected_no_sensitive` 0,7793 (29).

---

## 3. Structure du projet

```
configs/config.yaml            # parametres uniques du projet
data/raw_external/cicids2017/  # 8 CSV CIC reels (EXCLUS du livrable)
data/interim/                  # Parquet brut concatene + nettoye
data/processed/                # splits train/val/test transformes
artifacts/                     # preprocesseur, mapping, metadonnees
src/ids/
├── config.py                  # configuration + chemins
├── labels.py                  # mapping CIC-IDS2017/2018 -> familles
├── data/acquire.py            # detection CSV + generateur synthetique
├── data/load.py               # lecture multi-fichiers + cache
├── data/clean.py              # nettoyage trace + rapport qualite
├── eda/report.py              # figures, tableaux, rapport EDA
├── features/split.py          # split stratifie/groupe + purge
├── features/preprocess.py     # imputer -> log1p -> scaler
├── features/selection.py      # variance, correlation, MI, RF, ablation
├── models/imbalance.py        # class weights (utilise), SMOTE/undersampling (disponibles)
├── models/train.py            # etape 4 : CV, RandomizedSearchCV, modeles sauvegardes
├── models/evaluate.py         # etape 5 : metriques, seuils, latence, figures
├── explain/errors.py          # etape 6 : FP/FN, cas, figure 13
├── explain/shap_explain.py    # etape 6 : SHAP global, par classe, local
├── explain/leakage.py         # etape 6 : experience de fuite controlee (bloquee sur ce run)
├── deploy/inference.py        # etape 7 : FlowScorer (preprocesseur + modele + seuil)
├── deploy/alerts.py           # etape 7 : CEF + Syslog RFC 5424
├── deploy/service.py          # etape 7 : CSV -> predictions + alertes
├── deploy/demo.py             # etape 7 : demonstration + rapport
├── deploy/architecture.py     # etape 7 : figure F17
├── gui/__init__.py            # interface graphique (import paresseux)
├── gui/resources.py           # chemins ressources/sorties, artefacts
├── gui/app.py                 # fenetre Tkinter (4 onglets)
├── pipeline.py                # orchestration etapes 1-6
└── cli.py                     # commande `ids-aasr` (dont `gui`)
scripts/                       # run_eda, run_preprocess, run_selection, run_models,
                               #   run_explain, run_inference, run_deployment_demo,
                               #   run_gui, gui_main (entree PyInstaller), build_exe, run_all
notebooks/                     # 01_eda, 02_preprocessing, 03_feature_selection, 04_models, 05_explainability
reports/                       # figures, tableaux, rapports generes
docs/                          # plan du rapport, plan de soutenance, structure
build/                         # sorties PyInstaller (spec, log, fichiers temporaires)
dist/AASR-IDS.exe              # executable autonome de l'interface
```

---

## 4. Feuille de route (etapes 3 a 7)

### Etape 3 - Selection de variables (livree)

- Suppression quasi-constante (`VarianceThreshold`), correlation de Spearman > 0.98.
- Comparaison de 3 methodes : importance Random Forest, information mutuelle,
  `SelectKBest` (ANOVA F), agregees en un score composite de rangs.
- **Evaluation par ablation** : modele complet vs modele reduit, avec et sans
  variables suspectes (Destination Port, fenetres TCP initiales).
- Sortie : `artifacts/selected_features.json`, `reports/tables/feature_selection_*.csv`,
  `reports/figures/07_feature_selection.png`, `reports/eda/feature_selection_report.md`.
- Commande : `ids-aasr select --data real` (ou `scripts\run_selection.py`).
- Regle de choix : plus petit nombre de variables a moins de 0.005 F1 macro du
  meilleur point mesure par validation croisee sur le train.

### Etape 4 - Comparaison d'algorithmes (livree)

- Random Forest, LightGBM, Regression logistique ; validation croisee
  **3 folds stratifies** (`cv_folds: 3` ; `StratifiedGroupKFold` disponible via
  `split.strategy=group`, non rejoue sur ce run).
- Recherche d'hyperparametres limitee (`RandomizedSearchCV`, `search_iter: 3`
  tirages par modele sur 59 997 lignes) puis reentrainement sur tout le train
  (265 559 lignes) ; temps de recherche et de refit journalises.
- Modele retenu sur le F1 macro de validation ; le test n'est jamais lu a ce stade.
- Sortie : `reports/tables/model_training.csv`, `model_cv_results.csv`,
  `artifacts/best_params.json`, `artifacts/model.joblib` et un modele par
  algorithme dans `artifacts/models/`.
- Commande : `ids-aasr models --data real` (ou `scripts\run_models.py`).

**Resultats reels (CIC-IDS2017 echantillonne, test 75 875 flux, origine `CIC_IDS`)** :
LightGBM F1 macro 0,9717 / PR-AUC macro 0,9891 ; Random Forest 0,9735 / 0,9850 ;
regression logistique 0,6822 / 0,7521.

### Etape 5 - Evaluation orientee securite (livree)

- Precision, rappel, F1 macro et weighted, **PR-AUC par classe**, matrice de
  confusion, courbes precision-rappel.
- **FPR global et par famille**, FNR, taux d'alertes par million de flux.
- **Temps d'inference** par flux et debit (flux/s), modele seul puis chaine
  preprocesseur + modele.
- Choix du seuil selon le cout metier (`evaluation.target_fpr`, par defaut
  0,001) via `choose_operating_point` sur `threshold_analysis_<modele>.csv`
  (table calculee sur les probabilites du **test** : revalidation hors test
  necessaire, cf. rapport §5.1 et §7.3). Seuil obtenu : **0,12**. Au point de
  fonctionnement :
  TP 13 787 / FP 61 / FN 19 / TN 62 008, FPR 0,000983, rappel 0,998624,
  precision 0,995595, **982,78 alertes par million**. Les metriques globales
  (argmax) rapportent rappel binaire 0,9982, FPR binaire 0,000918 et
  918,33 alertes par million.
- Sortie : `reports/tables/model_comparison.csv`,
  `per_class_metrics_<modele>.csv`, `threshold_analysis_<modele>.csv`,
  `data/processed/test_predictions.parquet`, figures 09-12 et
  `reports/models/model_report.md`.

### Etape 6 - Analyse critique et explicabilite (livree)

- SHAP (TreeSHAP) sur le modele retenu : importances globales, par famille et
  locales sur les cas FP/FN.
- Analyse des faux positifs et faux negatifs : familles confondues, confiance,
  variables brutes, causes probables (chiffrement, scan lent, trafic legitime
  ressemblant).
- Audit anti-fuite (`scripts\audit_antileak.py`) : origine `CIC_IDS`,
  0 chevauchement exact inter-splits, 0 colonne interdite, aucune alerte de
  score parfait.
- Experience de fuite controlee : ajout de `Source IP`, `Destination IP`,
  `Source Port`, `Timestamp` et derivees, isolement IP/port vs temps, controle
  positif oracle, puis ablation des variables sensibles. **Non rejouee sur ce
  run** : le cache brut nettoye ne conserve aucune colonne d'identifiant
  (exclusion anti-fuite) ; l'echec est documente dans
  `reports/models/explain_summary.json` (`leakage.status = "blocked"`), sans
  report d'anciens chiffres synthetiques.
- Commandes : `ids-aasr explain --data real` (ou `scripts\run_explain.py`).
- Sorties : `reports/models/error_analysis.md`, `shap_summary.json`,
  `explain_summary.json`, `anti_leakage_audit.json`,
  `reports/tables/error_*.csv`, `shap_*.csv`, figures 13-15.

**Resultats reels (CIC-IDS2017 echantillonne, test 75 875 flux, origine `CIC_IDS`)** :
en classification multi-classes (argmax) 57 FP (0,0918 % des normaux), 25 FN
(0,1811 % des attaques), 6 confusions attaque -> autre attaque ; au seuil
d'alerte 0,12 (binaire `P(attaque) >= 0,12`) 61 FP et 19 FN (cf. section 5).
SHAP sur 1 998 flux / 32 variables / 6 classes (top :
`Init_Win_bytes_forward` 0,8993, `Destination Port` 0,8976,
`Init_Win_bytes_backward` 0,3694).

### Etape 7 - Deploiement (livree)

- IDS passif via SPAN/mirroring sur commutateur, capture -> CICFlowMeter ->
  inference -> alertes Syslog/CEF vers SIEM.
- `FlowScorer` : chargement du modele, du preprocesseur et du seuil ; validation
  stricte des 61 variables d'entree ; selection des 32 variables du modele apres
  pretraitement ; sortie `predicted_family`, `attack_probability`, `is_alert`,
  `alert_family` et probabilites par classe.
- Alertes **CEF** et **Syslog RFC 5424** (UDP/TCP), severite par famille et
  probabilite, champs de contexte IP/ports/horodatage.
- Demonstration reproductible sur un echantillon du test, figure d'architecture
  F17, rapport de deploiement et KPIs (FPR, rappel, latence, alertes/million).
- Commandes : `ids-aasr deploy --rows 2000` et
  `ids-aasr score --input <csv> [--send-syslog]`.
- Sorties : `reports/deployment/deployment_report.md`, `alerts_sample.cef`,
  `cicids_alerts.cef`, `predictions_sample.csv`,
  `reports/figures/17_deployment_architecture.png`.

**Resultats reels (CIC-IDS2017 echantillonne, test 75 875 flux, seuil 0,12, origine `CIC_IDS`)** :
accuracy 0,9988 ; F1 macro 0,9717 ; F1 pondere 0,9989 ; PR-AUC macro 0,9891 ;
FPR binaire 0,000918 (argmax) ; rappel binaire 0,9982 ; au point de fonctionnement
(seuil 0,12) : 61 FP / 19 FN / 13 787 TP / 62 008 TN, FPR 0,000983,
982,78 alertes par million. Echantillon 80 000 lignes/fichier, 400 000 total
(chunks stratifies) — pas les 2 830 743 lignes completes. Latences mesurees :
scoring modele 0,221 ms/flux (~4 525 flux/s), bout-en-bout test 0,228 ms/flux,
demonstration de deploiement (75 875 flux) 0,049 ms/flux (~20 598 flux/s),
inference CLI sur `cicids_sample.csv` (200 flux) 0,978 ms/flux (1 022,91 flux/s,
`reports/deployment/inference_summary.json`), `--selftest` de l'exe **0,219 ms/flux**
(`dist/exe_selftest.json`). Ces chiffres valident la chaine d'inference, pas la
performance en production.

**Passage en production** : commencer en mode miroir/passif, mesurer le FPR reel,
qualifier les faux positifs, puis n'activer le blocage que sur des familles et
des seuils valides. Le modele, le preprocesseur et le seuil se versionnent
ensemble ; sans supervision de derive, un modele fige se degrade silencieusement.

---

## 5. Donnees et references

- CIC-IDS2017 : <https://www.unb.ca/cic/datasets/ids-2017.html>
- CSE-CIC-IDS2018 : <https://www.unb.ca/cic/datasets/ids-2018.html>
- CICFlowMeter : <https://github.com/CanadianInstituteForCybersecurity/CICFlowMeter>
- Article de reference : Sharafaldin, Lashkari, Ghorbani, *Toward Generating a
  New Intrusion Detection Dataset and Intrusion Traffic Characterization*, 2018.

Le dataset CIC-IDS2017 est distribue pour la recherche. Verifier les conditions
d'utilisation avant toute rediffusion.

---

## 6. Depannage

| Probleme | Solution |
|---|---|
| `Python introuvable` sous Windows | Utiliser `uv` (installe Python) puis `.venv\Scripts\python.exe` |
| Memoire insuffisante | `--max-rows-per-file 50000` ou `--sample-rows 200000` |
| `UnicodeDecodeError` | Le chargeur essaie deja UTF-8 puis Latin-1 ; verifier le fichier |
| Cache obsolete | `--force-raw --force-clean` |
| Figures vides / accents | Matplotlib utilise DejaVu Sans ; verifier la locale UTF-8 |
| Experience de fuite controlee `blocked` | Attendu : les identifiants sont exclus du cache brut nettoye ; lire `reports/models/explain_summary.json` (`leakage.status = "blocked"`) |
| `pytest -q` -> `no tests ran` | Aucune suite de tests dans le livrable ; utiliser `ruff`, les imports et `dist\AASR-IDS.exe --selftest` |

---

## 7. Livrables de remise et rapport

Le rapport principal (`reports/rapport_ids_asr.tex` / `.pdf`, 27 pages) suit le
plan 1--8 + Annexes A/B : 1. Introduction generale ; 2. Fondements et donnees
utilisees ; 3. Methodologie et pretraitement ; 4. Selection des variables et
modelisation ; 5. Evaluation experimentale ; 6. Deploiement et demonstration de
l'executable AASR-IDS ; 7. Discussion et limites ; 8. Conclusion generale ;
Annexe A (Reproductibilite et structure) ; Annexe B (Indicateurs et formules).
Les versions markdown harmonisees sont `reports/rapport_academique.md` et
`reports/rapport_technique.md` ; le support de soutenance est
`docs/soutenance_plan.md`.

Dossier de remise `C:\Users\hp\Desktop\REMISE PROJET AASR\` (5 fichiers verifies
octets-a-octets, taille / SHA-256) :

| Fichier | Taille (o) | SHA-256 |
|---|---:|---|
| `AASR-IDS.exe` | 130 745 645 | `8ea1a048ee584145835d1eb17ff4b5b298a2cf5b4cccbd7e03c73571240c6868` |
| `RAPPORT PROJET AASR.pdf` | 1 140 613 | `---` (auto-reference : comparaison octets-a-octets avec `reports/rapport_ids_asr.pdf`) |
| `cicids_sample.csv` | 72 971 | `406edd9bd6d4ebb9aafc523348fe0aadaa6e2e078881b965208e4b6be3aaeded` |
| `cicids_sample.meta.json` | 5 927 | `5cea4f8d81a922b3ced92245b3c6951781935c8fc156b339bdde8f23f7f0cccb` |
| `cicids_alerts.cef` | 13 490 | `71c7b0cd769e74f5cb80d2d9babfa0cd359a7bb8af7c0633cb947ef4db4536ea` |

---

## 8. Licence et usage

Code fourni a des fins pedagogiques et de recherche. Les resultats doivent etre
reproductibles : conserver `configs/config.yaml`, la graine aleatoire et les
metadonnees de `data/processed/prepare_metadata.json`.
