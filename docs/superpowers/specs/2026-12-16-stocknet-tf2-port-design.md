# Portage moderne de StockNet (TF2) + présentation explicative

## Contexte et objectif

Le dépôt [stocknet-code](https://github.com/yumoxu/stocknet-code.git) contient le
code du papier ACL 2018 *Stock Movement Prediction from Tweets and Historical
Prices* (Xu & Cohen) — **StockNet**. Il prédit la hausse/baisse d'une action à
partir de tweets et de prix historiques, via un modèle génératif combinant un
encodeur d'informations de marché, un décodeur de mouvement variationnel et une
attention temporelle auxiliaire.

Le code original tourne sur une stack obsolète (Python 2.7.11, TensorFlow 1.4.0,
Scipy 1.0.0, NLTK 3.2.5) qui ne fonctionne plus sur un environnement moderne sans
conteneur dédié à cette stack legacy. Les données (tweets + prix, embeddings
GloVe) ne sont pas incluses dans ce dépôt.

**Objectif de ce projet** : moderniser ce code pour qu'il tourne avec les outils
actuels (Python 3 + TensorFlow 2 / Keras), et produire un diaporama qui explique
le projet original et clarifie le but de cette modernisation.

## Buts

- Porter en TF2/Keras la variante principale du papier, *HedgeFundAnalyst*
  (`variant_type=hedge`) : encodeur d'informations de marché (MIE : mots → GRU →
  résumé des tweets du jour, combiné au prix du jour), décodeur de mouvement
  variationnel (VMD : chaîne d'états cachés stochastiques façon VAE sur 5 jours),
  attention temporelle auxiliaire (ATA : stabilise l'entraînement).
- Récupérer les données nécessaires : [stocknet-dataset](https://github.com/yumoxu/stocknet-dataset)
  (tweets + prix, 2014-2016, 88 actions) et les embeddings GloVe Twitter.
- Faire tourner le modèle porté de bout en bout sur un sous-ensemble réaliste
  des données (quelques actions et/ou peu d'époques) : entraînement puis
  prédiction, avec un pipeline de données moderne (`tf.data`), pour prouver que
  le pipeline fonctionne (la perte diminue, une prédiction est produite).
  L'entraînement complet à pleine échelle (88 actions, convergence) n'est pas
  requis dans cette itération ; il pourra être lancé ensuite si souhaité.
- Produire un diaporama **conceptuel**, indépendant de l'avancement de
  l'entraînement : il explique le problème (prédire un mouvement boursier à
  partir de texte + prix), l'architecture du papier original, et le but de la
  modernisation réalisée ici — sans dépendre de résultats chiffrés du portage.
  Il peut donc être préparé en parallèle du portage du code plutôt qu'après.

## Non-buts (pour cette itération)

- Porter les 3 variantes simplifiées du papier (`tech`, `fund`,
  `discriminative`) — reportées à plus tard, seulement si besoin une fois que
  le cœur (`hedge`) fonctionne.
- Reproduire au chiffre près les métriques publiées dans le papier (bonus
  bienvenu, pas un critère de réussite).
- Tuning poussé des hyperparamètres.

## Anti-buts

Ce qui ferait échouer le projet même si "ça tourne" :

- Un portage qui se contente d'envelopper l'API `tf.compat.v1` sans jamais
  utiliser les idiomes TF2 — ce ne serait pas une vraie modernisation.
- Un code qui ne tourne que sur la machine de dev à cause de chemins ou de
  dépendances codés en dur.

## Contraintes

- Stack cible : Python 3 (version stable actuelle) + TensorFlow 2 (Keras).
- Dossier de travail : `/home/devo/projects/blockchaine` — vide au départ,
  devient la racine de ce projet (dépôt git initialisé pour l'occasion).
- Données externes à récupérer : dépôt `stocknet-dataset` + embeddings GloVe
  Twitter (~1,4 Go zip, plusieurs Go une fois décompressés) — téléchargement à
  prévoir, aucun GPU garanti sur la machine.
- Le code doit fonctionner correctement sur CPU (entraînement potentiellement
  plus lent mais fonctionnel), et utiliser un GPU automatiquement s'il est
  disponible.

## Approches envisagées

**A. Portage fidèle complet (les 4 variantes d'un coup).** Rejetée : trop de
risque pris d'un seul coup, et la boucle d'entraînement variationnelle de TF1
(placeholders, annealing du terme KL, dropout variationnel) doit de toute façon
être réécrite pour TF2 — pas simplement traduite ligne à ligne.

**B. Cœur d'abord (`hedge`), extension ensuite — retenue.** Porter en priorité
le modèle principal (MIE + VMD + ATA) avec des idiomes TF2 propres (`tf.data`,
`Model` Keras en sous-classe avec `train_step` personnalisé, `GradientTape`),
le valider de bout en bout sur données réelles, puis n'ajouter les 3 variantes
simplifiées que si le besoin s'en fait sentir.

## Décisions déjà prises

- **Framework** : TensorFlow 2 / Keras (pas PyTorch).
- **Données** : à récupérer entièrement (ni dataset ni embeddings présents
  localement actuellement).
- **Diaporama** : format slides (pas un document écrit), produit comme
  artefact Claude (outil `claude-artifacts`, intent `slides`), en français.
- **Ampleur de l'entraînement** : validation partielle (sous-ensemble de
  données et/ou peu d'époques) pour prouver que le pipeline fonctionne de
  bout en bout ; pas d'entraînement complet à convergence exigé dans cette
  itération.
- **Contenu du diaporama** : conceptuel (problème, architecture, objectif de
  la modernisation), sans résultats chiffrés du portage — peut donc être
  préparé en parallèle du code plutôt qu'après.
- **Document de description écrit** : déjà livré séparément, en `.docx`
  (`Description_Projet_StockNet.docx`, à la racine du projet).

## Ce qui reste à la charge du bâtisseur (implémentation)

- Structure exacte des modules TF2 (ex. `data_pipeline.py`, `model.py`,
  `train.py`, `config.py`), à l'image de la structure originale (`DataPipe.py`,
  `Model.py`, `Executor.py`, `Main.py`, `config.yml`) mais idiomatique TF2.
- Choix précis des versions Python 3.x / TensorFlow 2.x à cibler (dernières
  versions stables compatibles entre elles, à vérifier au moment de
  l'implémentation).
- Gestion des dépendances : environnement virtuel (venv) + `requirements.txt`,
  dans `/home/devo/projects/blockchaine`.
- Stratégie de test (TDD) pendant l'implémentation : tests sur les formes de
  tenseurs et sur le calcul de la perte variationnelle (ELBO + terme KL + terme
  auxiliaire temporel), si possible avec des données synthétiques en attendant
  que les vraies données soient prêtes.
- Script(s) de récupération des données : clonage de `stocknet-dataset`,
  téléchargement + extraction des embeddings GloVe Twitter, rangés dans une
  structure cohérente (ex. `data/`, `res/`).
- Plan détaillé du diaporama (nombre de slides, contenu précis de chacune) —
  une proposition sera soumise avant génération.
