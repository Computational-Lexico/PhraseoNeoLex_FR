# Mode réel : préparation scientifique et pratique

## 1. Corpus d'étude / ressources lexicales
Ne pas concaténer le CSV tokenisé avec sa version non tokenisée : il s'agit vraisemblablement de deux représentations des mêmes articles, ce que merge_report.csv et l'audit doivent confirmer. La version tokenisée possède d'après l'en-tête fourni `author,title,date,content,url,date_parsed,url_norm,content_tok`. Le projet réutilise content et date_parsed/date; conserver content_tok pour comparaisons futures. Le domaine URL sert de proxy pour l'organe de presse; corriger manuellement les domaines/catégories ambigus. Contrôler année, volume, sources et déduplication. Si l'audit révèle des années/sources manquantes, corriger la collecte ou les fenêtres avant expérimentation.

## 2. Ressources
LGLex 3.4 (2011) : forme littérale explicite `complete` dans lexical-info, avec ID et classe. Ne pas additionner LG tables + LGLex + LGLex-Lefff comme sources indépendantes. Les entrées variables et non reconstruites sont documentées comme limites. RL-fr 3.2 : jointure nœuds/entrées/caractéristiques grammaticales; étiquettes sémantiques (IDs) et définitions si présentes. Le champ update_date n'est pas la date d'apparition. Pas d'inférence des fonctions lexicales ni reconstruction automatique de toutes les collocations. Les idiomes TXT et l'ontologie corporelle/animalière restent complémentaires; leur date doit être documentée séparément. catalog.csv conserve les IDs/sens par ressource; distinct_normalized_forms est le compte de formes, pas le nombre de lexies. Le champ attested_year est une borne d'attestation dans une édition vérifiée, pas la naissance de l'expression.

Si report.errors contient LGLex, vérifiez que les fichiers texte LGLex sont réellement présents et envoyez 2 entrées lexical-info (pas les tables entières). Pour RL-fr, envoyer l'en-tête réel de 01, 02, 06, éventuellement 10 et 13. Pour RDF, fournir les types/classes et propriétés réellement utilisées. Le code importera uniquement ce qu'il sait lire; aucun fallback par devinette sur les colonnes.

## 3. Gold Standard néologique — à construire à partir des articles réels
Un gold néologique demande des attestations humaines, datées, et des contre-exemples. Il ne faut pas prendre les étiquettes PARSEME (EMM ou non) comme labels néologiques. Les sorties demo/gold.csv sont artificielles et ne seront pas utilisées en mode réel.

### A. Pool à annoter (05A)
Choisir d'abord les fenêtres/configuration, puis conserver le même run 02/03 pour tout le protocole. Notebook 05 génère un dossier real_v4_annotation_DATE avec :
- queue.csv : plan d'échantillonnage par période, absence historique, présence de référence et fréquence documentaire. Probabilité d'inclusion enregistrée.
- annotator_A.csv / annotator_B.csv : mêmes identifiants, colonnes labels vides. Les annotateurs travaillent séparément; pas de scores de classement.
- evidence_contexts.csv : exemples datés, URL, source, texte, offsets, période.
- reference_suggestions_no_scores.csv : rapprochements lexicographiques rétrospectifs; ce ne sont ni des équivalences garanties, ni des attestations antérieures.
- adjudication.csv : vierge; à compléter après discussion.
- independent_passages.csv : passages échantillonnés indépendamment des candidats.
- independent_positive_types_TEMPLATE.csv : modèle vide d'annotation indépendante.

### B. Règles d'annotation
L'unité est le couple (expression candidate, fenêtre cible). Pour chaque cas : (i) est-ce une unité multi-mots lexicalisée/idiomatique/collocation suffisamment conventionnelle ? (ii) le statut innovant est-il défendable au regard des attestations antérieures ? (iii) quel mécanisme ? Les catégories détaillées sont dans ANNOTATION_GUIDE.md.

Exemples SCHÉMATIQUES seulement (aucune affirmation de néologie) :
- new_form : nouvelle combinaison lexicalisée récurrente, en vérifiant les attestations antérieures et l'usage dans plusieurs documents.
- new_variant : variante d'une expression canonique; démontrer le lien et distinguer un défigement ponctuel d'une innovation diffusée.
- new_sense : même forme, nouvelle interprétation conventionnalisée; documenter les deux sens et leurs contextes.
- established / free_combination / nonce_variant / noise / uncertain : vrais négatifs ou incertitudes. Ne pas transformer absence de preuve en preuve d'absence.

Colonnes importantes : laisser candidate_id, window, term inchangés. Donner family_id partagé entre des variantes/sens d'une même famille; canonical_id pour new_variant; first_evidence_year vérifiée dans la fenêtre cible; prior_evidence (sources historiques, dates, requêtes, résultats), evidence (occurrences datées avec liens/doc_id), meaning (obligatoire pour new_sense), adjudication_note (justification linguistique). Ne pas inventer une année : uncertain si le doute subsiste. Les dates 2015–2025 ne permettent pas de conclure à l'absence avant 2015 sans sources plus anciennes.

### C. Accord et gel
Échantillon pilote : 100–200 candidats répartis dans les trois fenêtres si possible, puis viser 600–1500 candidats annotés pour une étude plus stable; ce sont des objectifs, pas une norme, et la prévalence réelle déterminera la taille nécessaire. Le budget 250/fenêtre est volontairement modeste pour tester la faisabilité. Pour un benchmark étendu, augmenter le budget et refaire le pool AVANT de geler le gold.
Les deux annotateurs remplissent leurs fichiers sans consulter les scores. Exécuter GENERATE_DISAGREEMENTS=True pour produire agreement.json et disagreements.csv; un humain complète adjudication.csv pour tous les candidats. Si vous êtes seule, utilisez SINGLE_ANNOTATOR=True après avoir terminé A et adjudication, documentez cette limite et ne prétendez pas avoir mesuré l'accord interannotateur.
Par défaut CONFIRM_HUMAN_ANNOTATION_COMPLETE=False. Mettre True uniquement une fois le travail réellement terminé. Le code valide les IDs, les preuves positives, les années, les familles, les classes présentes après séparation chronologique, puis crée data/gold/adjudicated.csv et adjudicated_manifest.json sans écraser un gold existant. Les cas uncertain ne participent pas aux métriques supervisées. Si une fenêtre ne comporte pas de positifs et négatifs après exclusion des familles communes, recueillir davantage de données avec un protocole prédéfini; ne pas fabriquer de labels.

### D. Couverture indépendante
À part, lire independent_passages.csv sans la liste des candidats. Rechercher exhaustivement les innovations éligibles dans ces passages et vérifier leur chronologie. Copier le modèle vide vers independent_positive_types.csv et consigner chaque type positif, même non extrait par l'algorithme. Lancer coverage (05). C'est une couverture des types de cet échantillon, pas un F1 de segmentation du corpus complet. Un fichier vide ne suffit pas pour estimer le rappel. Éviter de réutiliser cet échantillon pour régler les seuils.

### E. Évaluation (06–08)
Entraînement uniquement sur labels train; dev pour sélection/seuil; test laissé intact. Mélanger au hasard les trois périodes est interdit. Décrire le nombre de familles et les exclusions. AP et F1 calculées sur le pool annoté; les probabilités d'inclusion sont conservées mais pas encore utilisées pour une estimation pondérée de population. La liste finale contient des candidats, pas des néologismes validés. Évaluer séparément le taux de confirmation humaine et le type d'innovation.

## 4. Protocole principal vs expérimentation secondaire
Principal : snapshots lexicalement disponibles avant chaque fenêtre, mesures contextuelles, syntaxe et diachronie. PARSEME 2026 et RL-fr 2025 comme éléments d'interprétation rétrospective distincts. Secondaire : RETROSPECTIVE_MODEL=True dans 03 active toutes les références et le score auxiliaire PARSEME; cette expérience est explicitement rétrospective. Pour une comparaison rigoureuse des deux conditions, conserver la même sélection et les mêmes décisions humaines, vérifier manuellement l'identité de tous les candidats et refaire une validation du nouveau manifest; le notebook bloque volontairement les mélanges automatiques de gold et features. Les scores PARSEME sont des indices exploratoires de phraséologicité, pas des probabilités calibrées de néologie. Le modèle apprend des spans contigus sur les splits CUPT officiels, pas des constructions discontinues; le test est échantillonné, et les chiffres ne sont pas comparables au classement officiel PARSEME.
