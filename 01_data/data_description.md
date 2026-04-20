# Dictionnaire des Variables — Dataset Enrichi
# Projet : Prediction du Taux d'Echec Etudiant
# Fichier : student_habits_performance_enrichi.csv
# Dimensions : 1000 lignes x 35 colonnes
# Variable cible : echec (0 = Succes, 1 = Echec si exam_score < 50)

| #  | Variable                        | Type        | Valeurs / Plage              | Source     | Description |
|----|---------------------------------|-------------|------------------------------|------------|-------------|
| 01 | student_id                      | string      | S1000 - S1999                | Original   | Identifiant unique de l'etudiant |
| 02 | age                             | int         | 17 - 24                      | Original   | Age de l'etudiant |
| 03 | gender                          | categoriel  | Male / Female                | Original   | Genre de l'etudiant |
| 04 | gpa_anterieur                   | float       | 0.0 - 4.0                    | **Ajoutee**| GPA (note moyenne) de l'annee precedente — correle avec exam_score |
| 05 | nombre_absences                 | int         | 0 - 30                       | **Ajoutee**| Nombre d'absences totales — derive de attendance_percentage |
| 06 | charge_cours                    | int         | 1 - 8                        | **Ajoutee**| Nombre de matieres suivies simultanement |
| 07 | attendance_percentage           | float       | 56.0 - 100.0                 | Original   | Taux de presence global en cours (%) |
| 08 | taux_presence_mensuel_pct       | float       | 50.0 - 100.0                 | **Ajoutee**| Taux de presence mensuel moyen (%) — version mensuelle avec variation |
| 09 | recours_tutorat                 | binaire     | Oui / Non                    | **Ajoutee**| Recours a un tuteur ou soutien scolaire externe |
| 10 | frequence_devoirs_par_semaine   | int         | 0 - 7                        | **Ajoutee**| Nombre de fois par semaine ou l'etudiant fait ses devoirs |
| 11 | delai_remise_devoirs            | categoriel  | 5 modalites (Toujours a temps → Toujours en retard) | **Ajoutee**| Regularite dans la remise des travaux |
| 12 | collaboration_camarades         | categoriel  | Jamais / Rarement / Parfois / Souvent / Toujours | **Ajoutee**| Frequence de collaboration avec les autres etudiants |
| 13 | study_hours_per_day             | float       | 0.0 - 8.3                    | Original   | Nombre d'heures d'etude par jour |
| 14 | categorie_temps_etude           | categoriel  | 5 categories (Tres faible → Intensif) | **Ajoutee**| Categorisation du temps d'etude quotidien |
| 15 | niveau_education_parents        | categoriel  | High School / Bachelor / Master / PhD / None | Original (renommee) | Niveau d'etudes des parents — impacte les ressources disponibles |
| 16 | statut_bourse                   | binaire     | Oui / Non                    | **Ajoutee**| Beneficiaire d'une bourse (indicateur socioeconomique) |
| 17 | part_time_job                   | binaire     | Yes / No                     | Original   | Travail a temps partiel en parallele des etudes |
| 18 | temps_trajet_ecole_min          | int         | 5 - 120                      | **Ajoutee**| Temps de trajet domicile-ecole en minutes |
| 19 | sleep_hours                     | float       | 3.2 - 10.0                   | Original   | Nombre d'heures de sommeil par nuit |
| 20 | diet_quality                    | categoriel  | Poor / Fair / Good           | Original   | Qualite de l'alimentation |
| 21 | exercise_frequency              | int         | 0 - 6                        | Original   | Frequence d'exercice physique par semaine |
| 22 | mental_health_rating            | int         | 1 - 10                       | Original   | Auto-evaluation de la sante mentale (1=tres mauvaise, 10=excellente) |
| 23 | niveau_stress                   | int         | 1 - 10                       | **Ajoutee**| Niveau de stress ressenti (1=nul, 10=extreme) — distinct de sante mentale |
| 24 | niveau_motivation               | int         | 1 - 10                       | **Ajoutee**| Niveau de motivation academique (1=nulle, 10=maximale) |
| 25 | qualite_environnement_etude     | categoriel  | Mauvaise / Moyenne / Bonne / Excellente | **Ajoutee**| Qualite de l'environnement et des conditions de travail |
| 26 | social_media_hours              | float       | 0.0 - 7.2                    | Original   | Heures passees sur les reseaux sociaux par jour |
| 27 | heures_reseaux_sociaux_par_jour | float       | 0.0 - 7.2                    | **Ajoutee**| Alias explicite de social_media_hours (meme valeur) |
| 28 | type_contenu_reseaux_sociaux    | categoriel  | Divertissement / Educatif / Reseaux professionnels / Jeux / Mixte | **Ajoutee**| Nature principale du contenu consulte sur les reseaux |
| 29 | netflix_hours                   | float       | 0.0 - 5.4                    | Original   | Heures de streaming video par jour |
| 30 | temps_divertissement_par_jour_h | float       | 0.5 - 8.0                    | **Ajoutee**| Temps total de divertissement par jour (netflix + autres loisirs) |
| 31 | internet_quality                | categoriel  | Poor / Average / Good        | Original   | Qualite de la connexion internet |
| 32 | type_contenu_internet           | categoriel  | Streaming video / Jeux en ligne / Recherche academique / Reseaux sociaux / E-commerce / Mixte | **Ajoutee**| Nature principale de l'usage d'internet |
| 33 | extracurricular_participation   | binaire     | Yes / No                     | Original   | Participation a des activites extrascolaires |
| 34 | exam_score                      | float       | 18.4 - 100.0                 | Original   | Score obtenu a l'examen final |
| 35 | echec                           | binaire     | 0 = Succes / 1 = Echec       | **Cree**   | Variable CIBLE — 1 si exam_score < 50 |

---
Notes :
- Variables originales (Kaggle) : 16
- Variables ajoutees synthetiquement : 18
- Variable cible creee : 1 (echec)
- Total : 35 colonnes
- Taux d'echec global : 13.1%
- Encodage fichier : UTF-8 avec BOM (compatible Excel)
