# Status — nestor-voice-support
> MàJ : 2026-12-04

**État :** fork de l'appli Voice Support (OHF-Voice/app-voice-support), créé le 2026-12-04 pour remplacer l'ancien détecteur Nestor côté serveur. Premier lot fusionné dans `main` : les mots d'activation personnalisés sont annoncés à HA et acceptés d'office, leur fenêtre audio est enregistrée, et l'API de récupération des enregistrements est en place. Une image ne se construit que sur un tag (ou à la demande), jamais à chaque push sur `main`. Pas de tag avant la version définitive, celle qui aura le juge Nestor (décision de l'utilisateur).

**Prochaines étapes :**
- [ ] Choisir et coder le juge Nestor : un modèle de la même famille que l'actuel, ou un vrai second avis. Puis taguer `v0.1.0`
- [ ] Déployer à côté de l'ancien détecteur et brancher HA (fonction Labs + intégration Voice support). L'API de récupération doit être joignable depuis le lab d'entraînement, avec un jeton
- [ ] Dans le dépôt d'entraînement : script de rapatriement, et scripts de tri adaptés au rangement par satellite
- [ ] Une fois ESPHome 2026.12 stable, adapter les satellites : option `wake_word_audio:` (2 s, comme les anciens enregistrements) et changements de la bêta officielle du Voice. Tester sur un satellite d'abord
- [ ] Passer les satellites en détection locale, puis retirer l'ancien détecteur
