# Status — nestor-voice-support
> MàJ : 2026-12-04

**État :** fork de l'appli Voice Support (OHF-Voice/app-voice-support), créé le 2026-12-04 pour remplacer l'ancien détecteur Nestor côté serveur. Premier lot codé et testé en local : les mots d'activation personnalisés sont annoncés à HA et acceptés d'office, leur fenêtre audio est enregistrée, et l'API de récupération des enregistrements est en place. Ni image publiée ni déploiement pour l'instant.

**Prochaines étapes :**
- [ ] Publier l'image (`v0.1.0`), la déployer à côté de l'ancien détecteur, puis brancher HA (fonction Labs + intégration Voice support)
- [ ] Choisir le juge Nestor : un modèle de la même famille que l'actuel, ou un vrai second avis
- [ ] Une fois ESPHome 2026.12 stable, adapter les satellites : option `wake_word_audio:` et changements de la bêta officielle du Voice. Tester sur un satellite d'abord
- [ ] Passer les satellites en détection locale, puis retirer l'ancien détecteur
