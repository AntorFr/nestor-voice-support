# Status — nestor-voice-support
> MàJ : 2026-12-04

**État :** `v0.1.1` publiée et déployée sur le cluster de la maison, à côté de l'ancien détecteur Nestor (la construction de `v0.1.0` avait échoué : Debian a déjà un groupe `voice`). Le juge Nestor tourne avec le même modèle et la même règle que les satellites (0,97 sur 5 scores, parité vérifiée score par score), et Okay Nabu, Hey Jarvis et Hey Mycroft sont vérifiés par la partie officielle. Joignable depuis HA, API de récupération protégée par un jeton. HA n'y est pas encore branché.

**Prochaines étapes :**
- [ ] Brancher HA : fonction Labs « Next-generation voice » + intégration Voice support vers le service interne (change la fin de commande des satellites qui détectent déjà sur l'appareil : à décider)
- [ ] Dans le dépôt d'entraînement : script de rapatriement (port-forward + jeton), et scripts de tri adaptés au rangement par satellite
- [ ] Une fois ESPHome 2026.12 stable, adapter les satellites : option `wake_word_audio:` (2 s, comme les anciens enregistrements), seuil Nestor abaissé à 0,5 quand l'appli juge (comme la capture fantôme d'aujourd'hui), et changements de la bêta officielle du Voice. Tester sur un satellite d'abord
- [ ] Passer les satellites en détection locale, puis retirer l'ancien détecteur
- [ ] Plus tard (option B) : mesurer un juge par reconnaissance vocale en français sur les vrais enregistrements, avant toute bascule
- [ ] `/info` annonce la version 0.1.0 de l'original (`voice/__init__.py`) : la faire suivre le tag
