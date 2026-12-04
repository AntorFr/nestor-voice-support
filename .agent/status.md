# Status — nestor-voice-support
> MàJ : 2026-12-04

**État :** fork de l'appli Voice Support (OHF-Voice/app-voice-support), créé le 2026-12-04 pour remplacer l'ancien détecteur Nestor côté serveur. Le juge Nestor est codé : il fait tourner le modèle microWakeWord avec la règle de l'appareil (option A : même modèle et même règle que le détecteur actuel, parité vérifiée score par score). Il s'ajoute à l'annonce des mots personnalisés, à l'enregistrement de leur fenêtre audio et à l'API de récupération, qui permet aussi de changer le modèle. Une image ne se construit que sur un tag (ou à la demande), jamais à chaque push sur `main`.

**Prochaines étapes :**
- [ ] Taguer `v0.1.0`, la version avec le juge. La construction de l'image n'est vérifiée qu'à ce moment-là
- [ ] Plus tard (option B) : mesurer un juge par reconnaissance vocale en français sur les vrais enregistrements, avant toute bascule
- [ ] Déployer à côté de l'ancien détecteur et brancher HA (fonction Labs + intégration Voice support). L'API de récupération doit être joignable depuis le lab d'entraînement, avec un jeton
- [ ] Dans le dépôt d'entraînement : script de rapatriement, et scripts de tri adaptés au rangement par satellite
- [ ] Une fois ESPHome 2026.12 stable, adapter les satellites : option `wake_word_audio:` (2 s, comme les anciens enregistrements), seuil Nestor abaissé à 0,5 quand l’appli juge (comme la capture fantôme d’aujourd’hui), et changements de la bêta officielle du Voice. Tester sur un satellite d'abord
- [ ] Passer les satellites en détection locale, puis retirer l'ancien détecteur
