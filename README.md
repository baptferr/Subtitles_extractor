# subtitles-extractor

Génère un fichier SRT à partir de la piste audio d'un film, sur un PC avec GPU Intel (Arc).

## Chaîne

1. **Transcription** : Whisper (OpenVINO, GPU) par blocs de 30 s coupés dans un creux sonore.
   Si Whisper boucle (même réplique ou même mot répété), le bloc est refait avec d'autres coupes ;
   en dernier recours, les segments en boucle sont retirés et signalés.
2. **Alignement** : wav2vec2 écoute d'abord tout l'audio une fois, bloc par bloc (*écoute
   commune*, réutilisée par tous les alignements qui suivent). En mode hybride, le second modèle
   Whisper transcrit sur le GPU pendant ce temps : GPU et CPU travaillent en parallèle.
   Le texte de chaque bloc est ensuite aligné mot à mot sur l'audio du bloc
   (wav2vec2 via WhisperX, CPU). Les horodatages de Whisper, parfois faux de plusieurs secondes,
   ne servent plus qu'à ranger le texte dans son bloc.
   - *Guidé* : wav2vec2 écoute d'abord seul ; aucune lettre ne peut être placée là où il
     n'entend rien (bruit, souffle).
   - *Contrôle croisé* : pour chaque réplique, ce que wav2vec2 entend au même endroit est
     comparé au texte de Whisper. Une réplique mal confirmée, ou placée avant le début donné
     par Whisper (Whisper est souvent en avance, rarement en retard), est réalignée seule près
     de sa position Whisper. Une réplique répétée à l'identique et non entendue est retirée.
3. **Rognage** : chaque sous-titre est ramené sur la parole détectée par Silero. Un sous-titre
   sans aucune parole détectée, que wav2vec2 n'entend pas non plus, est retiré (hallucination
   sur de la musique ou du bruit), sauf s'il contient des chiffres, s'il est un murmure d'au
   moins deux mots à moins d'1 s d'une parole (« Por dos. »), ou si les deux modèles de
   l'hybride l'ont transcrit et que wav2vec2 l'entend un peu (accord ≥ 0,4). Les formules typiques des
   vidéos en ligne (« Gracias por ver el video », « Suscríbete… ») sont toujours retirées.
4. **Mise en forme** : 2 lignes de 42 caractères au plus, 7 s au plus, environ 17 caractères/s,
   répliques rapides regroupées, au moins 80 ms entre deux sous-titres.

## Installation

```powershell
uv sync
```

Python 3.12 ou 3.13 : WhisperX dépend de pyannote 3, qui exige torchaudio < 2.9.

Modèles attendus dans `~/Code/Models` :

- `Whisper/whisper-large-v3-fp16-ov` (par défaut), ou `whisper-medium-fp16-ov`, etc. ;
- `Wav2Vec2/wav2vec2-large-xlsr-53-spanish` pour l'espagnol (pour une autre langue,
  WhisperX télécharge son modèle par défaut).

## Utilisation

```powershell
uv run subtitles-extractor "C:\chemin\film.mp4"
```

Sans argument, une fenêtre permet de tout régler à la main : film ou passage, piste, langue,
moteur (OpenVINO GPU/CPU, faster-whisper) et modèle présent sur le disque, étapes optionnelles
(reprise des boucles, alignement grand ou base, rognage, mise en forme), avec le temps de calcul
estimé de chaque étape. Les vitesses réelles de chaque exécution sont enregistrées dans
`~/.subtitles-extractor/vitesses.json` et affinent les estimations suivantes.

Les mêmes réglages existent en ligne de commande (`--moteur`, `--taille`, `--alignement`,
`--sans-reprise`, `--sans-rognage`, `--brut`, `--debut`, `--duree`…). Voir `--help`.

Le SRT est écrit à côté du film ; son nom reprend les réglages
(`film.large-v3-gpu_align-grand.es.srt`), pour comparer plusieurs essais.

## Outils de test

- `extraire_audio.py` : extrait un passage en WAV mono 16 kHz.
- `comparer_calage.py` : compare le calage de plusieurs SRT par rapport à la parole détectée
  par Silero, sans référence.
- `compare_3_modes.py` : compare les moteurs Whisper (faster-whisper, OpenVINO CPU et GPU).

## Vérifier un SRT avec les retours de visionnage

`references/<film>_retours.csv` rassemble les remarques notées en regardant le film
(réplique en avance ou en retard, hallucination, réplique manquante, plage bien calée).
À défaut de SRT de référence, ce fichier sert de base de test :

```
uv run python verifier_retours.py chemin/vers/film.srt [autre.srt ...]
```

Pour chaque retour, l'outil dit s'il est corrigé. Il signale aussi les régressions : les
sous-titres jugés bien calés qui se sont déplacés de plus de 0,5 s.
