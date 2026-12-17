"""Transcription Whisper OpenVINO par blocs de 30 s, avec reprise des boucles d'hallucination
et des formules de vidéos en ligne (« Gracias por ver el video »).

Les horodatages de Whisper ne servent qu'à ranger le texte dans son bloc : le calage
fin vient ensuite de l'alignement (alignement.py).
"""
from itertools import groupby
import re

import numpy as np

from .audio import TAUX

DUREE_BLOC = 30  # secondes : la fenêtre native de Whisper
SEUIL_REPLIQUES = 5  # même réplique répétée ce nombre de fois de suite = boucle
SEUIL_MOT = 10  # même mot répété ce nombre de fois de suite = boucle
# Découpages essayés quand Whisper boucle sur un bloc : déplacer les coupes change
# le contexte audio de chaque appel, ce qui suffit le plus souvent à rompre la boucle.
DECOUPAGES = [(1 / 2,), (1 / 3,), (2 / 3,), (1 / 3, 2 / 3)]
# Whisper remplace parfois tout un dialogue par une formule apprise sur les vidéos en ligne
# (film entier, 15:12–15:27 : « Gracias por ver el video » sur une réplique). Silero ne s'y
# fie pas : un dialogue faible lui échappe. Tout bloc qui contient une telle formule est refait ;
# sur de la musique, la formule revient et sera retirée plus tard (alignement.rogner).
# Une dizaine de blocs par film : quelques minutes de calcul au plus.
FORMULE_MIN = 1.0  # s : durée minimale d'une formule pour refaire le bloc


def charger_whisper(moteur, chemin_modele):
    """Renvoie une fonction (audio, langue) → [(début, fin, texte)], temps relatifs à l'audio reçu.

    moteur : "openvino-gpu", "openvino-cpu" ou "faster-whisper" (CPU, int8).
    """
    if moteur == "faster-whisper":
        from faster_whisper import WhisperModel

        modele = WhisperModel(str(chemin_modele), device="cpu", compute_type="int8")

        def decoder_fw(audio, langue):
            # Pas de texte précédent comme consigne : chaque bloc est indépendant, comme avec OpenVINO.
            segments, _ = modele.transcribe(audio, language=langue, task="transcribe",
                                            condition_on_previous_text=False)
            return [(s.start, s.end, s.text) for s in segments]

        return decoder_fw

    appareil = {"openvino-gpu": "GPU", "openvino-cpu": "CPU"}[moteur]
    import openvino_genai as genai  # Avant toute initialisation du GPU (Intel Arc sous Windows).

    pipe = genai.WhisperPipeline(str(chemin_modele), appareil)

    def decoder(audio, langue):
        resultat = pipe.generate(audio, language=f"<|{langue}|>", task="transcribe",
                                 return_timestamps=True)
        chunks = resultat.chunks or []
        if chunks and isinstance(chunks[0], (list, tuple)):
            chunks = chunks[0]
        return [(c.start_ts, c.end_ts, c.text) for c in chunks]

    return decoder


def creux(audio, position):
    """Position (échantillons) de la trame de 20 ms la plus calme à ±1 s autour de `position`."""
    voisinage = audio[position - TAUX:position + TAUX].reshape(-1, 320)
    energie = np.mean(voisinage * voisinage, axis=1)
    return position + int(np.argmin(energie)) * 320 + 160 - TAUX


def blocs_audio(audio, taille):
    """Bornes (début, fin) en échantillons, chaque coupe placée dans un creux à ±1 s."""
    debut, fin = 0, len(audio)
    while debut < fin:
        coupe = min(debut + taille, fin)
        coupe = fin if fin - coupe < 2 * TAUX else creux(audio, coupe)
        yield debut, coupe
        debut = coupe


def decoder_fenetre(decoder, audio, debut, fin, langue):
    """Segments d'une fenêtre, temps relatifs à l'audio entier et bornés à la fenêtre."""
    segments = decoder(audio[debut:fin], langue)
    duree = (fin - debut) / TAUX
    sortie = []
    for i, (a, b, texte) in enumerate(segments):
        if b is None or b < 0:
            b = segments[i + 1][0] if i + 1 < len(segments) else duree
        a, b = max(0, a), min(duree, b)
        if b > a and texte.strip():
            sortie.append((debut / TAUX + a, debut / TAUX + b, texte.strip()))
    return sortie


def _mots(texte):
    return re.findall(r"[^\W_]+", texte.casefold())


def boucle(segments):
    """Heure (s) du début de la première boucle des segments, ou None."""
    for _, serie in groupby(segments, key=lambda s: _mots(s[2])):
        serie = list(serie)
        if _mots(serie[0][2]) and len(serie) >= SEUIL_REPLIQUES:
            return serie[0][0]
        for debut, _, texte in serie:
            if any(len(list(g)) >= SEUIL_MOT for _, g in groupby(_mots(texte))):
                return debut
    return None


def sans_boucles(segments):
    """Retirer les segments qui bouclent : une réplique répétée garde sa première
    occurrence, un segment qui répète un même mot est supprimé. Renvoie (gardés, retirés)."""
    gardes, retires = [], []
    for _, serie in groupby(segments, key=lambda s: _mots(s[2])):
        serie = list(serie)
        if len(serie) >= SEUIL_REPLIQUES:
            gardes.append(serie[0])
            retires.extend(serie[1:])
            continue
        for segment in serie:
            repete = any(len(list(g)) >= SEUIL_MOT for _, g in groupby(_mots(segment[2])))
            (retires if repete else gardes).append(segment)
    return gardes, retires


def formule(segments):
    """Heure (s) de la première formule de vidéo en ligne (« Gracias por ver el video »,
    « Suscríbete »…) d'au moins FORMULE_MIN, ou None. « Música » est laissée : elle désigne
    bien de la musique."""
    from .alignement import _formule

    for a, b, texte in segments:
        if b - a >= FORMULE_MIN and _formule(texte) and "musica" not in _mots(texte.replace("ú", "u")):
            return a
    return None


def transcrire_bloc(decoder, audio, debut, fin, langue, reprendre=True):
    """Renvoie [(début, fin, segments)] en échantillons, et un avis (heure, texte) en cas de boucle
    ou de formule de vidéo en ligne.

    Le bloc est alors refait avec d'autres coupes (DECOUPAGES). Si aucune ne suffit, pour une
    boucle, le premier essai est gardé sans ses segments en boucle, qui sont signalés :
    mieux vaut un sous-titre manquant qu'un sous-titre faux. Une formule restante est
    retirée plus tard (alignement.rogner).
    """
    segments = decoder_fenetre(decoder, audio, debut, fin, langue)
    heure = boucle(segments)
    apprise = None if heure is not None else formule(segments)
    if heure is None and apprise is None:
        return [(debut, fin, segments)], None
    if not reprendre:
        if heure is None:
            return [(debut, fin, segments)], None
        return [(debut, fin, segments)], (heure, "boucle détectée, gardée telle quelle (reprise désactivée)")
    probleme = "boucle" if heure is not None else "formule de vidéo en ligne"
    for fractions in DECOUPAGES:
        coupes = [debut] + [creux(audio, debut + int((fin - debut) * f)) for f in fractions] + [fin]
        parties = [(a, b, decoder_fenetre(decoder, audio, a, b, langue)) for a, b in zip(coupes, coupes[1:])]
        if all(boucle(s) is None and formule(s) is None for _, _, s in parties):
            libelle = " et ".join(f"{f:.0%}" for f in fractions)
            return parties, (heure if heure is not None else apprise,
                             f"{probleme} corrigée en coupant le bloc à {libelle}")
    if heure is None:  # Formule persistante : de la musique, le plus souvent. Pas d'avis.
        return [(debut, fin, segments)], None
    gardes, retires = sans_boucles(segments)
    extrait = " | ".join(t[:40] for _, _, t in retires[:3])
    return [(debut, fin, gardes)], (heure, f"boucle persistante : {len(retires)} segment(s) retiré(s), "
                                           f"à vérifier ({extrait})")


def transcrire(decoder, audio, langue, progression=None, reprendre=True):
    """Renvoie (segments, blocs, avis) : segments [(début, fin, texte)] et blocs [(début, fin)]
    en secondes, avis [(heure, texte)] sur les boucles et formules corrigées."""
    segments, blocs, avis = [], [], []
    for debut, fin in blocs_audio(audio, DUREE_BLOC * TAUX):
        parties, note = transcrire_bloc(decoder, audio, debut, fin, langue, reprendre)
        for a, b, morceaux in parties:
            segments.extend(morceaux)
            blocs.append((a / TAUX, b / TAUX))
        if note:
            avis.append(note)
        if progression:
            progression(fin / TAUX)
    return segments, blocs, avis
