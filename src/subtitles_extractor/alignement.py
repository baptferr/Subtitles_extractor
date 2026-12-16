"""Calage fin : alignement mot à mot wav2vec2 (WhisperX), puis rognage sur la parole (Silero).

wav2vec2 sert deux fois. Il aligne le texte de Whisper sur l'audio, et il donne un second
avis : ce qu'il entend lui-même, sans texte imposé. Ce second avis guide l'alignement (pas de
lettre là où il n'entend rien) et contrôle le texte (réplique que wav2vec2 n'entend pas).
"""
from difflib import SequenceMatcher
import re
import unicodedata

from .audio import TAUX

ECOUTE = 0.3      # s : une trame est « silencieuse » si wav2vec2 n'entend aucune lettre à ± ECOUTE
PENALITE = 30.0   # coût (log-probabilité) d'une lettre placée sur une trame silencieuse


def charger_alignement(langue, modele=None, appareil="cpu"):
    """Modèle wav2vec2 de la langue : dossier local ou nom Hugging Face ; None = choix de WhisperX."""
    import whisperx

    return whisperx.load_align_model(language_code=langue, device=appareil, model_name=modele)


class _Guide:
    """Enveloppe du modèle wav2vec2 passée à whisperx.align.

    Elle garde ce que wav2vec2 entend (lettre la plus probable de chaque trame) et, si
    `guider` est vrai, rend très coûteuse toute lettre placée là où il n'entend rien :
    l'alignement ne peut plus coller une réplique sur un bruit ou un souffle.
    """

    def __init__(self, modele, meta, guider):
        import torch

        self.modele, self.type, self.guider = modele, meta["type"], guider
        self.lettres = {code: c for c, code in meta["dictionary"].items()}
        self.blanc = next((code for c, code in meta["dictionary"].items() if c in ("[pad]", "<pad>")), 0)
        self.entendu = None  # tenseur des codes les plus probables, une valeur par trame
        self.torch = torch

    def __call__(self, audio, lengths=None):
        torch = self.torch
        if self.type == "torchaudio":
            logits, longueurs = self.modele(audio, lengths=lengths)
        else:
            logits = self.modele(audio).logits
        logp = torch.log_softmax(logits, dim=-1)
        self.entendu = logp[0].argmax(-1)
        if self.guider:
            duree_trame = audio.shape[-1] / TAUX / logp.shape[1]
            rayon = max(1, round(ECOUTE / duree_trame))
            lettre = (self.entendu != self.blanc).float()[None, None]
            pres = torch.nn.functional.max_pool1d(lettre, 2 * rayon + 1, stride=1, padding=rayon)[0, 0] > 0
            silence = ~pres[: logp.shape[1]]
            non_blanc = torch.ones(logp.shape[-1], dtype=torch.bool)
            non_blanc[self.blanc] = False
            logp[0][silence.nonzero(as_tuple=True)[0][:, None], non_blanc.nonzero(as_tuple=True)[0][None]] -= PENALITE
        if self.type == "torchaudio":
            return logp, longueurs
        return _Sortie(logp)

    def texte_entendu(self, debut, fin, duree_bloc):
        """Lettres que wav2vec2 entend entre `debut` et `fin` (s, relatifs au bloc)."""
        codes = self.entendu.tolist()
        n = len(codes)
        a, b = max(0, int(debut / duree_bloc * n)), min(n, int(fin / duree_bloc * n) + 1)
        sortie, precedent = [], None
        for code in codes[a:b]:
            if code != precedent and code != self.blanc:
                sortie.append(self.lettres.get(code, ""))
            precedent = code
        return "".join(sortie).replace("|", " ").strip()


class _Sortie:
    def __init__(self, logits):
        self.logits = logits


def _lettres(texte):
    """Minuscules sans accents ni ponctuation ni espaces : ce que l'on compare."""
    sans_accents = unicodedata.normalize("NFD", texte.casefold())
    return re.sub(r"[^a-zñ]", "", "".join(c for c in sans_accents if not unicodedata.combining(c)))


def accord(texte_whisper, texte_entendu):
    """Ressemblance (0 à 1) entre le texte de Whisper et ce que wav2vec2 entend au même endroit."""
    a, b = _lettres(texte_whisper), _lettres(texte_entendu)
    if not a or any(c.isdigit() for c in texte_whisper):
        return 1.0  # Rien à comparer ; ou des chiffres, que wav2vec2 entend en toutes lettres.
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def aligner_par_blocs(segments, blocs, audio, alignement, appareil="cpu", progression=None, guider=True):
    """Aligner tout le texte de chaque bloc envoyé à Whisper sur l'audio entier du bloc.

    Les horodatages de Whisper peuvent être faux de plusieurs secondes : aligner segment
    par segment (méthode WhisperX standard) chercherait alors la parole au mauvais endroit.
    Chaque segment reprend ici le temps de son premier et de son dernier mot alignés.

    Chaque segment reçoit aussi "entendu" (ce que wav2vec2 entend sur sa durée) et "accord"
    (ressemblance avec le texte de Whisper), pour le contrôle croisé.

    segments : [(début, fin, texte)] ; blocs : [(début, fin)] en secondes.
    Renvoie des dict start/end/text/words et le nombre de segments laissés tels quels.
    """
    import whisperx

    modele, meta = alignement
    guide = _Guide(modele, meta, guider)
    groupes = [[] for _ in blocs]
    for debut, fin, texte in segments:
        # Chaque segment est borné à son bloc : son début suffit à le ranger.
        i = next((k for k, (a, b) in enumerate(blocs) if a <= debut < b), len(blocs) - 1)
        groupes[i].append({"start": debut, "end": fin, "text": texte})

    sortie, inchanges = [], 0
    for (a, b), groupe in zip(blocs, groupes):
        if progression:
            progression(b)
        if not groupe:
            continue
        listes = [s["text"].split() for s in groupe]
        texte = " ".join(mot for liste in listes for mot in liste)
        mots = whisperx.align([{"start": a, "end": b, "text": texte}], guide, meta, audio, appareil,
                              return_char_alignments=False)["word_segments"]
        alignes = []
        if len(mots) != sum(map(len, listes)):
            alignes = list(groupe)  # Découpage en mots différent : ne rien deviner.
            inchanges += len(groupe)
        else:
            n = 0
            for segment, liste in zip(groupe, listes):
                propres = mots[n:n + len(liste)]
                n += len(liste)
                debuts = [m["start"] for m in propres if m.get("start") is not None]
                fins = [m["end"] for m in propres if m.get("end") is not None]
                if debuts and fins and max(fins) > min(debuts):
                    alignes.append({**segment, "start": min(debuts), "end": max(fins), "words": propres})
                else:
                    alignes.append(segment)
                    inchanges += 1
        controles = []
        for segment, origine in zip(alignes, groupe):  # Contrôle croisé : que dit wav2vec2 au même endroit ?
            entendu = guide.texte_entendu(segment["start"] - a - 0.2, segment["end"] - a + 0.2, b - a)
            controles.append({**segment, "whisper": (origine["start"], origine["end"]),
                              "entendu": entendu, "accord": accord(segment["text"], entendu)})
        # Seconde chance : une réplique que wav2vec2 ne confirme pas est réalignée seule autour
        # de la position donnée par Whisper ; la nouvelle position n'est gardée que si wav2vec2
        # y entend nettement mieux le texte.
        for i, segment in enumerate(controles):
            trop_tot = segment["start"] < segment["whisper"][0] - AVANCE_MAX
            douteux = segment["accord"] < SEUIL_REPRISE and len(_lettres(segment["text"])) >= 4
            if trop_tot or douteux:
                controles[i] = _seconde_chance(segment, audio, guide, meta, appareil, trop_tot) or segment
        sortie.extend(controles)
    return sortie, inchanges


SEUIL_REPRISE = 0.5  # accord en dessous duquel une réplique est réalignée seule
# Whisper place parfois une réplique trop tôt, presque jamais trop tard : son début sert de
# borne basse. Une réplique alignée plus de AVANCE_MAX avant lui a été tirée sur la voix précédente.
AVANCE_MAX = 0.3
FENETRE = 2.0        # s ajoutées après la fin Whisper pour la seconde chance


def _seconde_chance(segment, audio, guide, meta, appareil, trop_tot):
    """Réaligner la réplique seule dans [début Whisper − AVANCE_MAX, fin Whisper + FENETRE].

    Gardée si wav2vec2 y entend nettement mieux le texte ; si la première position violait
    la borne basse, il suffit qu'il l'entende à peu près aussi bien.
    """
    import whisperx

    debut = max(0.0, segment["whisper"][0] - AVANCE_MAX)
    fin = min(len(audio) / TAUX, segment["whisper"][1] + FENETRE)
    mots = whisperx.align([{"start": debut, "end": fin, "text": segment["text"]}], guide, meta, audio,
                          appareil, return_char_alignments=False)["word_segments"]
    debuts = [m["start"] for m in mots if m.get("start") is not None]
    fins = [m["end"] for m in mots if m.get("end") is not None]
    if not debuts or not fins or max(fins) <= min(debuts):
        return None
    a, b = min(debuts), max(fins)
    entendu = guide.texte_entendu(a - debut - 0.2, b - debut + 0.2, fin - debut)
    score = accord(segment["text"], entendu)
    if score < segment["accord"] + (-0.1 if trop_tot else 0.1):
        return None
    return {**segment, "start": a, "end": b, "words": mots, "entendu": entendu, "accord": score,
            "seconde_chance": True}


def zones_parole(audio, seuil=0.5, silence_ms=300, marge_ms=50):
    """Zones de parole Silero (secondes), réglées serré : on cherche les bords des répliques."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(threshold=seuil, min_silence_duration_ms=silence_ms,
                         min_speech_duration_ms=100, speech_pad_ms=marge_ms)
    return [(z["start"] / TAUX, z["end"] / TAUX)
            for z in get_speech_timestamps(audio, vad_options=options)]


# Formules que Whisper invente sur la musique ou le silence (héritées des vidéos en ligne).
HALLUCINATIONS = ("gracias por ver", "suscribete", "subtitulos realizados", "amara org", "musica")
SEUIL_SILENCE = 0.5  # accord wav2vec2 en dessous duquel une réplique sans parole est retirée


def _formule(texte):
    propre = re.sub(r"[^a-zñ ]", "", unicodedata.normalize("NFD", texte.casefold()).replace("\u0301", ""))
    propre = " ".join(propre.split())
    return any(propre.startswith(h) or propre == h for h in HALLUCINATIONS)


def rogner(segments, zones, avant=0.15, apres=0.25):
    """Ramener chaque sous-titre sur la parole qu'il couvre, sans jamais l'allonger.

    Le début ne recule pas avant la première zone de parole touchée (moins `avant`),
    la fin ne dépasse pas la dernière (plus `apres`).

    Un segment qui ne touche aucune parole Silero est retiré si wav2vec2 ne l'entend pas
    non plus (musique, bruit : hallucination de Whisper), sauf s'il contient des chiffres,
    que wav2vec2 ne sait pas comparer. Sans alignement (pas d'accord), il est gardé.
    Renvoie les segments et les textes retirés.
    """
    sortie, retires = [], []
    for s in segments:
        a, b = s["start"], s["end"]
        touchees = [(c, d) for c, d in zones if d > a and c < b]
        if _formule(s["text"]):
            retires.append(s["text"])
            continue
        if not touchees:
            if s.get("accord", 1.0) < SEUIL_SILENCE and not any(c.isdigit() for c in s["text"]):
                retires.append(s["text"])
            else:
                sortie.append(s)
            continue
        debut = max(a, touchees[0][0] - avant)
        fin = min(b, touchees[-1][1] + apres)
        sortie.append({**s, "start": debut, "end": fin} if fin > debut else s)
    return sortie, retires


SEUIL_DOUBLON = 0.5  # accord en dessous duquel une réplique répétée est jugée hallucinée


def retirer_doublons(segments):
    """Retirer les répliques répétées à l'identique que wav2vec2 n'entend pas.

    Whisper hallucine souvent en répétant une réplique deux ou trois fois (« ¿Qué te pasa? »
    ×3), trop peu pour la détection des boucles. Une répétition n'est retirée que si
    wav2vec2 ne l'entend pas : une vraie réplique redite (« Sí. Sí. ») reste. Les répliques
    de moins de 6 lettres (« Bueno. ») sont laissées : l'accord n'y est pas fiable.
    Renvoie les segments gardés et les textes retirés.
    """
    cles = [_lettres(s["text"]) for s in segments]
    gardes, retires = [], []
    for i, s in enumerate(segments):
        repete = len(cles[i]) >= 6 and cles[i] in cles[max(0, i - 2):i] + cles[i + 1:i + 3]
        if repete and s.get("accord", 1.0) < SEUIL_DOUBLON:
            retires.append(s["text"])
        else:
            gardes.append(s)
    return gardes, retires
