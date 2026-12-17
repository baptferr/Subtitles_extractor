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


ECHANTILLONS_TRAME = 320  # wav2vec2 : une trame toutes les 20 ms à 16 kHz
MORCEAU, CONTEXTE = 30.0, 1.0  # s : l'écoute se fait par morceaux, avec un peu de contexte autour


def charger_alignement(langue, modele=None, appareil="cpu"):
    """Modèle wav2vec2 de la langue : dossier local ou nom Hugging Face ; None = choix de WhisperX."""
    import os

    import torch
    import whisperx

    # Mesuré sur un Core Ultra 5 125H (18 fils) : 16 fils de calcul vont ~13 % plus vite que
    # le réglage par défaut de PyTorch (14).
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    return whisperx.load_align_model(language_code=langue, device=appareil, model_name=modele)


class Ecoute:
    """Ce que wav2vec2 entend sur tout l'audio, calculé une seule fois.

    Le réseau wav2vec2 représente plus de 90 % du temps d'alignement. Sans cette écoute
    commune, il serait recalculé pour chaque bloc, pour chaque seconde chance, pour chaque
    bloc réaligné et pour le second modèle de l'hybride. Les alignements prennent ici une
    tranche des log-probabilités déjà calculées.
    """

    def __init__(self, alignement, audio, blocs=None, progression=None):
        """`blocs` : les blocs de Whisper, coupés dans des silences. wav2vec2 tient compte du
        contexte : en écoutant bloc par bloc, chaque bloc est entendu exactement comme lors
        d'un alignement direct. Sans blocs, morceaux de MORCEAU s avec CONTEXTE autour."""
        import torch

        modele, meta = alignement
        total = len(audio) / TAUX
        if blocs:
            bornes = sorted({0.0, total, *(min(total, max(0.0, x)) for bloc in blocs for x in bloc)})
            decoupe, contexte = list(zip(bornes, bornes[1:])), 0.0
        else:
            debuts = [i * MORCEAU for i in range(int(total // MORCEAU) + 1) if i * MORCEAU < total]
            decoupe, contexte = [(d, min(total, d + MORCEAU)) for d in debuts], CONTEXTE
        morceaux = []
        for debut, fin in decoupe:
            a, b = max(0.0, debut - contexte), min(total, fin + contexte)
            x = torch.from_numpy(audio[int(a * TAUX):int(b * TAUX)])[None]
            with torch.inference_mode():
                logits = modele(x)[0] if meta["type"] == "torchaudio" else modele(x).logits
            logp = torch.log_softmax(logits, dim=-1)[0]
            k = round((debut - a) * TAUX / ECHANTILLONS_TRAME)
            # Trames jusqu'au début du morceau suivant, pour que la n-ième trame de l'écoute
            # tombe toujours à n × 20 ms.
            n = round(fin * TAUX / ECHANTILLONS_TRAME) - round(debut * TAUX / ECHANTILLONS_TRAME)
            tranche = logp[k:k + n]
            if len(tranche) < n:  # Morceau un peu court : répéter la dernière trame.
                tranche = torch.cat([tranche, tranche[-1:].expand(n - len(tranche), -1)])
            morceaux.append(tranche)
            if progression:
                progression(fin)
        self.logp = torch.cat(morceaux)
        self.bornes = {round(x, 2) for morceau in decoupe for x in morceau}

    def couvre(self, debut, nb_echantillons, approche=False):
        """Vrai si l'écoute peut servir [debut, fin]. Exactement, sur des bornes : la tranche est
        alors un calcul direct (même contexte). Avec `approche`, n'importe quelle fenêtre : wav2vec2
        l'a entendue dans le contexte de tout le bloc, ce qui diffère un peu d'un calcul direct.

        Jamais pour les secondes chances : une réplique réalignée seule doit être entendue seule,
        sinon elle ne voit rien de neuf (essai : 21/31 retours corrigés au lieu de 28/31)."""
        fin = debut + nb_echantillons / TAUX
        if approche:
            return debut >= -0.02 and fin <= len(self.logp) * ECHANTILLONS_TRAME / TAUX + 0.05
        return any(abs(debut - x) < 0.02 for x in self.bornes) and any(abs(fin - x) < 0.02 for x in self.bornes)

    def tranche(self, debut, nb_echantillons):
        """Log-probabilités (copie) pour `nb_echantillons` d'audio à partir de `debut` (s)."""
        k = round(debut * TAUX / ECHANTILLONS_TRAME)
        n = max(1, (nb_echantillons - 400) // ECHANTILLONS_TRAME + 1)
        tranche = self.logp[k:k + n]
        if len(tranche) < n:  # Bord de fin : compléter par des trames « blanches » répétées.
            tranche = self.logp[max(0, len(self.logp) - n):]
        return tranche.clone()[None]


class _Guide:
    """Enveloppe du modèle wav2vec2 passée à whisperx.align.

    Elle garde ce que wav2vec2 entend (lettre la plus probable de chaque trame) et, si
    `guider` est vrai, rend très coûteuse toute lettre placée là où il n'entend rien :
    l'alignement ne peut plus coller une réplique sur un bruit ou un souffle.
    """

    def __init__(self, modele, meta, guider, ecoute=None):
        import torch

        self.modele, self.type, self.guider, self.ecoute = modele, meta["type"], guider, ecoute
        self.debut = 0.0  # s : début de l'audio que whisperx.align va passer (écoute commune)
        self.approche = False  # servir aussi les fenêtres hors bornes depuis l'écoute commune
        self.lettres = {code: c for c, code in meta["dictionary"].items()}
        self.blanc = next((code for c, code in meta["dictionary"].items() if c in ("[pad]", "<pad>")), 0)
        self.entendu = None  # tenseur des codes les plus probables, une valeur par trame
        self.torch = torch

    def __call__(self, audio, lengths=None):
        torch = self.torch
        longueurs = lengths
        if self.ecoute is not None and self.ecoute.couvre(self.debut, audio.shape[-1], self.approche):
            logp = self.ecoute.tranche(self.debut, audio.shape[-1])
        elif self.type == "torchaudio":
            logits, longueurs = self.modele(audio, lengths=lengths)
            logp = torch.log_softmax(logits, dim=-1)
        else:
            logp = torch.log_softmax(self.modele(audio).logits, dim=-1)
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


def aligner_par_blocs(segments, blocs, audio, alignement, appareil="cpu", progression=None, guider=True,
                      ecoute=None, approche=False):
    """Aligner tout le texte de chaque bloc envoyé à Whisper sur l'audio entier du bloc.

    Les horodatages de Whisper peuvent être faux de plusieurs secondes : aligner segment
    par segment (méthode WhisperX standard) chercherait alors la parole au mauvais endroit.
    Chaque segment reprend ici le temps de son premier et de son dernier mot alignés.

    Chaque segment reçoit aussi "entendu" (ce que wav2vec2 entend sur sa durée) et "accord"
    (ressemblance avec le texte de Whisper), pour le contrôle croisé.

    `approche` : prendre dans l'écoute commune les blocs qui ne tombent pas sur ses bornes
    (blocs du second modèle de l'hybride), au lieu de relancer wav2vec2.

    segments : [(début, fin, texte)] ; blocs : [(début, fin)] en secondes.
    Renvoie des dict start/end/text/words et le nombre de segments laissés tels quels.
    """
    import whisperx

    modele, meta = alignement
    guide = _Guide(modele, meta, guider, ecoute)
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
        guide.debut, guide.approche = a, approche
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
    Sans succès, un second essai se limite à FENETRE_COURTE après la fin Whisper : la fenêtre
    large contient souvent la réplique suivante, sur laquelle le réalignement retombe
    (« ¿Investigación de qué? » tirée sur « De esto de la cadena… »).
    """
    for marge in (FENETRE, FENETRE_COURTE):
        essai = _realigner_seule(segment, audio, guide, meta, appareil, marge)
        if essai and essai["accord"] >= segment["accord"] + (-0.1 if trop_tot else 0.1):
            return essai | ({"fenetre_courte": True} if marge == FENETRE_COURTE else {})
    return None


FENETRE_COURTE = 0.5  # s : second essai de la seconde chance


def _realigner_seule(segment, audio, guide, meta, appareil, marge):
    import whisperx

    debut = max(0.0, segment["whisper"][0] - AVANCE_MAX)
    fin = min(len(audio) / TAUX, segment["whisper"][1] + marge)
    guide.debut, guide.approche = debut, False
    mots = whisperx.align([{"start": debut, "end": fin, "text": segment["text"]}], guide, meta, audio,
                          appareil, return_char_alignments=False)["word_segments"]
    debuts = [m["start"] for m in mots if m.get("start") is not None]
    fins = [m["end"] for m in mots if m.get("end") is not None]
    if not debuts or not fins or max(fins) <= min(debuts):
        return None
    a, b = min(debuts), max(fins)
    entendu = guide.texte_entendu(a - debut - 0.2, b - debut + 0.2, fin - debut)
    return {**segment, "start": a, "end": b, "words": mots, "entendu": entendu,
            "accord": accord(segment["text"], entendu), "seconde_chance": True}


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
# Un murmure (« Por dos. ») échappe à Silero mais suit de près une vraie parole. Les
# hallucinations proches d'un dialogue sont presque toujours d'un seul mot (« Gracias. »).
VOISINAGE = 1.0      # s : distance maximale à une parole Silero pour garder un murmure
MOTS_MURMURE = 2     # nombre de mots minimal d'un murmure gardé
# Les deux modèles hallucinent parfois la même chose sur la musique (« ¿Qué pasa? », « y ») :
# la confirmation ne protège que si wav2vec2 entend au moins un peu le texte.
SEUIL_CONFIRME = 0.4
# Réplique courte tirée loin de sa place Whisper par l'alignement, sur un bruit voisin
# (« ¡Ven! » +29 s sur des pas, « Gracias. » −29 s) : retirée si wav2vec2 l'entend mal.
DERIVE_MAX = 10.0    # s entre le début aligné et la fin Whisper
# Whisper est souvent en avance, rarement en retard : une réplique tirée avant son début
# Whisper est suspecte plus tôt (« Gracias. » de fin de bloc tiré 4,7 s en arrière).
RECUL_MAX = 3.0
# « Gracias. » seul est l'hallucination favorite de Whisper (bruit, fin de bloc) : sur le film,
# les vrais sont entendus par wav2vec2 (accord ≥ 0,93), les faux jamais (≤ 0,5).
SEUIL_GRACIAS = 0.7
MOTS_DERIVE = 2      # nombre de mots au plus


def _formule(texte):
    propre = re.sub(r"[^a-zñ ]", "", unicodedata.normalize("NFD", texte.casefold()).replace("\u0301", ""))
    propre = " ".join(propre.split())
    return any(propre.startswith(h) or propre == h for h in HALLUCINATIONS)


def _derivee(s):
    w = s.get("whisper")
    # Hors de la plage Whisper, qui peut durer 15 s (« ¿Qué hace? », réelle, en fin de plage).
    return bool(w) and (s["start"] - w[1] > DERIVE_MAX or w[0] - s["start"] > RECUL_MAX) and s.get("accord", 1.0) <= SEUIL_SILENCE \
        and not any(c.isdigit() for c in s["text"]) \
        and len([m for m in s["text"].split() if _lettres(m)]) <= MOTS_DERIVE


def rogner(segments, zones, avant=0.15, apres=0.25):
    """Ramener chaque sous-titre sur la parole qu'il couvre, sans jamais l'allonger.

    Le début ne recule pas avant la première zone de parole touchée (moins `avant`),
    la fin ne dépasse pas la dernière (plus `apres`).

    Un segment qui ne touche aucune parole Silero est retiré si wav2vec2 ne l'entend pas
    non plus (musique, bruit : hallucination de Whisper), sauf s'il contient des chiffres,
    que wav2vec2 ne sait pas comparer, si les deux modèles de l'hybride l'ont transcrit (et que
    l'accord atteint SEUIL_CONFIRME), ou
    s'il a au moins MOTS_MURMURE mots à moins de VOISINAGE s d'une parole (murmure).
    Sans alignement (pas d'accord), il est gardé.
    Une réplique courte et mal entendue tirée à plus de DERIVE_MAX s de sa place Whisper
    est retirée, parole ou non.
    Renvoie les segments et les textes retirés.
    """
    sortie, retires = [], []
    for s in segments:
        a, b = s["start"], s["end"]
        touchees = [(c, d) for c, d in zones if d > a and c < b]
        if _formule(s["text"]) or _derivee(s) or \
                (_lettres(s["text"]) in ("gracias", "muchasgracias") and s.get("accord", 1.0) < SEUIL_GRACIAS):
            retires.append(s["text"])
            continue
        if not touchees:
            # Confirmée par les deux modèles de l'hybride : réelle, même murmurée.
            murmure = len([m for m in s["text"].split() if _lettres(m)]) >= MOTS_MURMURE and \
                any(c - VOISINAGE <= b and a <= d + VOISINAGE for c, d in zones)
            if s.get("accord", 1.0) < SEUIL_SILENCE and not murmure \
                    and not (s.get("confirme") and s.get("accord", 1.0) >= SEUIL_CONFIRME) \
                    and not any(c.isdigit() for c in s["text"]):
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


CHEVAUCHEMENT = 0.5   # part d'une réplique posée sur une autre au-delà de laquelle elle est mal placée
SEUIL_VOISINE = 0.8   # accord d'une voisine jugée bien placée
# Ou tirée loin de sa place Whisper (« Vamos a entrar » +5,7 s, sur le début de la réplique suivante).
ECART_REPLACE = 1.5   # s entre le début aligné et le début Whisper
FENETRE_REPLACE = 5.0 # s : une place Whisper plus longue n'est pas assez précise pour y revenir


def ramener_sur_whisper(segments, loin=True):
    """Remettre à sa place Whisper une réplique mal entendue posée sur une voisine bien entendue.

    « ¿De qué? » finissait sur « Del dinero… » (accord 0,97), affiché 0,07 s, alors que sa place
    Whisper tombait dans le silence entre les deux répliques. De même pour une réplique mal
    entendue tirée à plus de ECART_REPLACE s de sa place, si `loin` : pas pour le second modèle de
    l'hybride, dont les heures Whisper sont souvent fausses de plusieurs secondes (« De nada »
    perdu). Seulement si cette place est libre.
    """
    sortie = list(segments)
    for i, s in enumerate(sortie):
        w = s.get("whisper")
        if not w or w[1] <= w[0] or s.get("accord", 1.0) >= SEUIL_REPRISE:
            continue
        duree = max(s["end"] - s["start"], 1e-3)
        posee = any(j != i and o.get("accord", 0) >= SEUIL_VOISINE
                    and (min(s["end"], o["end"]) - max(s["start"], o["start"])) / duree > CHEVAUCHEMENT
                    for j, o in enumerate(sortie))
        eloignee = loin and abs(s["start"] - w[0]) > ECART_REPLACE and w[1] - w[0] <= FENETRE_REPLACE
        libre = not any(j != i and o["start"] < w[1] and w[0] < o["end"] for j, o in enumerate(sortie))
        if (posee or eloignee) and libre:
            sortie[i] = {k: v for k, v in s.items() if k != "words"} | {
                "start": w[0], "end": w[1], "replacee": True}
    return sorted(sortie, key=lambda s: s["start"])


def aligner_et_nettoyer(segments, blocs, audio, alignement, appareil="cpu", progression=None, ecoute=None,
                        approche=False):
    """Aligner, retirer les répétitions hallucinées, puis réaligner les blocs touchés.

    Une hallucination répétée (« ¿Qué te pasa si me la llevas? » ×4) occupe de la place
    pendant l'alignement du bloc : les vraies répliques sont tassées plus tôt. Une fois
    retirée, le bloc est réaligné sans elle.
    Renvoie (segments alignés, nombre laissés tels quels, textes retirés).
    """
    alignes, inchanges = aligner_par_blocs(segments, blocs, audio, alignement, appareil, progression,
                                           ecoute=ecoute, approche=approche)
    gardes, retires = retirer_doublons(alignes)
    if not retires:
        return ramener_sur_whisper(gardes, loin=not approche), inchanges, retires

    def bloc(debut):
        return next((k for k, (a, b) in enumerate(blocs) if a <= debut < b), len(blocs) - 1)

    retenus = {(round(s["whisper"][0], 3), s["text"]) for s in gardes}
    touches = {bloc(s["whisper"][0]) for s in alignes if (round(s["whisper"][0], 3), s["text"]) not in retenus}
    a_refaire = [(d, f, t) for d, f, t in segments if bloc(d) in touches and (round(d, 3), t) in retenus]
    refaits, _ = aligner_par_blocs(a_refaire, [blocs[k] for k in sorted(touches)], audio, alignement, appareil,
                                   ecoute=ecoute, approche=approche)
    sortie = [s for s in gardes if bloc(s["whisper"][0]) not in touches] + refaits
    return ramener_sur_whisper(sortie, loin=not approche), inchanges, retires
