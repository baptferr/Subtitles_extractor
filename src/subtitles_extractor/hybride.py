"""Transcription hybride : deux modèles Whisper (large-v3 et medium), wav2vec2 en arbitre.

Chaque transcription est d'abord alignée (alignement guidé + contrôle croisé), puis les deux
sont confrontées réplique par réplique, sur leurs positions alignées :
- même réplique dans les deux : on garde celle du modèle principal (large-v3) ;
- textes différents au même endroit : on garde celle que wav2vec2 entend nettement mieux ;
- réplique d'un seul modèle : gardée si wav2vec2 l'entend (rattrape un oubli), retirée sinon
  quand elle vient du second modèle ; une réplique du principal seul n'est retirée que si
  wav2vec2 ne l'entend presque pas (souvent une hallucination).
"""
from difflib import SequenceMatcher

from .alignement import _lettres

PRESENCE = 0.6     # part des lettres d'une réplique retrouvées dans l'autre : « même réplique »
MARGE = 0.25       # avance d'accord nécessaire pour préférer le texte du second modèle
AJOUT = 0.6        # accord minimal pour ajouter une réplique du second modèle seul
LETTRES_MIN = 6    # en dessous, l'accord n'est pas fiable : on ne décide rien sur une réplique
DEPLACEMENT = 15.0 # s : même réplique placée ailleurs par le principal (doublon à retirer)
ECART_POSITION = 0.5  # s : en deçà, deux positions de la même réplique sont jugées identiques
RETRAIT_MAX = 20   # au-delà, une réplique est rarement hallucinée : jamais retirée
RETRAIT = 0.25     # accord en dessous duquel une réplique du principal seul est retirée
# Le second place la réplique sur le début Whisper du principal, le principal l'a tirée plus loin :
# une avance d'accord moindre suffit pour reprendre la position du second (« No, no sabía nada. »).
ECART_WHISPER = 1.0   # s : écart du principal à son début Whisper jugé suspect
MARGE_WHISPER = 0.1


def _presence(cherche, texte):
    a, b = _lettres(cherche), _lettres(texte)
    if not a:
        return 1.0
    return sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()) / len(a)


def _chevauche(s, t, marge=0.3):
    return s["start"] < t["end"] + marge and t["start"] < s["end"] + marge


def fusionner(principal, second):
    """Fusionner deux listes de répliques alignées (dict start/end/text/accord).

    Renvoie la liste fusionnée triée et un compte rendu : [(décision, texte, heure)].
    """
    voisins = {i: [j for j, t in enumerate(second) if _chevauche(s, t)] for i, s in enumerate(principal)}
    # Une réplique du second est « couverte » si un voisin du principal contient son texte.
    couvert_second = set()
    couvert_principal = set()
    for i, s in enumerate(principal):
        texte_voisins = " ".join(second[j]["text"] for j in voisins[i])
        if voisins[i] and _presence(s["text"], texte_voisins) >= PRESENCE:
            couvert_principal.add(i)
        for j in voisins[i]:
            if _presence(second[j]["text"], s["text"]) >= PRESENCE:
                couvert_second.add(j)
    # Une réplique du second peut être couverte par plusieurs répliques du principal réunies.
    for j, t in enumerate(second):
        autour = " ".join(s["text"] for s in principal if _chevauche(s, t))
        if j not in couvert_second and autour and _presence(t["text"], autour) >= PRESENCE:
            couvert_second.add(j)

    garde = [True] * len(principal)
    ajouts, compte_rendu = [], []

    def doublons(t):
        """La même réplique, placée ailleurs par le principal : wav2vec2 a préféré la position
        du second (accord nettement meilleur), l'autre est un doublon mal placé."""
        for i, s in enumerate(principal):
            if garde[i] and not _chevauche(s, t, 0) and abs(s["start"] - t["start"]) <= DEPLACEMENT \
                    and _presence(s["text"], t["text"]) >= PRESENCE and _presence(t["text"], s["text"]) >= PRESENCE:
                garde[i] = False
                compte_rendu.append(("déplacée", s["text"], s["start"]))

    for j, t in enumerate(second):
        # Des chiffres : wav2vec2 les entend en toutes lettres, son avis ne vaut rien ici.
        if j in couvert_second or len(_lettres(t["text"])) < LETTRES_MIN or any(c.isdigit() for c in t["text"]):
            continue
        rivaux = [i for i, s in enumerate(principal) if _chevauche(s, t, 0) and i not in couvert_principal]
        if rivaux:  # Textes différents au même endroit : wav2vec2 tranche.
            meilleur = max(principal[i].get("accord", 0) for i in rivaux)
            if t.get("accord", 0) >= meilleur + MARGE:
                for i in rivaux:
                    garde[i] = False
                ajouts.append(t)
                doublons(t)
                compte_rendu.append(("remplace", f"{' / '.join(principal[i]['text'] for i in rivaux)} → {t['text']}", t["start"]))
        elif not any(_chevauche(s, t, 0) for s in principal) and t.get("accord", 0) >= AJOUT:
            ajouts.append(t)  # Oubli du principal, confirmé par wav2vec2.
            doublons(t)
            compte_rendu.append(("ajoutée", t["text"], t["start"]))

    for i, s in enumerate(principal):
        seul = not voisins[i] or i not in couvert_principal and not any(
            _presence(s["text"], second[j]["text"]) >= PRESENCE for j in voisins[i])
        if garde[i] and seul and 3 <= len(_lettres(s["text"])) <= RETRAIT_MAX and s.get("accord", 1) < RETRAIT \
                and not any(_chevauche(s, t, 0) for t in ajouts):
            garde[i] = False
            compte_rendu.append(("retirée", s["text"], s["start"]))

    # Répliques présentes dans les deux : confirmées (une réplique réelle mais murmurée, que
    # Silero ne détecte pas, ne sera pas retirée au rognage) ; et si le second les place
    # ailleurs, là où wav2vec2 les entend nettement mieux, on reprend sa position.
    gardes = []
    for i, s in enumerate(principal):
        if not garde[i]:
            continue
        jumeaux = [t for t in second if abs(t["start"] - s["start"]) <= DEPLACEMENT
                   and _presence(s["text"], t["text"]) >= PRESENCE and _presence(t["text"], s["text"]) >= PRESENCE]
        if not jumeaux:
            gardes.append(s)
            continue
        t = min(jumeaux, key=lambda t: abs(t["start"] - s["start"]))
        s = {**s, "confirme": True}
        w = s.get("whisper")
        sur_whisper = bool(w) and abs(s["start"] - w[0]) > ECART_WHISPER and abs(t["start"] - w[0]) <= ECART_POSITION
        marge = MARGE_WHISPER if sur_whisper else MARGE
        if abs(t["start"] - s["start"]) > ECART_POSITION and t.get("accord", 0) >= s.get("accord", 0) + marge \
                and len(_lettres(s["text"])) >= LETTRES_MIN:
            compte_rendu.append(("recalée", f"{s['text']} ({t['start'] - s['start']:+.1f} s)", s["start"]))
            s = {k: v for k, v in s.items() if k != "words"}  # Mots du principal : plus à leur place.
            s.update(start=t["start"], end=t["end"], accord=t["accord"])
        gardes.append(s)

    fusion = gardes + ajouts
    return sorted(fusion, key=lambda s: s["start"]), sorted(compte_rendu, key=lambda c: c[2])
