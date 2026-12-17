"""Retrouver les répliques que Whisper a oubliées.

Whisper saute parfois une réplique entière (« Acá no es como afuera. », 1:03:11 de Los
delincuentes) : rien ne l'affiche, et ni l'alignement ni l'hybride ne peuvent la recréer.

Méthode, après le rognage :
1. portions de parole Silero sans aucun sous-titre (marge MARGE autour des répliques) ;
2. Whisper les retranscrit avec CONTEXTE s de chaque côté : seul sur la zone, il entend mal ;
3. morceaux qui tombent dans la zone (à DEBORD s près, ses heures sont approximatives),
   sans mots déjà affichés à côté (DEJA) ni formule, boucle ou « Gracias » seul ;
4. alignés seuls par wav2vec2 dans la zone, gardés s'il les entend (accord ≥ SEUIL). Les
   chiffres sont refusés : wav2vec2 les entend en lettres, l'accord ne vaut rien.

Sur le film complet : 130 zones, 2 répliques ajoutées (dont celle de 1:03:11). Des répliques
plausibles moins bien entendues sont laissées de côté : ici, une absence vaut mieux qu'un faux.
"""
from .alignement import _Guide, _formule, _lettres, _realigner_seule
from .audio import TAUX
from .transcription import boucle

CONTEXTE = 3.0   # s d'audio ajoutées de chaque côté de la zone pour Whisper
MARGE = 0.3      # s autour d'une réplique jugées couvertes
ZONE_MIN = 0.4   # s : durée minimale d'une portion de parole libre
REUNIR = 1.0     # s : deux portions plus proches (sans réplique entre elles) n'en font qu'une
DEBORD = 1.0     # s : un morceau Whisper peut déborder de la zone d'autant
VOISINS = 10.0   # s : répliques voisines pour reconnaître un texte déjà affiché
DEJA = 0.7       # part des mots déjà présents chez les voisines au-delà de laquelle on ignore
SEUIL = 0.6      # accord wav2vec2 minimal d'une réplique retrouvée


def mots_presents(cherche, texte):
    """Part des mots de `cherche` présents dans `texte` (comparer des lettres trouve tout partout)."""
    a = [_lettres(m) for m in cherche.split() if _lettres(m)]
    b = {_lettres(m) for m in texte.split()}
    return sum(m in b for m in a) / len(a) if a else 1.0


def zones_libres(segments, zones):
    """Portions des zones de parole (s) qui ne touchent aucune réplique."""
    occupe = sorted((s["start"] - MARGE, s["end"] + MARGE) for s in segments)
    portions = []
    for a, b in zones:
        for x, y in occupe:
            if y <= a or x >= b:
                continue
            if x > a:
                portions.append((a, x))
            a = max(a, y)
            if a >= b:
                break
        if a < b:
            portions.append((a, b))
    libres = []
    for a, b in sorted(portions):
        if libres and a - libres[-1][1] <= REUNIR and not any(libres[-1][1] < s["start"] < a for s in segments):
            libres[-1] = (libres[-1][0], b)
        else:
            libres.append((a, b))
    return [(a, b) for a, b in libres if b - a >= ZONE_MIN]


def retrouver(segments, zones, audio, decoder, alignement, langue, appareil="cpu", progression=None):
    """Répliques oubliées par Whisper. Renvoie (répliques à ajouter, nombre de zones examinées).

    decoder : fonction de transcription.charger_whisper ; alignement : (modèle, méta) wav2vec2.
    """
    modele, meta = alignement
    guide = _Guide(modele, meta, True)
    libres = zones_libres(segments, zones)
    duree = len(audio) / TAUX
    ajouts = []
    for a, b in libres:
        if progression:
            progression(min(b, duree))
        debut = max(0.0, a - CONTEXTE)
        morceaux = [(debut + x, debut + y, t.strip())
                    for x, y, t in decoder(audio[int(debut * TAUX):int((b + CONTEXTE) * TAUX)], langue)]
        if boucle(morceaux) is not None:
            continue
        texte = " ".join(t for x, y, t in morceaux if t and x < b + DEBORD and a - DEBORD < y).strip()
        if len(_lettres(texte)) < 3 or _formule(texte) or _lettres(texte) in ("gracias", "muchasgracias") \
                or any(c.isdigit() for c in texte):
            continue
        voisins = " ".join(s["text"] for s in segments if s["end"] > a - VOISINS and s["start"] < b + VOISINS)
        if voisins and mots_presents(texte, voisins) >= DEJA:
            continue
        essai = _realigner_seule({"text": texte, "whisper": (a, b), "accord": 0.0}, audio, guide, meta, appareil, MARGE)
        if essai and essai["accord"] >= SEUIL:
            ajouts.append({k: v for k, v in essai.items() if k != "seconde_chance"} | {"retrouvee": True})
    if progression:
        progression(duree)
    return ajouts, len(libres)
