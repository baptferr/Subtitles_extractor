"""Sous-titres finaux : découpage par mots, lignes, durées de lecture, et écriture SRT."""

CAR_LIGNE = 42     # caractères par ligne
LIGNES = 2
DUREE_MAX = 7.0    # secondes à l'écran au plus
DUREE_MIN = 1.0
CAR_SECONDE = 17   # vitesse de lecture visée
ECART = 0.08       # au moins deux images entre deux sous-titres
ENCHAINEMENT = 0.5 # s : deux répliques brèves ne partagent l'écran que si elles s'enchaînent


def _temps_mots(segment):
    """Mots du segment avec un début et une fin, interpolés quand l'alignement n'en a pas
    (nombres, symboles), et bornés au segment (déjà rogné)."""
    mots = segment.get("words") or [{"word": m} for m in segment["text"].split()]
    a, b = segment["start"], segment["end"]
    connus = [(i, m["start"], m["end"]) for i, m in enumerate(mots)
              if m.get("start") is not None and m.get("end") is not None]
    sortie = []
    for i, m in enumerate(mots):
        avant = max((c for c in connus if c[0] < i), default=(-1, a, a), key=lambda c: c[0])
        apres = min((c for c in connus if c[0] > i), default=(len(mots), b, b), key=lambda c: c[0])
        if m.get("start") is not None and m.get("end") is not None:
            debut, fin = m["start"], m["end"]
        else:  # Répartir l'intervalle libre entre les mots non alignés voisins.
            pas = (apres[1] - avant[2]) / (apres[0] - avant[0])
            debut = avant[2] + pas * (i - avant[0] - 1)
            fin = debut + pas
        debut, fin = min(max(debut, a), b), min(max(fin, a), b)
        # L'alignement CTC étire parfois un mot sur un bruit ou une musique voisine.
        # Un premier mot trop long commence trop tôt ; les autres finissent trop tard.
        limite = 0.4 + 0.1 * len(m["word"])
        # Un mot seul est premier et dernier : Whisper départage (Vení étirée de 31:11 à 31:22).
        if fin - debut > limite:
            seul = len(mots) == 1 and segment.get("whisper")
            if seul and abs(debut - seul[0]) <= abs(fin - seul[1]):
                fin = debut + limite
            elif i == 0:
                debut = fin - limite
            else:
                fin = debut + limite
        sortie.append((debut, fin, m["word"]))
    return sortie


def _couper_lignes(texte):
    """Une ou deux lignes ; coupe à l'espace le plus proche du milieu, après ponctuation si possible."""
    if len(texte) <= CAR_LIGNE:
        return texte
    espaces = [i for i, c in enumerate(texte) if c == " "]
    if not espaces:
        return texte

    def cout(i):
        ponctuation = texte[i - 1] in ",.;:!?…" if i else False
        trop_long = max(i, len(texte) - i - 1) > CAR_LIGNE
        return (trop_long, not ponctuation, abs(len(texte) / 2 - i))

    i = min(espaces, key=cout)
    return texte[:i] + "\n" + texte[i + 1:]


def _decouper(mots):
    """Grouper les mots en sous-titres de LIGNES × CAR_LIGNE caractères et DUREE_MAX secondes au plus,
    en coupant de préférence après une ponctuation."""
    groupes, courant = [], []
    for mot in mots:
        essai = courant + [mot]
        texte = " ".join(m[2] for m in essai)
        if courant and (len(texte) > LIGNES * CAR_LIGNE or essai[-1][1] - essai[0][0] > DUREE_MAX):
            # Reculer jusqu'à la dernière ponctuation du groupe courant, si elle est assez loin.
            coupe = max((k + 1 for k, m in enumerate(courant) if m[2][-1:] in ",.;:!?…"), default=0)
            # Pas de ponctuation (coupe nulle), ou trop tôt : couper avant le nouveau mot. Sans le
            # test de nullité, un mot seul suivi d'un mot à plus de DUREE_MAX donnait un groupe vide.
            if coupe == 0 or coupe < len(courant) // 2:
                coupe = len(courant)
            groupes.append(courant[:coupe])
            courant = courant[coupe:]
        courant.append(mot)
    if courant:
        groupes.append(courant)
    return groupes


def mettre_en_forme(segments):
    """Sous-titres finaux : découpage par mots, deux lignes au plus, durée lisible, écart minimal.

    La fin peut être prolongée dans le silence qui suit pour laisser le temps de lire
    (DUREE_MIN, CAR_SECONDE), jamais au-delà du sous-titre suivant ni de DUREE_MAX.
    """
    blocs = []
    for segment in segments:
        for groupe in _decouper(_temps_mots(segment)):
            texte = " ".join(m[2] for m in groupe)
            blocs.append({"start": groupe[0][0], "end": max(groupe[-1][1], groupe[0][0] + 0.2),
                          "text": _couper_lignes(texte)})
    blocs.sort(key=lambda s: s["start"])
    _caler(blocs)
    # Répliques rapides : un sous-titre trop bref pour être lu partage l'écran avec le
    # suivant, une ligne chacun, s'ils tiennent tous deux sur une ligne.
    fusionnes = []
    for bloc in blocs:
        precedent = fusionnes[-1] if fusionnes else None
        if (precedent and precedent["end"] - precedent["start"] < DUREE_MIN
                and "\n" not in precedent["text"] and "\n" not in bloc["text"]
                and bloc["start"] - precedent["end"] <= ENCHAINEMENT
                and bloc["end"] - precedent["start"] <= DUREE_MAX):
            precedent["text"] += "\n" + bloc["text"]
            precedent["end"] = bloc["end"]
        else:
            fusionnes.append(dict(bloc))
    _caler(fusionnes)
    return [b for b in fusionnes if b["end"] > b["start"]]


def _caler(blocs):
    """Durée de lecture, DUREE_MAX et écart avec le suivant, sans chevauchement."""
    for i, bloc in enumerate(blocs):
        lisible = max(DUREE_MIN, len(bloc["text"]) / CAR_SECONDE)
        fin = min(max(bloc["end"], bloc["start"] + lisible), bloc["start"] + DUREE_MAX)
        if i + 1 < len(blocs):
            suivant = blocs[i + 1]["start"]
            fin = min(fin, suivant - ECART)
            if fin <= bloc["start"]:  # Trop serrés pour l'écart : se toucher sans se chevaucher.
                fin = suivant
        bloc["end"] = fin




def horodatage(ms):
    h, reste = divmod(ms, 3600000)
    m, reste = divmod(reste, 60000)
    s, ms = divmod(reste, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def srt(sous_titres, origine=0.0):
    """Texte SRT ; `origine` (s) est l'heure du film au début de l'audio transcrit."""
    blocs = []
    for s in sous_titres:
        a, b = round((origine + s["start"]) * 1000), round((origine + s["end"]) * 1000)
        if b > a and s["text"].strip():
            blocs.append(f"{len(blocs) + 1}\n{horodatage(a)} --> {horodatage(b)}\n{s['text'].strip()}\n\n")
    return "".join(blocs)
