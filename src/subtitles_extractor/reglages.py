"""Réglages d'une transcription, modèles présents sur le disque et temps de calcul estimés."""
from dataclasses import dataclass, field
import json
import os
from pathlib import Path

DOSSIER_MODELES = Path.home() / "Code" / "Models"
DOSSIER_WHISPER = DOSSIER_MODELES / "Whisper"
DOSSIER_WAV2VEC2 = DOSSIER_MODELES / "Wav2Vec2"
# Les modèles « base » de torchaudio (choix par défaut de WhisperX) sont rangés ici aussi.
os.environ.setdefault("TORCH_HOME", str(DOSSIER_WAV2VEC2 / "torch"))

MOTEURS = {
    "openvino-gpu": "OpenVINO · GPU Intel",
    "openvino-cpu": "OpenVINO · CPU",
    "faster-whisper": "faster-whisper · CPU",
}
MODELES = {  # taille → sous-dossier de DOSSIER_WHISPER, par famille de moteur
    "openvino": {"small": "whisper-small-ov", "medium": "whisper-medium-fp16-ov",
                 "large-v3": "whisper-large-v3-fp16-ov", "large-v3-turbo": "whisper-large-v3-turbo-fp16-ov"},
    "faster-whisper": {"small": "faster-whisper-small", "medium": "faster-whisper-medium",
                       "large-v3": "faster-whisper-large-v3", "large-v3-turbo": "faster-whisper-large-v3-turbo"},
}
LANGUES = {"es": "Espagnol", "fr": "Français", "en": "Anglais", "it": "Italien", "pt": "Portugais"}
# Grand modèle d'alignement téléchargé, par langue. Sans lui, WhisperX prend son modèle par défaut.
ALIGNEMENT_GRAND = {"es": "wav2vec2-large-xlsr-53-spanish"}
ALIGNEMENTS = {"grand": "wav2vec2 large (précis)", "base": "wav2vec2 base (≈ 3 × plus rapide)"}


def famille(moteur):
    return "faster-whisper" if moteur == "faster-whisper" else "openvino"


def tailles_disponibles(moteur):
    return [t for t, d in MODELES[famille(moteur)].items() if (DOSSIER_WHISPER / d).is_dir()]


def alignements_disponibles(langue):
    """« grand » seulement si son modèle est sur le disque ; « base » est téléchargé au besoin."""
    grand = ALIGNEMENT_GRAND.get(langue)
    return (["grand"] if grand and (DOSSIER_WAV2VEC2 / grand).is_dir() else []) + ["base"]


@dataclass
class Reglages:
    film: Path
    debut: float = 0.0             # secondes, dans le fichier
    duree: float | None = None     # None : jusqu'à la fin
    origine: float = 0.0           # heure du film au début du fichier (extrait WAV)
    piste: int = 0
    langue: str = "es"
    moteur: str = "openvino-gpu"
    taille: str = "large-v3"
    second: str | None = None      # taille d'un second modèle Whisper (hybride), même moteur
    reprise_boucles: bool = True
    alignement: str | None = "grand"  # "grand", "base" ou None (étape désactivée)
    rognage: bool = True
    oublis: bool = True               # retrouver les répliques oubliées (alignement et rognage requis)
    mise_en_forme: bool = True
    sortie: Path | None = None
    modele_whisper: Path | None = field(default=None, repr=False)  # dossier imposé (ligne de commande)

    def dossier_whisper(self, taille=None):
        if taille:  # Second modèle de l'hybride.
            return DOSSIER_WHISPER / MODELES[famille(self.moteur)][taille]
        return self.modele_whisper or DOSSIER_WHISPER / MODELES[famille(self.moteur)][self.taille]

    def hybride(self):
        """Le second modèle n'a de sens qu'avec l'alignement : wav2vec2 arbitre entre les deux."""
        return bool(self.second and self.alignement and self.second != self.taille)

    def oublis_actifs(self):
        """Il faut wav2vec2 pour confirmer une réplique retrouvée, et Silero pour trouver la parole."""
        return bool(self.oublis and self.alignement and self.rognage)

    def modele_alignement(self):
        """Dossier du grand modèle, ou None pour le modèle par défaut de WhisperX."""
        if self.alignement == "grand" and self.langue in ALIGNEMENT_GRAND:
            return str(DOSSIER_WAV2VEC2 / ALIGNEMENT_GRAND[self.langue])
        return None

    def etiquette(self):
        """Résumé des réglages, repris dans le nom du SRT pour comparer plusieurs essais."""
        moteur = {"openvino-gpu": "gpu", "openvino-cpu": "cpu", "faster-whisper": "fw"}[self.moteur]
        morceaux = [f"{self.taille}{f'+{self.second}' if self.hybride() else ''}-{moteur}"]
        if not self.reprise_boucles:
            morceaux.append("sans-reprise")
        morceaux.append(f"align-{self.alignement}" if self.alignement else "sans-align")
        if not self.rognage:
            morceaux.append("sans-rognage")
        elif self.alignement and not self.oublis:
            morceaux.append("sans-oublis")
        if not self.mise_en_forme:
            morceaux.append("brut")
        return "_".join(morceaux)

    def chemin_sortie(self):
        if self.sortie:
            return self.sortie
        passage = "" if not self.debut and self.duree is None else \
            f".{int(self.debut)}s-{'fin' if self.duree is None else f'{int(self.debut + self.duree)}s'}"
        return self.film.with_name(f"{self.film.stem}{passage}.{self.etiquette()}.{self.langue}.srt")


# ---------------------------------------------------------------- temps de calcul
# (secondes de chargement, secondes de calcul par seconde d'audio, mesuré sur ce PC ?)
# Les valeurs mesurées viennent des essais sur l'extrait de 10 min (Intel Arc, 18 cœurs).
VITESSES = {
    "transcription|openvino-gpu|large-v3": (18, 0.255, True),
    "transcription|openvino-gpu|medium": (10, 0.24, True),
    "transcription|openvino-gpu|large-v3-turbo": (15, 0.12, False),
    "transcription|openvino-gpu|small": (5, 0.08, False),
    "transcription|openvino-cpu|large-v3": (15, 2.0, False),
    "transcription|openvino-cpu|large-v3-turbo": (12, 0.8, False),
    "transcription|openvino-cpu|medium": (8, 0.9, False),
    "transcription|openvino-cpu|small": (3, 0.3, False),
    "transcription|faster-whisper|large-v3": (20, 1.5, False),
    "transcription|faster-whisper|large-v3-turbo": (15, 0.6, False),
    "transcription|faster-whisper|medium": (10, 0.6, False),
    "transcription|faster-whisper|small": (4, 0.25, False),
    "alignement|grand": (15, 0.45, True),  # guidé + seconde chance
    "alignement|base": (5, 0.16, False),
    "rognage": (1, 0.004, True),
    "oublis": (40, 0.035, False),  # Whisper rechargé, puis quelques secondes par zone libre
    "mise_en_forme": (0, 0.0005, True),
}
PART_ALIGNEMENT_SECOND = 0.5  # alignement du second modèle, rapporté à celui du premier
REPRISE_BOUCLES = 0.15  # part de la transcription refaite en moyenne (5 boucles en 10 min)
FICHIER_VITESSES = Path.home() / ".subtitles-extractor" / "vitesses.json"


def _mesures():
    try:
        return json.loads(FICHIER_VITESSES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def vitesse(cle):
    """(chargement, calcul par seconde d'audio, mesuré ?) : la dernière mesure locale prime."""
    mesure = _mesures().get(cle)
    if mesure:
        return mesure[0], mesure[1], True
    return VITESSES.get(cle, (10, 1.0, False))


def enregistrer_vitesse(cle, chargement, calcul, duree_audio):
    """Mémoriser la vitesse réelle d'une étape (moyenne glissante sur les essais)."""
    if duree_audio < 30:
        return  # Trop court pour être représentatif.
    mesures = _mesures()
    nouveau = [chargement, calcul / duree_audio]
    if cle in mesures:
        nouveau = [0.5 * a + 0.5 * b for a, b in zip(mesures[cle], nouveau)]
    mesures[cle] = nouveau
    FICHIER_VITESSES.parent.mkdir(parents=True, exist_ok=True)
    FICHIER_VITESSES.write_text(json.dumps(mesures, indent=2), encoding="utf-8")


def cles_etapes(r):
    return {
        "transcription": f"transcription|{r.moteur}|{r.taille}",
        "second_modele": f"transcription|{r.moteur}|{r.second}",
        "alignement": f"alignement|{r.alignement}",
        "rognage": "rognage",
        "oublis": "oublis",
        "mise_en_forme": "mise_en_forme",
    }


def estimer(r, duree_audio):
    """[(étape, secondes estimées, mesuré ?)] pour les étapes actives des réglages."""
    cles = cles_etapes(r)
    sortie = []
    charge, taux, mesure = vitesse(cles["transcription"])
    transcription = charge + taux * duree_audio
    sortie.append(("transcription", transcription, mesure))
    sortie.append(("reprise_boucles", REPRISE_BOUCLES * taux * duree_audio if r.reprise_boucles else 0, False))
    for etape, active in [("alignement", r.alignement), ("rognage", r.rognage),
                          ("oublis", r.oublis_actifs()), ("mise_en_forme", r.mise_en_forme)]:
        charge, taux, mesure = vitesse(cles[etape]) if active else (0, 0, True)
        sortie.append((etape, charge + taux * duree_audio, mesure))
    # Hybride : la seconde transcription tourne sur le GPU pendant l'alignement de la première
    # (CPU) ; ne compte que ce qui dépasse, plus l'alignement du second, allégé par l'écoute
    # commune de wav2vec2 (environ la moitié d'un alignement).
    if r.hybride():
        charge, taux, mesure = vitesse(cles["second_modele"])
        charge_al, taux_alignement, mesure_alignement = vitesse(cles["alignement"])
        reprise = REPRISE_BOUCLES * taux if r.reprise_boucles else 0
        transcription_second = charge + (taux + reprise) * duree_audio
        alignement_premier = charge_al + taux_alignement * duree_audio
        sortie.append(("second_modele", max(0.0, transcription_second - alignement_premier)
                       + PART_ALIGNEMENT_SECOND * taux_alignement * duree_audio, mesure and mesure_alignement))
    else:
        sortie.append(("second_modele", 0, True))
    return sortie
