"""Compare les transcriptions d’un extrait ou génère les sous-titres du film entier."""
import argparse
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter


# À personnaliser : nom affiché → nom du sous-dossier sur le disque.
DOSSIER_MODELES = Path.home() / "Code" / "Models" / "Whisper"
MODELES_FW = {
    "small": "faster-whisper-small",
}
MODELES_OV = {
    "small": "whisper-small-ov",
    "medium": "whisper-medium-fp16-ov",
    "large (v3)": "whisper-large-v3-fp16-ov",
    "large-turbo (v3)": "whisper-large-v3-turbo-fp16-ov",
}
LANGUES = {"fr": "Français", "en": "Anglais", "es": "Espagnol", "it": "Italien", "pt": "Portugais"}
MOTEURS = {"FW-CPU": "faster-whisper CPU", "CPU": "OpenVINO CPU", "GPU": "OpenVINO GPU"}


def heure(valeur):
    m = re.fullmatch(r"(\d+):([0-5]\d):([0-5]\d)", valeur)
    if not m:
        raise argparse.ArgumentTypeError("Utilise HH:MM:SS, par exemple 00:25:30.")
    h, minutes, s = map(int, m.groups())
    return 3600 * h + 60 * minutes + s


def duree_film(film):
    """Durée du conteneur en secondes. PyAV est installé avec faster-whisper."""
    try:
        import av
    except ImportError:
        sonde = shutil.which("ffprobe")
        if not sonde:
            raise ValueError("Installe PyAV avec python -m pip install av.")
        proc = subprocess.run([sonde, "-v", "error", "-show_entries", "format=duration",
                               "-of", "default=nw=1:nk=1", str(film)], capture_output=True, text=True)
        if proc.returncode:
            raise ValueError(proc.stderr.strip())
        total = float(proc.stdout.strip())
    else:
        with av.open(str(film)) as media:
            if media.duration is None:
                raise ValueError("La durée du film est absente de ses métadonnées.")
            total = media.duration / av.time_base
    if not 0 < total < float("inf"):
        raise ValueError("Impossible de déterminer une durée de film positive.")
    return total


def intervalle(total, debut, duree):
    if not 0 <= debut < total:
        raise ValueError("Le début doit précéder la fin du film.")
    if duree <= 0:
        raise ValueError("La durée demandée doit être supérieure à zéro.")
    return min(duree, total - debut)


def stamp(ms):
    h, reste = divmod(ms, 3600000)
    m, reste = divmod(reste, 60000)
    s, ms = divmod(reste, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def choisir(args):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    fenetre = tk.Tk()
    fenetre.withdraw()
    try:
        if args.film is None:
            nom = filedialog.askopenfilename(parent=fenetre, title="Choisir le film à transcrire",
                                             filetypes=[("Films", "*.mp4 *.mkv *.avi *.mov *.m4v *.webm *.ts"),
                                                        ("Tous les fichiers", "*.*")])
            if not nom:
                return False
            args.film = Path(nom)
        try:
            total = duree_film(args.film)
        except (ValueError, OSError) as exc:
            messagebox.showerror("Lecture du film", str(exc), parent=fenetre)
            return False
        fenetre.title("Transcription du film")
        cadre = ttk.Frame(fenetre, padding=16)
        cadre.pack(fill="both", expand=True)
        ttk.Label(cadre, text=args.film.name, wraplength=480).grid(row=0, columnspan=2, sticky="w")
        ttk.Label(cadre, text=f"Durée du film : {stamp(round(total * 1000))}").grid(row=1, columnspan=2, sticky="w")
        panneau = ttk.Frame(cadre)
        panneau.grid(row=2, columnspan=2, sticky="ew", pady=6)
        mode = tk.StringVar(value="extrait")
        ttk.Radiobutton(panneau, text="Comparer sur un extrait", variable=mode,
                        value="extrait").grid(row=0, columnspan=2, sticky="w")
        ttk.Radiobutton(panneau, text="Transcrire le film entier", variable=mode,
                        value="film").grid(row=1, columnspan=2, sticky="w")
        champs_temps = []
        debut = tk.StringVar(value=stamp((args.debut or 0) * 1000).split(",")[0])
        duree = tk.StringVar(value=stamp(args.duree * 1000).split(",")[0])
        for ligne, (libelle, variable) in enumerate([("Début (HH:MM:SS)", debut),
                                                      ("Durée (HH:MM:SS)", duree)], 2):
            ttk.Label(panneau, text=libelle).grid(row=ligne, column=0, sticky="w", pady=5)
            champ = ttk.Entry(panneau, textvariable=variable, width=15)
            champ.grid(row=ligne, column=1, sticky="w")
            champs_temps.append(champ)
        ttk.Label(cadre, text="Moteur").grid(row=4, column=0, sticky="w", pady=(10, 0))
        ttk.Label(cadre, text="Modèle").grid(row=4, column=1, sticky="w", pady=(10, 0))
        lignes = {}
        for ligne, (code, libelle) in enumerate(MOTEURS.items(), start=5):
            catalogue = MODELES_FW if code == "FW-CPU" else MODELES_OV
            options = {nom: DOSSIER_MODELES / dossier for nom, dossier in catalogue.items()}
            actuel = args.modeles[code]
            nom_actuel = next((nom for nom, chemin in options.items() if chemin == Path(actuel)), None)
            if nom_actuel is None:
                nom_actuel = str(actuel)
                options[nom_actuel] = actuel
            actif = tk.BooleanVar(value=code in args.appareils)
            nom_modele = tk.StringVar(value=nom_actuel)
            ttk.Checkbutton(cadre, text=libelle, variable=actif).grid(row=ligne, column=0, sticky="w")
            menu = ttk.Combobox(cadre, textvariable=nom_modele, values=list(options), state="readonly")
            menu.grid(row=ligne, column=1, sticky="ew")
            lignes[code] = (actif, nom_modele, options, menu)

        langue = tk.StringVar(value=args.langue_film)
        ttk.Label(cadre, text="Langue du film").grid(row=8, column=0, sticky="w")
        ttk.Combobox(cadre, textvariable=langue, values=list(LANGUES), state="readonly",
                     width=8).grid(row=8, column=1, sticky="w")
        groupe = ttk.LabelFrame(cadre, text="Langues des sous-titres")
        groupe.grid(row=9, columnspan=2, sticky="ew", pady=6)
        cibles = {}
        for colonne, (code, nom) in enumerate(LANGUES.items()):
            coche = tk.BooleanVar(value=code in (args.sous_titres or [args.langue_film]))
            ttk.Checkbutton(groupe, text=nom, variable=coche).grid(row=0, column=colonne)
            cibles[code] = coche
        precedente = langue.get()

        def changer_langue(*_):
            nonlocal precedente
            # Si seul l'original était demandé, suivre la nouvelle langue du film.
            if [code for code, case in cibles.items() if case.get()] == [precedente]:
                cibles[precedente].set(False)
                cibles[langue.get()].set(True)
            precedente = langue.get()

        apercu = tk.StringVar()
        ttk.Label(cadre, textvariable=apercu, wraplength=480).grid(row=10, columnspan=2, sticky="w", pady=6)
        lancer = ttk.Button(cadre, text="Lancer la comparaison")
        selection = []

        def valider(*_):
            entier = mode.get() == "film"
            for champ in champs_temps:
                champ.state(["disabled"] if entier else ["!disabled"])
            lancer.configure(text="Transcrire le film" if entier else "Lancer la comparaison")
            retenus = {}
            for code, (actif, nom_modele, options, menu) in lignes.items():
                menu.configure(state="readonly" if actif.get() else "disabled")
                if actif.get():
                    retenus[code] = options[nom_modele.get()]
            try:
                if entier:
                    depart, retenue = 0, None  # FFmpeg lira la piste jusqu’à sa fin.
                    resume = "Film entier depuis 00:00:00"
                else:
                    depart = heure(debut.get().strip())
                    retenue = intervalle(total, depart, heure(duree.get().strip()))
                    resume = f"Fin du passage : {stamp(round((depart + retenue) * 1000))}"
                    if retenue >= total - depart:
                        resume += " (fin du film)"
                if not any(case.get() for case in cibles.values()):
                    raise ValueError("Coche au moins une langue de sous-titres.")
                if not retenus:
                    raise ValueError("Coche au moins un moteur.")
                for code, modele in retenus.items():
                    # Les modèles du catalogue sont locaux. Un identifiant FW passé en CLI reste accepté.
                    if isinstance(modele, Path) and not modele.is_dir():
                        raise ValueError(f"{MOTEURS[code]} : dossier introuvable — {modele}")
            except (ValueError, argparse.ArgumentTypeError) as exc:
                apercu.set(str(exc))
                lancer.state(["disabled"])
                return None
            apercu.set(resume)
            lancer.state(["!disabled"])
            return depart, retenue, retenus

        def confirmer():
            valeurs = valider()
            if valeurs is not None:
                selection.append(valeurs)
                fenetre.quit()

        lancer.configure(command=confirmer)
        lancer.grid(row=11, column=0, sticky="w", padx=(0, 10))
        ttk.Button(cadre, text="Annuler", command=fenetre.quit).grid(row=11, column=1)
        for actif, nom_modele, _, _menu in lignes.values():
            actif.trace_add("write", valider)
            nom_modele.trace_add("write", valider)
        langue.trace_add("write", changer_langue)
        for case in cibles.values():
            case.trace_add("write", valider)
        mode.trace_add("write", valider)
        debut.trace_add("write", valider)
        duree.trace_add("write", valider)
        valider()
        fenetre.protocol("WM_DELETE_WINDOW", fenetre.quit)
        fenetre.deiconify()
        fenetre.mainloop()
        if selection:
            args.debut, args.duree, args.modeles = selection[0]
            args.appareils = list(args.modeles)
            args.langue_film = langue.get()
            args.sous_titres = [code for code, case in cibles.items() if case.get()]
        return bool(selection)
    finally:
        fenetre.destroy()


def extraire(film, debut, duree, piste):
    import numpy as np
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    limite = [] if duree is None else ["-t", str(duree)]
    commande = [ffmpeg, "-nostdin", "-v", "error", "-ss", str(debut), "-i", str(film),
                *limite, "-map", f"0:a:{piste}", "-ac", "1", "-ar", "16000",
                "-f", "f32le", "pipe:1"]
    proc = subprocess.run(commande, capture_output=True)
    if proc.returncode:
        raise ValueError(proc.stderr.decode(errors="replace").strip())
    audio = np.frombuffer(proc.stdout, dtype="<f4")
    if not audio.size:
        raise ValueError("Extrait vide. Vérifie le début et la piste audio.")
    return audio


def segments_openvino(resultat):
    chunks = resultat.chunks or []
    if chunks and isinstance(chunks[0], (list, tuple)):
        chunks = chunks[0]
    return [(chunk.start_ts, chunk.end_ts, chunk.text) for chunk in chunks]


def srt(segments, debut, duree):
    blocs = []
    for i, (depart, fin, texte) in enumerate(segments):
        texte = texte.strip()
        if not texte:
            continue
        a = max(0, round(depart * 1000))
        if fin is None or fin < 0:
            fin = segments[i + 1][0] if i + 1 < len(segments) else duree
        b = min(round(duree * 1000), max(a + 1, round(fin * 1000)))
        if b > a:
            blocs.append(f"{len(blocs)+1}\n{stamp(debut*1000+a)} --> {stamp(debut*1000+b)}\n{texte}\n\n")
    return "".join(blocs)


class Progression:
    def __init__(self, appareil, depart, duree):
        self.appareil = appareil
        self.depart = depart
        self.duree = duree
        self.palier = 0
        print(f"{appareil} | transcription de {duree:.1f} s d’audio", flush=True)

    def actualiser(self, position):
        position = min(max(position, 0), self.duree)
        palier = int(20 * position / self.duree)
        if palier <= self.palier or palier >= 20:
            return  # Le code appelant annonce déjà 100 % au retour du moteur.
        self.palier = palier
        repere = stamp(round((self.depart + position) * 1000))
        print(f"{self.appareil} | seuil {palier * 5} % | audio {position:.1f} / "
              f"{self.duree:.1f} s | film {repere}", flush=True)


def blocs_audio(audio):
    """Privilégier un creux sonore près de la frontière, sans perdre d’échantillons."""
    import numpy as np
    taux = 16000
    taille = max(30 * taux, (len(audio) + 19) // 20)
    debut = 0
    while debut < len(audio):
        fin = min(debut + taille, len(audio))
        if fin < len(audio):
            # Éviter un minuscule dernier bloc et chercher une coupure calme à ±1 s.
            if len(audio) - fin < 2 * taux:
                fin = len(audio)
            else:
                fenetre = audio[fin - taux:fin + taux].reshape(-1, 320)
                energie = np.mean(fenetre * fenetre, axis=1)
                fin += int(np.argmin(energie)) * 320 + 160 - taux
        yield debut, fin
        debut = fin


def grouper_mots(mots):
    """Former de courtes répliques, bornées par les mots effectivement alignés."""
    groupes = []
    texte = []
    debut = fin = 0.0
    for a, b, mot in mots:
        if not mot.strip():
            continue
        if texte and (a - fin >= 0.65 or b - debut > 5 or len(" ".join(texte)) + len(mot) > 78):
            groupes.append((debut, fin, " ".join(texte)))
            texte = []
        if not texte:
            debut = a
        texte.append(mot.strip())
        fin = b
    if texte:
        groupes.append((debut, fin, " ".join(texte)))
    return groupes


def charger(appareil, args, chemin_modele):
    if appareil == "FW-CPU":
        from faster_whisper import WhisperModel
        modele = WhisperModel(str(chemin_modele), device="cpu", compute_type="int8")

        def transcrire_fw(audio, suivi=None):
            segments, _ = modele.transcribe(audio, language=args.langue_film, task="transcribe",
                                            word_timestamps=args.calage_mots)
            # faster-whisper exécute la transcription lors du parcours des segments.
            resultat = []
            for s in segments:
                if args.calage_mots and s.words:
                    resultat.extend(grouper_mots((w.start, w.end, w.word) for w in s.words))
                else:
                    resultat.append((s.start, s.end, s.text))
                if suivi is not None:
                    suivi.actualiser(s.end)
            return resultat

        return transcrire_fw

    import openvino_genai as genai
    if args.calage_mots:
        pipeline_asr = getattr(genai, "ASRPipeline", genai.WhisperPipeline)
        pipe = pipeline_asr(str(chemin_modele), appareil, word_timestamps=True)
    else:
        pipe = genai.WhisperPipeline(str(chemin_modele), appareil)

    def transcrire_openvino(audio, suivi=None):
        options = {"word_timestamps": True} if args.calage_mots else {}
        sorties = []
        for debut, fin in blocs_audio(audio):
            resultat = pipe.generate(audio[debut:fin], language=f"<|{args.langue_film}|>",
                                     task="transcribe", return_timestamps=True, **options)
            segments = segments_openvino(resultat)
            if args.calage_mots and resultat.words:
                mots = resultat.words[0] if isinstance(resultat.words[0], (list, tuple)) else resultat.words
                if mots and all(w.start_ts is not None and w.end_ts is not None and
                                0 <= w.start_ts <= w.end_ts for w in mots):
                    segments = grouper_mots((w.start_ts, w.end_ts, w.text if hasattr(w, "text") else w.word) for w in mots)
            for i, (a, b, texte) in enumerate(segments):
                limite = (fin - debut) / 16000
                if b is None or b < 0:
                    b = segments[i + 1][0] if i + 1 < len(segments) else limite
                a = max(0, a)
                b = min(b, limite)
                if b > a:
                    sorties.append((debut / 16000 + a, debut / 16000 + b, texte))
            if suivi is not None:
                suivi.actualiser(fin / 16000)
        return sorties
    return transcrire_openvino


def preparer_traductions(source, cibles):
    autres = [code for code in cibles if code != source]
    if not autres:
        return {}
    try:
        from argostranslate.translate import get_installed_languages
    except ImportError as exc:
        raise RuntimeError(f"Traduction Argos indisponible ({exc}). Installe argostranslate dans le .venv.") from exc
    langues = {langue.code: langue for langue in get_installed_languages()}
    disponibles = {}
    if source in langues:
        disponibles = {t.to_lang.code: t for t in langues[source].translations_from}
    manquants = [code for code in autres if code not in disponibles]
    if manquants:
        raise ValueError(f"Modèles de traduction Argos manquants : {source} vers {', '.join(manquants)}. "
                         "Installe une paire directe ou des modèles passant par l’anglais.")
    return {code: disponibles[code] for code in autres}


def ecrire_pistes(segments, appareil, args, dossier, duree, traducteurs):
    for code in args.sous_titres:
        piste = segments
        if code != args.langue_film:
            debut = perf_counter()
            piste = []
            for a, b, texte in segments:
                traduit = texte
                if texte.strip():
                    traduit = " ".join(traducteurs[code].translate(texte.strip()).split())
                    if not traduit:
                        raise ValueError(f"Traduction vide vers {code} à {a} s.")
                piste.append((a, b, traduit))
            print(f"{appareil} | traduction {args.langue_film} → {code} : {perf_counter()-debut:.2f} s")
        chemin = dossier / f"{args.film.stem}.{appareil}.{code}.srt"
        chemin.write_text(srt(piste, args.debut, duree), encoding="utf-8")
        print(f"SRT : {chemin.name}", flush=True)


def mesurer(appareil, args, audio, dossier, chemin_modele, traducteurs):
    print(f"Chargement sur {appareil} : {chemin_modele}…", flush=True)
    t = perf_counter()
    transcrire = charger(appareil, args, chemin_modele)
    chargement = perf_counter() - t
    if args.duree is None:
        t = perf_counter()
        segments = transcrire(audio, Progression(appareil, args.debut, len(audio)/16000))
        secondes = perf_counter() - t
        print(f"{appareil} | transcription terminée (100 %)", flush=True)
        ecrire_pistes(segments, appareil, args, dossier, len(audio)/16000, traducteurs)
        return secondes
    transcrire(audio[:16000 * 10])
    temps = []
    premiere = []
    for i in range(args.repetitions):
        t = perf_counter()
        resultat = transcrire(audio, Progression(appareil, args.debut, len(audio)/16000))
        temps.append(perf_counter() - t)
        print(f"{appareil}, essai {i+1} terminé (100 %) : {temps[-1]:.2f} s", flush=True)
        if i == 0:
            premiere = resultat
    ecrire_pistes(premiere, appareil, args, dossier, len(audio)/16000, traducteurs)
    mediane = statistics.median(temps)
    print(f"{appareil} : chargement {chargement:.2f} s | transcription médiane {mediane:.2f} s")
    return mediane


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("film", type=Path, nargs="?")
    p.add_argument("--debut", type=heure, metavar="HH:MM:SS")
    p.add_argument("--duree", type=int, default=100, help="Durée de l’extrait en secondes (100 par défaut)")
    p.add_argument("--langue-film", default="es")
    p.add_argument("--sous-titres", nargs="+", choices=list(LANGUES),
                   help="Langues des SRT. Par défaut : langue du film.")
    p.add_argument("--piste", type=int, default=0, help="Index audio, 0 pour la première piste")
    p.add_argument("--modele", type=Path, default=DOSSIER_MODELES / MODELES_OV["small"])
    p.add_argument("--modele-fw", default=DOSSIER_MODELES / MODELES_FW["small"], help="Nom ou chemin du modèle faster-whisper")
    p.add_argument("--appareils", nargs="+", choices=["FW-CPU", "CPU", "GPU"],
                   default=["FW-CPU", "CPU", "GPU"], help="FW-CPU = faster-whisper. CPU et GPU = OpenVINO.")
    p.add_argument("--calage-mots", action="store_true",
                   help="Aligner les sous-titres sur les mots (OpenVINO ASRPipeline ou faster-whisper)")
    p.add_argument("--repetitions", type=int, default=1)
    args = p.parse_args()
    args.modeles = {"FW-CPU": args.modele_fw, "CPU": args.modele, "GPU": args.modele}
    if args.duree < 1 or args.repetitions < 1 or args.piste < 0:
        p.error("Durée et répétitions positives requises. La piste commence à 0.")
    if args.film is None or args.debut is None:
        if args.langue_film not in LANGUES:
            p.error("Dans la fenêtre, choisis fr, en, es, it ou pt pour le film.")
        if not choisir(args):
            return
    else:
        args.duree = intervalle(duree_film(args.film), args.debut, args.duree)
    if args.film is None or not args.film.is_file():
        p.error("Vérifie le chemin du film.")
    if not re.fullmatch("[a-z]{2,3}", args.langue_film):
        p.error("Utilise un code de langue Whisper, par exemple es.")
    peripheriques = dict.fromkeys(args.appareils, "FW-CPU")
    if any(nom != "FW-CPU" for nom in peripheriques):
        for code in peripheriques:
            if code != "FW-CPU" and not Path(args.modeles[code]).is_dir():
                p.error(f"Dossier du modèle {code} introuvable : {args.modeles[code]}")
        import openvino as ov
        # Sur Intel Arc sous Windows, charger GenAI avant la détection des périphériques.
        import openvino_genai  # noqa: F401

        core = ov.Core()
        disponibles = core.available_devices
        print("Périphériques OpenVINO détectés :", ", ".join(disponibles))
        for nom in peripheriques:
            if nom == "FW-CPU":
                continue
            choix = next((d for d in disponibles if d.split(".")[0] == nom), None)
            if choix is None:
                p.error(f"{nom} indisponible. Pour le GPU, vérifie le pilote graphique Intel. Pour tester uniquement le CPU, ajoute --appareils CPU.")
            print(f"{choix} : {core.get_property(choix, 'FULL_DEVICE_NAME')}")
            peripheriques[nom] = choix
    args.sous_titres = list(dict.fromkeys(args.sous_titres or [args.langue_film]))
    traducteurs = preparer_traductions(args.langue_film, args.sous_titres)
    audio = extraire(args.film, args.debut, args.duree, args.piste)
    duree = len(audio)/16000
    dossier = Path(tempfile.mkdtemp(prefix="comparaison_whisper_", dir=Path.cwd()))
    print(f"Audio à transcrire : {duree:.2f} s | Dossier SRT : {dossier}", flush=True)
    temps = {nom: mesurer(choix, args, audio, dossier, args.modeles[nom], traducteurs) for nom, choix in peripheriques.items()}
    print("\nTranscription du film entier" if args.duree is None else "\nTranscription (médiane après échauffement)")
    for nom, secondes in temps.items():
        moteur = "faster-whisper CPU" if nom == "FW-CPU" else f"OpenVINO {nom}"
        ratio = f" | vitesse relative à faster-whisper : {temps['FW-CPU']/secondes:.2f} x" if "FW-CPU" in temps else ""
        print(f"{moteur:20} {secondes:8.2f} s{ratio}")
    if "CPU" in temps and "GPU" in temps and args.modeles["CPU"] == args.modeles["GPU"]:
        print(f"Rapport temps CPU / temps GPU : {temps['CPU']/temps['GPU']:.2f} (> 1 : GPU plus rapide)")


if __name__ == "__main__":
    try:
        main()
        runtime = sys.modules.get("openvino")
        if runtime is not None:
            runtime.shutdown()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(f"Erreur : {exc}")
