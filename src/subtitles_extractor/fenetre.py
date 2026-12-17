"""Fenêtre de réglages : film, passage, langue, moteur, étapes, avec le temps de calcul estimé."""
from pathlib import Path

from .reglages import (
    ALIGNEMENTS, LANGUES, MOTEURS, Reglages, alignements_disponibles, estimer, tailles_disponibles,
)

FILMS = [("Films", "*.mp4 *.mkv *.avi *.mov *.m4v *.webm *.ts"), ("Audio", "*.wav *.mp3 *.m4a *.flac"),
         ("Tous les fichiers", "*.*")]


def hms(valeur):
    h, reste = divmod(round(valeur), 3600)
    return f"{h:02}:{reste // 60:02}:{reste % 60:02}"


def choisir_reglages(film=None):
    """Ouvre la fenêtre ; renvoie des Reglages, ou None si l'utilisateur annule."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from . import secondes
    from .audio import duree_media

    fenetre = tk.Tk()
    fenetre.title("Sous-titres d’un film")
    cadre = ttk.Frame(fenetre, padding=14)
    cadre.pack(fill="both", expand=True)
    cadre.columnconfigure(1, weight=1)
    etat = {"film": None, "duree_film": None, "resultat": None}

    # --- Film
    ttk.Label(cadre, text="Film", font=("Segoe UI", 9, "bold")).grid(row=0, column=0, sticky="w")
    nom_film = tk.StringVar(value="Aucun film choisi")
    ttk.Label(cadre, textvariable=nom_film, wraplength=430).grid(row=0, column=1, sticky="w", padx=6)

    def parcourir():
        nom = filedialog.askopenfilename(parent=fenetre, title="Choisir le film à sous-titrer", filetypes=FILMS)
        if nom:
            charger_film(Path(nom))

    ttk.Button(cadre, text="Parcourir…", command=parcourir).grid(row=0, column=2, sticky="e")

    # --- Passage
    passage = ttk.LabelFrame(cadre, text="Passage", padding=8)
    passage.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(10, 0))
    mode = tk.StringVar(value="film")
    debut, duree = tk.StringVar(value="00:00:00"), tk.StringVar(value="00:10:00")
    piste = tk.StringVar(value="0")
    ttk.Radiobutton(passage, text="Film entier", variable=mode, value="film").grid(row=0, column=0, sticky="w")
    ttk.Radiobutton(passage, text="Un passage — début", variable=mode, value="passage").grid(row=1, column=0, sticky="w")
    champ_debut = ttk.Entry(passage, textvariable=debut, width=10)
    champ_debut.grid(row=1, column=1, padx=4)
    ttk.Label(passage, text="durée").grid(row=1, column=2)
    champ_duree = ttk.Entry(passage, textvariable=duree, width=10)
    champ_duree.grid(row=1, column=3, padx=4)
    ttk.Label(passage, text="Piste audio").grid(row=0, column=4, sticky="e", padx=(24, 4))
    ttk.Spinbox(passage, from_=0, to=9, textvariable=piste, width=4).grid(row=0, column=5)

    # --- Langues et moteur
    choix = ttk.LabelFrame(cadre, text="Transcription", padding=8)
    choix.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(10, 0))
    langue = tk.StringVar(value="es")
    ttk.Label(choix, text="Langue du film").grid(row=0, column=0, sticky="w")
    ttk.Combobox(choix, textvariable=langue, values=list(LANGUES), width=6, state="readonly").grid(
        row=0, column=1, sticky="w", padx=4)
    ttk.Label(choix, text="Sous-titres : langue du film (traduction à venir)",
              foreground="gray").grid(row=0, column=2, columnspan=2, sticky="w", padx=(16, 0))
    moteur = tk.StringVar(value="openvino-gpu")
    ttk.Label(choix, text="Moteur").grid(row=1, column=0, sticky="w", pady=(6, 0))
    ttk.Combobox(choix, textvariable=moteur, values=list(MOTEURS), width=16, state="readonly").grid(
        row=1, column=1, sticky="w", padx=4, pady=(6, 0))
    taille = tk.StringVar(value="large-v3")
    ttk.Label(choix, text="Modèle").grid(row=1, column=2, sticky="e", padx=(16, 4), pady=(6, 0))
    menu_taille = ttk.Combobox(choix, textvariable=taille, width=16, state="readonly")
    menu_taille.grid(row=1, column=3, sticky="w", pady=(6, 0))

    # --- Étapes et temps estimés
    etapes = ttk.LabelFrame(cadre, text="Étapes et temps de calcul estimés", padding=8)
    etapes.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(10, 0))
    etapes.columnconfigure(1, weight=1)
    reprise, aligner, rogner, oublis, former = (tk.BooleanVar(value=True) for _ in range(5))
    hybride = tk.BooleanVar(value=False)
    modele_alignement = tk.StringVar(value="grand")
    taille_second = tk.StringVar(value="medium")
    temps = {nom: tk.StringVar() for nom in
             ["transcription", "reprise_boucles", "alignement", "second_modele", "rognage", "oublis",
              "mise_en_forme", "total"]}
    lignes = [
        ("transcription", None, "1. Transcription Whisper (toujours appliquée)"),
        ("reprise_boucles", reprise, "    Reprise des blocs qui bouclent (seulement s’il y en a)"),
        ("alignement", aligner, "2. Alignement mot à mot guidé + contrôle croisé"),
        ("second_modele", hybride, "    Hybride : second modèle Whisper, wav2vec2 arbitre (plus long)"),
        ("rognage", rogner, "3. Rognage sur la parole détectée (Silero)"),
        ("oublis", oublis, "    Répliques oubliées par Whisper (alignement et rognage requis)"),
        ("mise_en_forme", former, "4. Mise en forme : 2 lignes, durée de lecture"),
    ]
    for ligne, (nom, variable, libelle) in enumerate(lignes):
        case = ttk.Checkbutton(etapes, text=libelle, variable=variable or tk.BooleanVar(value=True))
        if variable is None:
            case.state(["disabled", "selected"])
        case.grid(row=ligne, column=0, columnspan=2, sticky="w")
        ttk.Label(etapes, textvariable=temps[nom], width=14, anchor="e").grid(row=ligne, column=3, sticky="e")
    menu_alignement = ttk.Combobox(etapes, textvariable=modele_alignement, width=28, state="readonly")
    menu_alignement.grid(row=2, column=2, sticky="e", padx=6)
    menu_second = ttk.Combobox(etapes, textvariable=taille_second, width=28, state="readonly")
    menu_second.grid(row=3, column=2, sticky="e", padx=6)
    ttk.Separator(etapes).grid(row=7, column=0, columnspan=4, sticky="ew", pady=4)
    ttk.Label(etapes, text="Total estimé", font=("Segoe UI", 9, "bold")).grid(row=8, column=0, sticky="w")
    ttk.Label(etapes, textvariable=temps["total"], font=("Segoe UI", 9, "bold"), width=14,
              anchor="e").grid(row=8, column=3, sticky="e")
    ttk.Label(etapes, text="≈ : vitesse pas encore mesurée sur ce PC (chaque exécution l’enregistre)",
              foreground="gray").grid(row=9, column=0, columnspan=4, sticky="w", pady=(4, 0))

    # --- Sortie et boutons
    sortie = tk.StringVar()
    ttk.Label(cadre, textvariable=sortie, wraplength=520, foreground="gray").grid(
        row=4, column=0, columnspan=3, sticky="w", pady=(10, 0))
    message = tk.StringVar()
    ttk.Label(cadre, textvariable=message, foreground="firebrick", wraplength=520).grid(
        row=5, column=0, columnspan=3, sticky="w")
    boutons = ttk.Frame(cadre)
    boutons.grid(row=6, column=0, columnspan=3, sticky="e", pady=(10, 0))
    lancer = ttk.Button(boutons, text="Lancer")
    lancer.pack(side="left", padx=4)
    ttk.Button(boutons, text="Annuler", command=fenetre.destroy).pack(side="left")

    noms_alignement = {f"{ALIGNEMENTS[cle]}": cle for cle in ALIGNEMENTS}

    def reglages():
        """Réglages lus dans la fenêtre ; ValueError si un champ est invalide."""
        if etat["film"] is None:
            raise ValueError("Choisis un film.")
        r = Reglages(film=etat["film"], langue=langue.get(), moteur=moteur.get(), taille=taille.get(),
                     reprise_boucles=reprise.get(), rognage=rogner.get(), oublis=oublis.get(),
                     mise_en_forme=former.get(),
                     alignement=noms_alignement.get(modele_alignement.get()) if aligner.get() else None,
                     second=taille_second.get() if hybride.get() and aligner.get() else None)
        if not piste.get().isdigit():
            raise ValueError("La piste audio est un nombre à partir de 0.")
        r.piste = int(piste.get())
        if mode.get() == "passage":
            try:
                r.debut, r.duree = secondes(debut.get()), secondes(duree.get())
            except Exception:
                raise ValueError("Début et durée : HH:MM:SS.") from None
            if r.duree <= 0 or r.debut >= etat["duree_film"]:
                raise ValueError("Le passage doit avoir une durée et commencer avant la fin du film.")
            r.duree = min(r.duree, etat["duree_film"] - r.debut)
        if not r.taille:
            raise ValueError(f"Aucun modèle {MOTEURS[r.moteur]} trouvé sur le disque.")
        return r

    def actualiser(*_):
        # Listes dépendantes : modèles du moteur, modèles d'alignement de la langue.
        tailles = tailles_disponibles(moteur.get())
        menu_taille.configure(values=tailles)
        if taille.get() not in tailles:
            taille.set(tailles[-1] if tailles else "")
        options = [ALIGNEMENTS[c] for c in alignements_disponibles(langue.get())]
        menu_alignement.configure(values=options, state="readonly" if aligner.get() else "disabled")
        if modele_alignement.get() not in options:
            modele_alignement.set(options[0])
        # Le second modèle : une autre taille du même moteur ; sans alignement, pas d'arbitre.
        autres = [t for t in tailles if t != taille.get()]
        menu_second.configure(values=autres, state="readonly" if hybride.get() and aligner.get() else "disabled")
        if taille_second.get() not in autres:
            taille_second.set("medium" if "medium" in autres else (autres[0] if autres else ""))
        for champ in (champ_debut, champ_duree):
            champ.state(["!disabled"] if mode.get() == "passage" else ["disabled"])
        try:
            r = reglages()
        except ValueError as exc:
            message.set(str(exc))
            lancer.state(["disabled"])
            for variable in temps.values():
                variable.set("—")
            sortie.set("")
            return
        message.set("")
        lancer.state(["!disabled"])
        duree_audio = r.duree if r.duree is not None else etat["duree_film"] - r.debut
        total = 0
        for nom, valeur, mesure in estimer(r, duree_audio):
            total += valeur
            actif = {"reprise_boucles": r.reprise_boucles, "alignement": r.alignement,
                     "second_modele": r.hybride(),
                     "rognage": r.rognage, "oublis": r.oublis_actifs(),
                     "mise_en_forme": r.mise_en_forme}.get(nom, True)
            prefixe = "≤ " if nom == "reprise_boucles" else ""
            temps[nom].set(f"{prefixe}{hms(valeur)}{'' if mesure else ' ≈'}" if actif else "—")
        temps["total"].set(hms(total))
        sortie.set(f"SRT : {r.chemin_sortie().name}")

    def charger_film(chemin):
        try:
            etat["duree_film"] = duree_media(chemin)
        except (ValueError, OSError) as exc:
            messagebox.showerror("Lecture du film", str(exc), parent=fenetre)
            return
        etat["film"] = chemin
        nom_film.set(f"{chemin.name}  ({hms(etat['duree_film'])})")
        actualiser()

    def confirmer():
        try:
            r = reglages()
        except ValueError as exc:
            message.set(str(exc))
            return
        if r.chemin_sortie().exists() and not messagebox.askyesno(
                "Fichier existant", f"{r.chemin_sortie().name} existe déjà. Le remplacer ?", parent=fenetre):
            return
        etat["resultat"] = r
        fenetre.destroy()

    lancer.configure(command=confirmer)
    for variable in (mode, debut, duree, piste, langue, moteur, taille, reprise, aligner, rogner, oublis, former,
                     modele_alignement, hybride, taille_second):
        variable.trace_add("write", actualiser)
    if film:
        charger_film(Path(film))
    actualiser()
    fenetre.mainloop()
    return etat["resultat"]
