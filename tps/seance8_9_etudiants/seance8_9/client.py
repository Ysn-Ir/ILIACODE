import json
import os
import re
import urllib.request
from pathlib import Path

ADRESSE = "http://127.0.0.1:8000"
FIN = 151645  # <|im_end|> token ID in Qwen2 vocabulary
LEXIQUE = set(Path(__file__).with_name("lexique.txt").read_text(encoding="utf-8").split())

# These system messages are used BOTH during training (affiner.py) and inference.
# They must stay identical in both files; changing one requires changing the other.
SYSTEMES = {
    "fonction":
        "Tu es ILIACODE. Réponds uniquement avec un bloc de code Python "
        "délimité par ```python et ```. Aucune explication en dehors du bloc.",
    "tests":
        "Tu es ILIACODE. Réponds uniquement avec un bloc de code Python "
        "délimité par ```python et ```. Aucune explication en dehors du bloc.",
    "explication":
        "Tu es ILIACODE. Réponds en français, en prose, sans bloc de code, "
        "en 300 caractères maximum.",
}


def lire_reglages(chemin="../seance7/reglages.json"):
    with open(chemin, encoding="utf-8") as fichier:
        return json.load(fichier)


def plier(mot):
    """Lowercase fold — extend here for Darija normalisation if needed."""
    return mot.lower()


def canonicaliser(texte):
    """Canonical form of Darija text — identity for now, extend for diacritics etc."""
    return texte


def demander(texte, type_demande, modele="moteur", n_max=400):
    """
    Send a prompt to the vLLM server and return (response_text, stopped_naturally).

    Parameters
    ----------
    texte         : user request string
    type_demande  : "fonction" | "tests" | "explication"
    modele        : vLLM model alias (e.g. "moteur" or "iliacode")
    n_max         : maximum tokens to generate

    Returns
    -------
    texte_reponse : str   — assistant reply, stripped
    arrete        : bool  — True if generation ended at a natural stop token,
                           False if it was cut at the token limit
    """
    systeme = SYSTEMES.get(type_demande, SYSTEMES["fonction"])

    corps = {
        "model": modele,
        "messages": [
            {"role": "system", "content": systeme},
            {"role": "user",   "content": texte},
        ],
        "max_tokens": n_max,
        "temperature": 0,          # deterministic — required for reproducible pass@1
        "stop": ["<|im_end|>"],    # Qwen2 end-of-turn token
    }

    requete = urllib.request.Request(
        ADRESSE + "/v1/chat/completions",
        data=json.dumps(corps).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["CLE_ILIACODE"],
        },
    )

    with urllib.request.urlopen(requete, timeout=120) as reponse:
        resultat = json.loads(reponse.read())

    choix = resultat["choices"][0]
    texte_reponse = choix["message"]["content"].strip()
    # finish_reason == "stop"  → model hit a natural stop (EOS or stop string)
    # finish_reason == "length" → generation was cut by max_tokens
    arrete = choix["finish_reason"] == "stop"

    return texte_reponse, arrete
