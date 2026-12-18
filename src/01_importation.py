"""
01_importation.py
-----------------
Charge les fichiers BAAC (caract, lieux, usagers, vehicules) de 2023 à 2025,
filtre le département 35 (Ille-et-Vilaine), empile les années, fusionne les
quatre tables pour obtenir UNE LIGNE PAR USAGER, puis crée la variable cible
`grave`.

Sortie : data/processed/usagers_35.csv

À lancer depuis la racine du projet :
    python src/01_importation.py
"""

from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------
# Paramètres
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

ANNEES = [2023, 2024, 2025]
DEPARTEMENT = "35"
TABLES = ["caract", "lieux", "usagers", "vehicules"]


# --------------------------------------------------------------------------
# Fonctions utilitaires
# --------------------------------------------------------------------------
def detecter_separateur(chemin: Path) -> str:
    """Les fichiers BAAC utilisent ';' ou ',' selon les années : on regarde l'en-tête."""
    with open(chemin, encoding="utf-8-sig", errors="replace") as f:
        entete = f.readline()
    return ";" if entete.count(";") >= entete.count(",") else ","


def lire_csv(table: str, annee: int) -> pd.DataFrame:
    """Lit un CSV brut en texte (dtype=str) pour ne perdre ni zéros ni identifiants."""
    chemin = RAW / f"{table}-{annee}.csv"
    if not chemin.exists():
        raise FileNotFoundError(f"Fichier introuvable : {chemin}")

    df = pd.read_csv(
        chemin,
        sep=detecter_separateur(chemin),
        dtype=str,
        encoding="utf-8-sig",  # gère un éventuel BOM en début de fichier
        low_memory=False,
    )
    # Noms de colonnes propres (espaces parasites, BOM résiduel)
    df.columns = df.columns.str.strip().str.replace("\ufeff", "", regex=False)
    # Valeurs : on retire les espaces autour (ex. " -1" devient "-1")
    df = df.apply(lambda s: s.str.strip())
    df["annee"] = annee
    return df


def empiler(table: str) -> pd.DataFrame:
    """Concatène les trois années d'une même table."""
    morceaux = [lire_csv(table, a) for a in ANNEES]
    df = pd.concat(morceaux, ignore_index=True)
    print(f"  {table:<10} : {len(df):>8,} lignes (toutes années, toute la France)".replace(",", " "))
    return df


# --------------------------------------------------------------------------
# 1. Chargement et empilement des années
# --------------------------------------------------------------------------
def main() -> None:
    print("1) Chargement des fichiers bruts")
    caract = empiler("caract")
    lieux = empiler("lieux")
    usagers = empiler("usagers")
    vehicules = empiler("vehicules")

    # ----------------------------------------------------------------------
    # 2. Filtre sur le département 35
    # ----------------------------------------------------------------------
    # `dep` est dans caract uniquement : on récupère la liste des accidents du 35,
    # puis on filtre les trois autres tables via Num_Acc.
    print(f"\n2) Filtre département {DEPARTEMENT}")
    dep_norm = caract["dep"].str.lstrip("0")  # "035" -> "35"
    caract = caract[dep_norm == DEPARTEMENT].copy()
    accidents_35 = set(caract["Num_Acc"])
    print(f"  accidents dans le {DEPARTEMENT} : {len(accidents_35)}")

    lieux = lieux[lieux["Num_Acc"].isin(accidents_35)].copy()
    usagers = usagers[usagers["Num_Acc"].isin(accidents_35)].copy()
    vehicules = vehicules[vehicules["Num_Acc"].isin(accidents_35)].copy()
    print(f"  usagers : {len(usagers)} | véhicules : {len(vehicules)}")

    # ----------------------------------------------------------------------
    # 3. Contrôles d'unicité avant fusion (évite les doublons dus aux jointures)
    # ----------------------------------------------------------------------
    print("\n3) Contrôles d'unicité")
    for nom, df in [("caract", caract), ("lieux", lieux)]:
        n_dup = df.duplicated(subset="Num_Acc").sum()
        print(f"  {nom} : {n_dup} Num_Acc en double")
        if n_dup:
            # Un accident peut avoir plusieurs lignes `lieux` : on garde la première
            # pour ne pas dupliquer les usagers.
            df.drop_duplicates(subset="Num_Acc", keep="first", inplace=True)

    n_dup_veh = vehicules.duplicated(subset=["Num_Acc", "id_vehicule"]).sum()
    print(f"  vehicules : {n_dup_veh} couples (Num_Acc, id_vehicule) en double")
    if n_dup_veh:
        vehicules = vehicules.drop_duplicates(subset=["Num_Acc", "id_vehicule"], keep="first")

    # ----------------------------------------------------------------------
    # 4. Fusion : base = usagers (une ligne par usager)
    # ----------------------------------------------------------------------
    print("\n4) Fusion des tables")
    n_usagers = len(usagers)

    # Colonnes déjà présentes dans usagers : on ne les redéclare pas via vehicules
    vehicules = vehicules.drop(columns=["num_veh"], errors="ignore")

    df = usagers.merge(caract.drop(columns="annee"), on="Num_Acc", how="left")
    df = df.merge(lieux.drop(columns="annee"), on="Num_Acc", how="left")
    # how="left" : les piétons n'ont pas de véhicule, on les conserve quand même
    df = df.merge(
        vehicules.drop(columns="annee"),
        on=["Num_Acc", "id_vehicule"],
        how="left",
    )

    assert len(df) == n_usagers, (
        f"La fusion a modifié le nombre de lignes : {n_usagers} usagers -> {len(df)}"
    )
    print(f"  OK : {len(df)} lignes = {n_usagers} usagers (aucun doublon créé)")

    # ----------------------------------------------------------------------
    # 5. Variable cible `grave`
    # ----------------------------------------------------------------------
    # grav : 1 = indemne, 2 = tué, 3 = blessé hospitalisé, 4 = blessé léger
    print("\n5) Création de la cible `grave`")
    df["grav"] = pd.to_numeric(df["grav"], errors="coerce")

    n_avant = len(df)
    df = df[df["grav"].isin([1, 2, 3, 4])].copy()  # exclut -1 / manquant
    print(f"  usagers exclus (gravité inconnue) : {n_avant - len(df)}")

    df["grave"] = df["grav"].isin([2, 3]).astype(int)
    print("  répartition de `grave` :")
    print(df["grave"].value_counts().rename({0: "0 (non grave)", 1: "1 (grave)"}).to_string())
    print(f"  proportion de cas graves : {df['grave'].mean():.1%}")

    # ----------------------------------------------------------------------
    # 6. Sauvegarde
    # ----------------------------------------------------------------------
    PROCESSED.mkdir(parents=True, exist_ok=True)
    sortie = PROCESSED / "usagers_35.csv"
    df.to_csv(sortie, index=False, encoding="utf-8")
    print(f"\n6) Table sauvegardée : {sortie}  ({df.shape[0]} lignes, {df.shape[1]} colonnes)")


if __name__ == "__main__":
    main()