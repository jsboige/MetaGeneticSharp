#!/usr/bin/env python3
"""Controle d'installabilite des paquets NuGet avant publication.

Le chemin de publication de ce depot pousse des versions **immuables** : une
version publiee sur nuget.org ne se remplace pas, elle ne peut qu'etre delistee.
Un `dotnet pack` qui rend 0 ne dit rien de l'installabilite du paquet produit :
le defaut classique est un `ProjectReference` vers un projet du sous-module
`GeneticSharp` dont l'identite de paquet n'existe pas sur la source de
publication. Ce script s'execute donc entre `pack` et `push`, et refuse un jeu
de paquets qu'un consommateur ne pourrait pas restaurer.

Controles bloquants :

1. **sur le chemin de publication seulement** (`--publishable-version`) : la
   version des paquets est publiable -- ni `0.0.0`, ni une etiquette de
   qualification (`-local`) laissee par un dry-run. La qualification produit par
   conception une version de mise au point : ce controle y est sans objet ;
2. chaque dependance declaree existe sur la source de publication, et au moins
   une version publiee satisfait la plage demandee (NuGet resout la plus basse
   version applicable) ;
3. une dependance vers un paquet du meme jeu de publication porte exactement la
   version produite ici (un `-p:Version` oublie sur un seul projet casserait le
   jeu).

Avertissements (non bloquants) : description heritee du modele SDK, licence
absente.

Usage :
    python3 verify_nuget_packages.py <dossier-des-nupkg> [options]

Options :
    --source URL            index de la source (defaut : nuget.org v3)
    --publishable-version   appliquer aussi le controle 1 (chemin de publication)
    --offline               ne pas interroger le reseau : seuls les controles 1 et 3
                            s'appliquent (mode de mise au point)

Codes de sortie :
    0  tous les controles passent
    1  au moins un controle bloquant echoue -- ne pas publier
    2  le controle n'a pas pu conclure (reseau, archive illisible) -- ne pas
       publier non plus : l'absence de verdict n'est pas un verdict
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

QUALIFICATION_LABELS = ("local", "dryrun", "dry-run", "test")
PLACEHOLDER_DESCRIPTION = "package description"
USER_AGENT = "MetaGeneticSharp-publish-gate/1.0"


def version_key(version: str) -> tuple:
    """Cle de comparaison SemVer suffisante pour la resolution NuGet.

    Une version de publication est plus grande que n'importe quelle
    prerelease de la meme version numerique (SemVer 2.0, section 11).
    """
    core, _, _build = version.partition("+")
    numeric, _, prerelease = core.partition("-")
    parts = [int(p) for p in numeric.split(".") if p.isdigit()]
    while len(parts) < 4:
        parts.append(0)
    if not prerelease:
        return (1, parts, ())
    identifiers = []
    for identifier in prerelease.split("."):
        if identifier.isdigit():
            identifiers.append((0, int(identifier), ""))
        else:
            identifiers.append((1, 0, identifier))
    return (0, parts, tuple(identifiers))


def read_nuspec(archive: Path) -> ET.Element:
    """Rend la racine XML du nuspec porte par un .nupkg."""
    with zipfile.ZipFile(archive) as package:
        specs = [n for n in package.namelist() if n.lower().endswith(".nuspec")]
        if not specs:
            raise ValueError(f"{archive.name} : aucun .nuspec dans l'archive")
        raw = package.read(specs[0])
    return ET.fromstring(raw)


def local_name(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def child_text(element: ET.Element, name: str) -> str:
    for child in element:
        if local_name(child) == name:
            return (child.text or "").strip()
    return ""


def declared_packages(root: ET.Element) -> tuple[str, str, str]:
    metadata = next((e for e in root.iter() if local_name(e) == "metadata"), None)
    if metadata is None:
        raise ValueError("nuspec sans element <metadata>")
    return (
        child_text(metadata, "id"),
        child_text(metadata, "version"),
        child_text(metadata, "description"),
    )


def declared_dependencies(root: ET.Element) -> list[tuple[str, str]]:
    """Toutes les dependances, groupes de framework confondus."""
    found = []
    for element in root.iter():
        if local_name(element) != "dependency":
            continue
        identifier = (element.get("id") or "").strip()
        version = (element.get("version") or "").strip()
        if identifier:
            found.append((identifier, version))
    return found


def published_versions(source: str, identifier: str) -> list[str] | None:
    """Versions publiees d'un paquet, ou None si le paquet n'existe pas."""
    url = f"{source.rstrip('/')}/v3-flatcontainer/{identifier.lower()}/index.json"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=25) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise
    versions = payload.get("versions") or []
    return [str(v) for v in versions]


def is_prerelease(version: str) -> bool:
    return version_key(version)[0] == 0


def applicable_versions(versions: list[str], floor: str) -> list[str]:
    """Versions publiees qu'un `restore` peut choisir pour la borne `floor`.

    NuGet ne considere les preversions que si la plage demandee en contient
    elle-meme : une dependance stable ne se resout jamais sur une preversion.
    """
    floor_is_prerelease = is_prerelease(floor)
    return [
        version
        for version in versions
        if version_key(version) >= version_key(floor)
        and (floor_is_prerelease or not is_prerelease(version))
    ]


def verify(directory: Path, source: str, offline: bool, publishable_version: bool) -> int:
    archives = sorted(
        p for p in directory.glob("*.nupkg") if ".symbols." not in p.name
    )
    if not archives:
        print(f"ERREUR aucun .nupkg dans {directory}")
        return 1

    errors: list[str] = []
    warnings: list[str] = []
    produced: dict[str, str] = {}
    packages: list[tuple[str, str, str, list[tuple[str, str]]]] = []

    for archive in archives:
        try:
            root = read_nuspec(archive)
        except (ValueError, zipfile.BadZipFile, ET.ParseError) as error:
            print(f"ERREUR {archive.name} : {error}")
            return 2
        identifier, version, description = declared_packages(root)
        if not identifier:
            errors.append(f"{archive.name} : identifiant de paquet absent")
            continue
        produced[identifier.lower()] = version
        packages.append((identifier, version, description, declared_dependencies(root)))

    if not publishable_version:
        print(
            "Controle de version non applique : ce chemin depose les paquets en "
            "artefact, il ne les publie pas."
        )
    for identifier, version, description, dependencies in packages:
        print(f"\n== {identifier} {version} ({len(dependencies)} dependance(s))")
        qualification_label = next(
            (
                label
                for label in QUALIFICATION_LABELS
                if version.lower().endswith(f"-{label}")
            ),
            None,
        )
        if publishable_version and qualification_label:
            errors.append(
                f"{identifier} : version {version} porte une etiquette de "
                f"qualification ({qualification_label}) laissee par un dry-run"
            )
        elif publishable_version and version.startswith("0.0.0"):
            errors.append(
                f"{identifier} : version {version} non publiable "
                "(0.0.0 est reserve a la mise au point)"
            )
        if description.strip().lower() == PLACEHOLDER_DESCRIPTION or not description:
            warnings.append(
                f"{identifier} : description generique heritee du modele SDK "
                "-- elle sera publiee telle quelle"
            )

        for dependency, floor in dependencies:
            sibling = produced.get(dependency.lower())
            if sibling is not None:
                if sibling != floor:
                    errors.append(
                        f"{identifier} : depend de {dependency} {floor} alors que ce "
                        f"jeu produit {dependency} {sibling} -- versions incoherentes"
                    )
                else:
                    print(f"   [OK]      {dependency} {floor} (produit ici)")
                continue
            if offline:
                print(f"   [SKIP]    {dependency} {floor} (mode --offline)")
                continue
            try:
                versions = published_versions(source, dependency)
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                print(f"ERREUR reseau en interrogeant {dependency} : {error}")
                return 2
            if versions is None:
                errors.append(
                    f"{identifier} : depend de {dependency}, absent de la source "
                    f"{source} -- le paquet publie serait ininstallable (NU1101)"
                )
                print(f"   [MANQUE]  {dependency} {floor} (404 sur la source)")
                continue
            applicable = applicable_versions(versions, floor)
            if not applicable:
                errors.append(
                    f"{identifier} : depend de {dependency} {floor}, et aucune des "
                    f"{len(versions)} versions publiees ne satisfait cette borne "
                    f"(plus haute : {max(versions, key=version_key)})"
                )
                print(f"   [PLAGE]   {dependency} {floor} (aucune version applicable)")
                continue
            lowest = min(applicable, key=version_key)
            print(f"   [OK]      {dependency} {floor} -> resolu en {lowest}")

    print()
    for warning in warnings:
        print(f"::warning::{warning}")
    for error in errors:
        print(f"::error::{error}")
    if errors:
        print(
            f"\nVERDICT : {len(errors)} defaut(s) bloquant(s) -- publication refusee "
            "(une version publiee est immuable)."
        )
        return 1
    print(f"VERDICT : {len(packages)} paquet(s) installable(s) depuis {source}.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--source",
        default="https://api.nuget.org",
        help="base de la source de publication (defaut : nuget.org)",
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--publishable-version", action="store_true")
    arguments = parser.parse_args()
    if not arguments.directory.is_dir():
        print(f"ERREUR {arguments.directory} n'est pas un dossier")
        return 2
    return verify(
        arguments.directory,
        arguments.source,
        arguments.offline,
        arguments.publishable_version,
    )


if __name__ == "__main__":
    sys.exit(main())
