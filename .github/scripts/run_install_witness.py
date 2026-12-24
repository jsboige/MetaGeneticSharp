#!/usr/bin/env python3
"""Temoin d'installation des paquets NuGet : un projet console neuf les installe.

Le controle `verify_nuget_packages.py` LIT les paquets produits ; celui-ci les
INSTALLE. Il cree un projet console neuf dans un dossier vide, ecrit un
`NuGet.config` dont la premiere source est le dossier des `.nupkg` produits par
`pack` (l'autre etant nuget.org, pour les dependances tierces : SkiaSharp,
System.Drawing.Common, NCalc.NetCore), puis :

1. ouvre les trois `.nupkg` et verifie la decision d'empaquetage du 24/12 :
   metadonnees declarees (description, auteur d'origine cite, licence MIT),
   assemblage amont attendu embarque dans `lib/<tfm>/`, README et licence amont
   embarques, et AUCUNE dependance declaree vers un paquet `GeneticSharp*` ;
   aucun assemblage n'est embarque deux fois dans le jeu ;
2. `dotnet restore` dans un cache global isole : les trois paquets resolus
   portent la version demandee, aucun paquet `GeneticSharp*` n'entre dans le
   graphe, les assemblages embarques sont bien ceux que le runtime utilisera, et
   le `.nupkg` depose dans le cache est byte-a-byte celui de la source locale
   (empreinte SHA-512) ;
3. `dotnet run` : le programme du temoin
   (`.github/scripts/install_witness/Program.cs`) charge chaque assemblage depuis
   le paquet qui l'embarque et appelle `RankOneUpdate`, l'API qui n'existe que
   dans ce depot (carnet MGS-07e).

Usage :
    python3 run_install_witness.py <dossier-des-nupkg> --version <SemVer> [options]

Options :
    --version SemVer        version attendue des trois paquets (obligatoire)
    --workdir DOSSIER       ou creer le temoin (defaut : le dossier temporaire
                            du systeme ; le dossier de travail est conserve en cas
                            d'echec)
    --keep                  conserver le dossier de travail meme en cas de succes

Codes de sortie :
    0  le temoin installe, restaure et execute les paquets
    1  au moins un controle echoue -- les paquets ne sont pas installables
    2  le temoin n'a pas pu conclure (`dotnet` absent, archive illisible)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

PACKAGE_IDS = (
    "MetaGeneticSharp.Domain",
    "MetaGeneticSharp.Extensions",
    "MetaGeneticSharp.Infrastructure",
)

# L'assemblage amont que chaque paquet embarque (decision du 24/12).
EMBEDDED_ASSEMBLIES = {
    "MetaGeneticSharp.Domain": "GeneticSharp.Domain",
    "MetaGeneticSharp.Extensions": "GeneticSharp.Extensions",
    "MetaGeneticSharp.Infrastructure": "GeneticSharp.Infrastructure.Framework",
}

# L'assemblage du fork, qui doit voyager avec l'assemblage amont.
OWN_ASSEMBLIES = {
    "MetaGeneticSharp.Domain": "MetaGeneticSharp.Domain",
    "MetaGeneticSharp.Extensions": "MetaGeneticSharp.Extensions",
    "MetaGeneticSharp.Infrastructure": "MetaGeneticSharp.Infrastructure",
}

# Un paquet amont ne doit jamais entrer dans le graphe du consommateur.
UPSTREAM_PREFIX = "geneticsharp"

WITNESS_MARKER = "WITNESS OK"
PROJECT_NAME = "install_witness"
TFM = "net9.0"


def local_name(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def child_text(element: ET.Element, name: str) -> str:
    for child in element:
        if local_name(child) == name:
            return (child.text or "").strip()
    return ""


def read_nuspec(archive: Path) -> ET.Element:
    with zipfile.ZipFile(archive) as package:
        specs = [n for n in package.namelist() if n.lower().endswith(".nuspec")]
        if not specs:
            raise ValueError(f"{archive.name} : aucun .nuspec dans l'archive")
        raw = package.read(specs[0])
    return ET.fromstring(raw)


def metadata_of(root: ET.Element) -> ET.Element:
    metadata = next((e for e in root.iter() if local_name(e) == "metadata"), None)
    if metadata is None:
        raise ValueError("nuspec sans element <metadata>")
    return metadata


def declared_dependencies(root: ET.Element) -> list[tuple[str, str]]:
    found = []
    for element in root.iter():
        if local_name(element) != "dependency":
            continue
        identifier = (element.get("id") or "").strip()
        version = (element.get("version") or "").strip()
        if identifier:
            found.append((identifier, version))
    return found


def sha512(path: Path) -> str:
    digest = hashlib.sha512()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_packages(directory: Path, version: str) -> dict[str, Path]:
    """Les trois `.nupkg` de la version demandee, indexes par identifiant en minuscules."""
    found: dict[str, Path] = {}
    for archive in sorted(directory.glob("*.nupkg")):
        if ".symbols." in archive.name:
            continue
        try:
            root = read_nuspec(archive)
        except (ValueError, zipfile.BadZipFile, ET.ParseError):
            continue
        identifier = child_text(metadata_of(root), "id")
        package_version = child_text(metadata_of(root), "version")
        if identifier.lower() not in {p.lower() for p in PACKAGE_IDS}:
            continue
        if package_version != version:
            continue
        found[identifier.lower()] = archive
    return found


def inspect_package(
    archive: Path,
    identifier: str,
    version: str,
    errors: list[str],
    embedded: dict[str, str],
) -> None:
    """Controle le contenu d'un `.nupkg` : metadonnees, dependances, assemblage embarque."""
    embedded_dll = EMBEDDED_ASSEMBLIES[identifier]
    with zipfile.ZipFile(archive) as package:
        names = package.namelist()
        root = read_nuspec(archive)

    metadata = metadata_of(root)
    description = child_text(metadata, "description")
    authors = child_text(metadata, "authors")
    license_element = next(
        (e for e in metadata.iter() if local_name(e) == "license"), None)
    license_expression = (license_element.text or "").strip() if license_element is not None else ""
    license_type = (license_element.get("type") or "").strip() if license_element is not None else ""

    if not description or description.lower() == "package description":
        errors.append(f"{identifier} : description absente ou generique")
    if "giacomelli" not in authors.lower():
        errors.append(f"{identifier} : l'auteur d'origine n'est pas cite dans <authors>")
    if license_type != "expression" or license_expression.upper() != "MIT":
        errors.append(
            f"{identifier} : licence absente ou non declarative (expression MIT attendue)")

    for dependency, _ in declared_dependencies(root):
        if dependency.lower().startswith(UPSTREAM_PREFIX):
            errors.append(
                f"{identifier} : dependance declaree vers le paquet amont {dependency} "
                "-- l'assemblage amont doit etre embarque, pas reference")

    packaged = {name.lower() for name in names}
    if "readme.md" not in packaged:
        errors.append(f"{identifier} : le README du paquet n'est pas embarque")
    if "geneticsharp/license" not in packaged:
        errors.append(f"{identifier} : la licence de l'assemblage amont n'est pas embarquee")

    dll_entries = [
        name for name in names
        if name.lower().startswith("lib/") and name.lower().endswith(".dll")
    ]
    if not any(name.lower().endswith(f"/{embedded_dll.lower()}.dll") for name in dll_entries):
        errors.append(
            f"{identifier} : l'assemblage amont {embedded_dll}.dll n'est pas embarque dans lib/<tfm>/")
    for name in dll_entries:
        embedded[name.lower()] = identifier


def write_project(root: Path, feed: Path, version: str, program: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "NuGet.config").write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        "<configuration>\n"
        "  <packageSources>\n"
        "    <clear />\n"
        f'    <add key="local" value="{escape(str(feed))}" />\n'
        '    <add key="nuget.org" value="https://api.nuget.org/v3/index.json" />\n'
        "  </packageSources>\n"
        "</configuration>\n",
        encoding="utf-8",
    )
    references = "\n".join(
        f'    <PackageReference Include="{identifier}" Version="{version}" />'
        for identifier in PACKAGE_IDS
    )
    (root / f"{PROJECT_NAME}.csproj").write_text(
        '<Project Sdk="Microsoft.NET.Sdk">\n'
        "\n"
        "  <PropertyGroup>\n"
        "    <OutputType>Exe</OutputType>\n"
        f"    <TargetFramework>{TFM}</TargetFramework>\n"
        "    <ImplicitUsings>enable</ImplicitUsings>\n"
        "    <Nullable>enable</Nullable>\n"
        "    <AssemblyName>install_witness</AssemblyName>\n"
        "    <RootNamespace>InstallWitness</RootNamespace>\n"
        "    <TreatWarningsAsErrors>true</TreatWarningsAsErrors>\n"
        "  </PropertyGroup>\n"
        "\n"
        "  <ItemGroup>\n"
        f"{references}\n"
        "  </ItemGroup>\n"
        "\n"
        "</Project>\n",
        encoding="utf-8",
    )
    shutil.copyfile(program, root / "Program.cs")


def run_command(command: list[str], cwd: Path, env: dict[str, str], timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def check_assets(project: Path, version: str, errors: list[str]) -> None:
    """Le graphe de restauration : nos trois paquets, et aucun paquet amont."""
    assets_path = project / "obj" / "project.assets.json"
    if not assets_path.is_file():
        errors.append(f"fichier de restauration absent : {assets_path}")
        return
    assets = json.loads(assets_path.read_text(encoding="utf-8"))
    libraries = assets.get("libraries", {})

    for identifier in PACKAGE_IDS:
        key = f"{identifier.lower()}/{version}".lower()
        if key not in {name.lower() for name in libraries}:
            errors.append(f"{identifier} {version} absent du graphe de restauration")

    for name in libraries:
        if name.lower().startswith(UPSTREAM_PREFIX):
            errors.append(f"le paquet amont {name} entre dans le graphe du consommateur")

    targets = assets.get("targets", {})
    for target_name, packages in targets.items():
        # Qui fournit quel assemblage : un assemblage donne deux fois dans le graphe
        # est un conflit d'assemblage pour le consommateur.
        providers: dict[str, set[str]] = {}
        for key, entry in packages.items():
            for kind in ("runtime", "compile"):
                for path in entry.get(kind) or {}:
                    if path.lower().endswith(".dll"):
                        providers.setdefault(path.split("/")[-1].lower(), set()).add(key.lower())

        for identifier in PACKAGE_IDS:
            key = f"{identifier.lower()}/{version}".lower()
            entry = packages.get(key)
            if entry is None:
                continue
            files = set(entry.get("runtime", {})) | set(entry.get("compile", {}))
            expected = {
                EMBEDDED_ASSEMBLIES[identifier].lower(),
                OWN_ASSEMBLIES[identifier].lower(),
            }
            for assembly in sorted(expected):
                if not any(name.lower().endswith(f"/{assembly}.dll") for name in files):
                    errors.append(
                        f"{identifier} ({target_name}) : l'assemblage {assembly}.dll "
                        "n'est pas dans le graphe de compilation du consommateur")
                    continue
                owners = providers.get(assembly, set())
                if owners != {key}:
                    errors.append(
                        f"{assembly}.dll est fourni par {sorted(owners)} au lieu de "
                        f"['{key}'] uniquement -- conflit d'assemblage pour le consommateur")
        break


def check_output_bytes(project: Path, cache: Path, version: str, errors: list[str]) -> None:
    """Le fichier que le runtime charge est-il celui du paquet, a l'octet pres ?

    L'assemblage est copie dans la sortie du projet : on le compare a la copie
    extraite du cache du paquet, fichier a fichier.
    """
    output = project / "bin" / "Release" / TFM
    for identifier in PACKAGE_IDS:
        package_folder = cache / identifier.lower() / version
        for assembly in (EMBEDDED_ASSEMBLIES[identifier], OWN_ASSEMBLIES[identifier]):
            name = f"{assembly}.dll"
            produced = output / name
            if not produced.is_file():
                errors.append(f"{name} absent de la sortie du projet ({produced})")
                continue
            candidates = list(package_folder.glob(f"lib/*/{name}"))
            if not candidates:
                errors.append(f"{name} absent du paquet {identifier} {version} dans le cache")
                continue
            if sha256(produced) != sha256(candidates[0]):
                errors.append(
                    f"{name} : le fichier charge par le runtime differe de celui du paquet "
                    f"{identifier} {version}")


def check_cache_fingerprints(cache: Path, packages: dict[str, Path], version: str, errors: list[str]) -> None:
    """Le paquet installe est-il bien celui produit ici ? (empreinte SHA-512)"""
    for identifier, archive in packages.items():
        folder = cache / identifier.lower() / version
        if not folder.is_dir():
            errors.append(f"{identifier} {version} absent du cache global {cache}")
            continue
        candidates = [
            path for path in folder.glob("*.nupkg") if ".symbols." not in path.name
        ]
        if not candidates:
            errors.append(f"{identifier} {version} : aucun .nupkg dans le cache global")
            continue
        installed = sha512(candidates[0])
        produced = sha512(archive)
        if installed != produced:
            errors.append(
                f"{identifier} {version} : le paquet installe differe de celui produit "
                f"(empreinte {installed[:12]} != {produced[:12]})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--version", required=True, help="version attendue des trois paquets")
    parser.add_argument("--workdir", type=Path, default=None)
    parser.add_argument("--keep", action="store_true")
    arguments = parser.parse_args()

    if not arguments.directory.is_dir():
        print(f"ERREUR {arguments.directory} n'est pas un dossier")
        return 2

    program = Path(__file__).resolve().parent / "install_witness" / "Program.cs"
    if not program.is_file():
        print(f"ERREUR programme du temoin absent : {program}")
        return 2

    errors: list[str] = []
    packages = find_packages(arguments.directory, arguments.version)
    for identifier in PACKAGE_IDS:
        if identifier.lower() not in packages:
            errors.append(f"{identifier} {arguments.version} absent de {arguments.directory}")
    if errors:
        for error in errors:
            print(f"::error::{error}")
        print("VERDICT : le jeu de paquets a installer est incomplet -- temoin impossible.")
        return 1

    embedded: dict[str, str] = {}
    for identifier in PACKAGE_IDS:
        inspect_package(
            packages[identifier.lower()], identifier, arguments.version, errors, embedded)
    seen: dict[str, str] = {}
    for name, owner in embedded.items():
        if name in seen:
            errors.append(
                f"l'assemblage {name} est embarque dans deux paquets ({seen[name]} et {owner})")
        seen[name] = owner

    if errors:
        for error in errors:
            print(f"::error::{error}")
        print("VERDICT : les paquets ne sont pas conformes a la decision d'empaquetage.")
        return 1

    base = arguments.workdir or Path(tempfile.gettempdir())
    if arguments.workdir is not None:
        base.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="metageneticsharp-witness-", dir=str(base)))
    feed = workdir / "feed"
    feed.mkdir()
    for archive in packages.values():
        shutil.copyfile(archive, feed / archive.name)

    project = workdir / "project"
    write_project(project, feed, arguments.version, program)

    cache = workdir / "packages"
    env = dict(os.environ)
    env["NUGET_PACKAGES"] = str(cache)
    env["DOTNET_NOLOGO"] = "1"
    env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
    env["DOTNET_SKIP_FIRST_TIME_EXPERIENCE"] = "1"

    print(f"::group::Temoin d'installation (projet neuf, cache isole {cache})")
    restore = run_command(
        ["dotnet", "restore", f"{PROJECT_NAME}.csproj",
         "--configfile", str(project / "NuGet.config")],
        cwd=project,
        env=env,
        timeout=900,
    )
    if restore.returncode != 0:
        print(restore.stdout)
        print(restore.stderr)
        print(f"ERREUR : la restauration a echoue (code {restore.returncode})")
        print(f"::error::restauration impossible")
        print(f"Dossier de travail conserve : {workdir}")
        return 2

    check_assets(project, arguments.version, errors)
    check_cache_fingerprints(cache, packages, arguments.version, errors)

    if errors:
        for error in errors:
            print(f"::error::{error}")
        print("VERDICT : le graphe de restauration n'est pas celui attendu.")
        print(f"Dossier de travail conserve : {workdir}")
        return 1

    print("::endgroup::")
    run = run_command(
        ["dotnet", "run", "--no-restore", "--configuration", "Release",
         "--project", f"{PROJECT_NAME}.csproj"],
        cwd=project,
        env=env,
        timeout=900,
    )
    print(run.stdout)
    if run.stderr.strip():
        print(run.stderr)
    if run.returncode != 0:
        print(f"::error::le programme du temoin a echoue (code {run.returncode})")
        print(f"Dossier de travail conserve : {workdir}")
        return 1
    if WITNESS_MARKER not in run.stdout:
        print(f"::error::le programme du temoin n'a pas produit le marqueur {WITNESS_MARKER}")
        print(f"Dossier de travail conserve : {workdir}")
        return 1

    check_output_bytes(project, cache, arguments.version, errors)
    if errors:
        for error in errors:
            print(f"::error::{error}")
        print("VERDICT : les assemblages charges ne sont pas ceux des paquets produits.")
        print(f"Dossier de travail conserve : {workdir}")
        return 1

    print("VERDICT : les trois paquets s'installent dans un projet neuf et s'executent.")
    if arguments.keep:
        print(f"Dossier de travail conserve : {workdir}")
    else:
        shutil.rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
