"""Curator-side reproducible archive imports and byte integrity checks."""

import argparse
import hashlib
import json
import os
import tempfile
import time
import zipfile
from contextlib import chdir
from http.client import IncompleteRead
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
OBS = ROOT / "observations"
BASE = "https://raw.githubusercontent.com/sblunt/orbitize/main/orbitize/example_data/"
URLS = {
    "epochs.xml": BASE + "GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml",
    "rv.csv": BASE + "gaia4_rv_stefansson2025.csv",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root=ROOT):
    manifest = json.loads((root / "observations/manifest.json").read_text())
    for key, row in manifest.items():
        if digest(root / key) != row["sha256"]:
            raise ValueError("Checksum mismatch: " + key)
    return manifest


def fetch_datalink(client, request, dest):
    """Retry interrupted transfers in independent staging directories."""
    attempts = []
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=dest) as temp:
                with chdir(temp):
                    products, filename = client.load_data(**request, dump_to_file=True)
                    if not products:
                        raise ValueError("No DataLink products returned")
                    with zipfile.ZipFile(filename) as bundle:
                        if not bundle.namelist() or bundle.testzip() is not None:
                            raise zipfile.BadZipFile(
                                "Incomplete or corrupt DataLink bundle"
                            )
                    Path(filename).rename(dest / "products.zip")
            return attempts + ["ok"]
        except (
            ConnectionResetError,
            ConnectionAbortedError,
            BrokenPipeError,
            TimeoutError,
            IncompleteRead,
            zipfile.BadZipFile,
        ) as exc:
            attempts.append(type(exc).__name__)
            if attempt == 2:
                raise RuntimeError(
                    f"DataLink failed for {request['data_release']} source {request['ids'][0]} "
                    f"({request['retrieval_type']}) after three attempts: {', '.join(attempts)}. "
                    "No snapshot was committed. Check DataLink discovery for this source or "
                    "retrieve the final-release product through Gaia@AIP Data Delivery."
                ) from exc
            time.sleep(2**attempt)


def archive(args):
    from astroquery.gaia import Gaia

    if not args.source.isdigit() or len(args.source) > 19:
        raise ValueError("Expected numeric source ID")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError("Choose a new output directory")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "snapshot"
        dest.mkdir()
        if args.type == "catalog":
            table = f"gaiadr{args.release}.nss_two_body_orbit"
            fields = (
                "solution_type,semi_major_axis,semi_major_axis_error,inclination,arg_periastron,pos_ascending_node"
                if args.release == "4"
                else "nss_solution_type,a_thiele_innes,b_thiele_innes,f_thiele_innes,g_thiele_innes"
            )
            query = f"SELECT source_id,period,period_error,parallax,eccentricity,{fields} FROM {table} WHERE source_id={args.source}"
            rows = Gaia.launch_job_async(query).get_results()
            if not len(rows):
                raise ValueError("No matching solutions")
            rows.write(dest / "fits.vot", format="votable")
            request = {"adql": query}
        else:
            request = dict(
                ids=[int(args.source)],
                data_release=f"Gaia DR{args.release}",
                retrieval_type=args.product,
                format="votable",
                data_structure="DATAMODEL_STANDARD",
            )
            attempts = fetch_datalink(Gaia, request, dest.resolve())
        metadata = dict(
            request=request,
            release=args.release,
            source_id=args.source,
            utc=datetime.now(timezone.utc).isoformat(),
            files={p.name: digest(p) for p in dest.iterdir()},
        )
        if args.type == "datalink":
            metadata["transfer_attempts"] = attempts
        (dest / "manifest.json").write_text(json.dumps(metadata, indent=2))
        os.rename(dest, args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("verify")
    sub.add_parser("restore")
    a = sub.add_parser("archive")
    a.add_argument("type", choices=["catalog", "datalink"])
    a.add_argument("source")
    a.add_argument("output", type=Path)
    a.add_argument("--release", choices=["3", "4"], default="4")
    a.add_argument("--product", default="EPOCH_ASTROMETRY")
    args = p.parse_args()
    if args.mode == "archive":
        archive(args)
    elif args.mode == "restore":
        manifest = json.loads((OBS / "manifest.json").read_text())
        for name, url in URLS.items():
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if (
                hashlib.sha256(data).hexdigest()
                != manifest["observations/" + name]["sha256"]
            ):
                raise ValueError("Upstream content changed: " + name)
            with tempfile.NamedTemporaryFile(dir=OBS, delete=False) as f:
                f.write(data)
            os.replace(f.name, OBS / name)
        verify()
    else:
        print("Verified", len(verify()), "input files")
