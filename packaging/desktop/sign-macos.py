"""Developer ID signing and notarization for an ephemeral Actions runner."""

import base64
import json
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path("build/desktop/root")
APP = ROOT / "Applications/AI Image Processor.app"
BUNDLE = "io.github.superfrank666.ai-image-processor"
FIELDS = (
    "MAC_CERTIFICATES_P12_BASE64",
    "MAC_CERTIFICATES_PASSWORD",
    "APPLE_TEAM_ID",
    "ASC_KEY_ID",
    "ASC_ISSUER_ID",
    "ASC_KEY_P8_BASE64",
)


def run(*args, capture=False):
    # Do not include passwords from the argument list in a traceback.
    result = subprocess.run(
        args, text=True, stdout=subprocess.PIPE if capture else None
    )
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed ({result.returncode})")
    return result.stdout


def identity(keychain, kind, team):
    lines = run("security", "find-identity", "-v", keychain, capture=True)
    matches = [
        label if kind == "Installer" else fingerprint
        for fingerprint, label in re.findall(r'([A-F0-9]{40}) "([^"]+)"', lines)
        if label.startswith("Developer ID " + kind + ":")
        and label.endswith(f"({team})")
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one valid Developer ID {kind} for the configured team"
        )
    return matches[0]


def sign_app(cert):
    entry = APP / "Contents/MacOS/AIImageProcessor"
    run(
        "xcrun",
        "clang",
        "-Wall",
        "-Werror",
        "-O2",
        Path(__file__).with_name("launcher.c"),
        "-o",
        entry,
    )

    def sign(path):
        run(
            "codesign",
            "--force",
            "--timestamp",
            "--options",
            "runtime",
            "--sign",
            cert,
            path,
        )

    # Work from the leaves outward. Exclude links and non-loadable object files.
    resources = APP / "Contents/Resources"
    for folder, dirs, files in os.walk(resources, topdown=False):
        for filename in files:
            path = Path(folder, filename)
            if path.is_symlink() or not path.is_file():
                continue
            with path.open("rb") as stream:
                magic = stream.read(4).hex()
            if magic in {"cffaedfe", "cafebabe", "cafebabf", "cefaedfe"}:
                kind = run("file", "-b", path, capture=True)
                if "Mach-O" in kind and any(
                    t in kind for t in ("executable", "shared library", "bundle")
                ):
                    sign(path)
        path = Path(folder)
        if path.suffix in {".framework", ".app", ".xpc"}:
            sign(path)
    sign(APP)
    run("codesign", "--verify", "--deep", "--strict", "--verbose=2", APP)


def package(pkg, temp, values):
    cert = temp / "identity.p12"
    key = temp / "notary.p8"
    chain = temp / "release.keychain-db"
    cert.write_bytes(
        base64.b64decode(values["MAC_CERTIFICATES_P12_BASE64"], validate=True)
    )
    key.write_bytes(base64.b64decode(values["ASC_KEY_P8_BASE64"], validate=True))
    password = secrets.token_hex(32)
    original = [
        s.strip().strip('"')
        for s in run(
            "security", "list-keychains", "-d", "user", capture=True
        ).splitlines()
    ]
    run("security", "create-keychain", "-p", password, chain)
    try:
        run("security", "set-keychain-settings", "-lut", "7200", chain)
        run("security", "unlock-keychain", "-p", password, chain)
        run("security", "list-keychains", "-d", "user", "-s", chain, *original)
        run(
            "security",
            "import",
            cert,
            "-k",
            chain,
            "-P",
            values["MAC_CERTIFICATES_PASSWORD"],
            "-T",
            "/usr/bin/codesign",
            "-T",
            "/usr/bin/productsign",
            "-T",
            "/usr/bin/pkgbuild",
        )
        run(
            "security",
            "set-key-partition-list",
            "-S",
            "apple-tool:,apple:,codesign:",
            "-s",
            "-k",
            password,
            chain,
            capture=True,
        )
        app_id = identity(chain, "Application", values["APPLE_TEAM_ID"])
        installer_id = identity(chain, "Installer", values["APPLE_TEAM_ID"])
        sign_app(app_id)
        run(
            "pkgbuild",
            "--root",
            ROOT,
            "--install-location",
            "/",
            "--identifier",
            BUNDLE,
            "--version",
            os.environ["VERSION"],
            "--sign",
            installer_id,
            "--timestamp",
            pkg,
        )
    finally:
        run("security", "list-keychains", "-d", "user", "-s", *original)
        run("security", "delete-keychain", chain)
    run("pkgutil", "--check-signature", pkg)
    credentials = [
        "--key",
        key,
        "--key-id",
        values["ASC_KEY_ID"],
        "--issuer",
        values["ASC_ISSUER_ID"],
    ]
    result = json.loads(
        run(
            "xcrun",
            "notarytool",
            "submit",
            pkg,
            *credentials,
            "--wait",
            "--output-format",
            "json",
            capture=True,
        )
    )
    print(result["id"], result["status"])
    if result["status"] != "Accepted":
        run("xcrun", "notarytool", "log", result["id"], *credentials)
        raise RuntimeError("Apple did not accept this package")
    run("xcrun", "stapler", "staple", pkg)
    run("xcrun", "stapler", "validate", pkg)
    run("spctl", "--assess", "--type", "install", "-vv", pkg)


if __name__ == "__main__":
    values = {name: os.environ.pop(name, "") for name in FIELDS}
    missing = [key for key, value in values.items() if not value]
    if missing:
        sys.exit("Missing signing secrets: " + ", ".join(missing))
    with TemporaryDirectory() as directory:
        package(Path(sys.argv[1]), Path(directory), values)
