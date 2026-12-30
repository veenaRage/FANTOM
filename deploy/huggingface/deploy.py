"""Put the transfer-learning server on Hugging Face: a Docker Space, and a private bucket that keeps the runs and the models.

    pip install huggingface_hub cryptography
    python deploy/huggingface/deploy.py veenaRage/atfpm-server              make or update the server
    python deploy/huggingface/deploy.py veenaRage/atfpm-server --dry-run    only show what would be done

Hugging Face asks for a paid plan (PRO) for Docker Spaces. The access token comes from HF_TOKEN, HF_TOKEN_PATH or
``hf auth login``; it is not stored in the Space. The key that encrypts the runs is made in ~/.config/atfpm/huggingface.key: keep
a copy, since nobody can read the runs without it. Running this again updates the program and keeps the key and the runs.
"""

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
KEY = Path("~/.config/atfpm/huggingface.key").expanduser()


def files() -> dict[str, Path]:
    """Path in the Space -> file. Only the package itself is uploaded."""
    found = {"Dockerfile": HERE / "Dockerfile", "README.md": HERE / "README.md", "PACKAGE.md": ROOT / "README.md",
             "LICENSE": ROOT / "LICENSE", "pyproject.toml": ROOT / "pyproject.toml"}
    for path in sorted((ROOT / "atfpm").rglob("*")):
        if path.is_file() and path.suffix in (".py", ".gz"):
            found[path.relative_to(ROOT).as_posix()] = path
    return found


def address(space: str) -> str:
    """The URL at which the server answers."""
    return "https://" + space.lower().replace("/", "-").replace("_", "-").replace(".", "-") + ".hf.space"


def main() -> int:
    """Run the command line and return its exit status."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("space", help="owner/name")
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    space, bucket, url = options.space, options.space + "-data", address(options.space)
    content = files()
    print(f"Space {space} (public), bucket {bucket} (private, mounted at /data), {len(content)} files, address {url}")
    if options.dry_run:
        print("\n".join(content))
        return 0

    from cryptography.fernet import Fernet
    from huggingface_hub import CommitOperationAdd, HfApi, Volume
    from huggingface_hub.errors import HfHubHTTPError
    api = HfApi()
    volumes = [Volume(type="bucket", source=bucket, mount_path="/data")]
    try:
        api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    except HfHubHTTPError as error:
        if error.response is not None and error.response.status_code == 402:
            print("Hugging Face refused: Docker Spaces need a PRO plan, see https://huggingface.co/pro", file=sys.stderr)
            return 1
        raise
    api.create_bucket(bucket, private=True, exist_ok=True)
    if not KEY.exists():
        KEY.parent.mkdir(parents=True, exist_ok=True)
        KEY.touch(0o600)
        KEY.write_bytes(Fernet.generate_key())
        print(f"made the key {KEY}; keep a copy of it in a safe place")
    api.add_space_secret(space, "ATFPM_SERVER_KEY", KEY.read_text().strip())
    api.set_space_volumes(space, volumes=volumes)
    text = (HERE / "README.md").read_text(encoding="utf-8").replace("https://THIS-SPACE.hf.space", url)
    api.create_commit(space, repo_type="space", commit_message="Update the server", operations=[
        CommitOperationAdd(name, text.encode() if name == "README.md" else path) for name, path in content.items()])
    print("the Space is being built; waiting for the server ...")
    for _ in range(90):
        time.sleep(10)
        try:
            with urllib.request.urlopen(url + "/status", timeout=10) as reply:
                print(f"{url} answers: {json.load(reply)}")
                return 0
        except (OSError, ValueError):
            continue
    print(f"no answer after 15 minutes; see the logs at https://huggingface.co/spaces/{space}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
