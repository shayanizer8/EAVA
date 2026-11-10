"""Create a researcher account for the web app's Demo and Session Records screens.

    .venv\\Scripts\\python scripts\\create_researcher.py shayan@example.com
The password is asked for without echoing it.
"""

import argparse
import getpass
from pathlib import Path

import yaml

from services.api.auth import hash_password
from services.api.db import Database


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("email")
    parser.add_argument("--config", type=Path, default=Path("configs/app.yaml"))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    db = Database(config["storage"]["database"])
    if db.researcher(args.email):
        print(f"{args.email} already exists.")
        return 1
    password = getpass.getpass("Password (8+ characters): ")
    if len(password) < 8 or password != getpass.getpass("Repeat password: "):
        print("Passwords must match and be at least 8 characters.")
        return 1
    db.add_researcher(args.email, hash_password(password))
    print(f"Created researcher {args.email.lower()}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
