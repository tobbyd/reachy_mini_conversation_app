"""CLI fallback to pair a Chromecast with Android TV / Google TV."""

import os
import re
import sys
import asyncio
from pathlib import Path

from dotenv import load_dotenv


_CLIENT_NAME = "Reachy Mini"
_DEFAULT_CERT_PATH = "./external_content/external_tools/.certs/androidtv_cert.pem"
_DEFAULT_KEY_PATH = "./external_content/external_tools/.certs/androidtv_key.pem"


async def main() -> int:
    """Run interactive pairing and save certificate/key under .certs/."""
    load_dotenv()

    host = os.getenv("ANDROIDTV_HOST", "").strip()
    if not host:
        host = input("Chromecast IP address (ANDROIDTV_HOST): ").strip()
    if not host:
        print("Error: Chromecast IP address is required.", file=sys.stderr)
        return 1

    cert_path = Path(os.getenv("ANDROIDTV_CERT_PATH", _DEFAULT_CERT_PATH).strip() or _DEFAULT_CERT_PATH)
    key_path = Path(os.getenv("ANDROIDTV_KEY_PATH", _DEFAULT_KEY_PATH).strip() or _DEFAULT_KEY_PATH)
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from androidtvremote2 import AndroidTVRemote
    except ImportError:
        print("Error: androidtvremote2 is not installed. Run: pip install androidtvremote2", file=sys.stderr)
        return 1

    remote = AndroidTVRemote(_CLIENT_NAME, str(cert_path), str(key_path), host)
    await remote.async_generate_cert_if_missing()
    await remote.async_start_pairing()

    raw_pin = input("Enter the 6-character pairing code shown on the TV: ")
    pin = re.sub(r"[\s-]+", "", raw_pin).upper()
    try:
        await remote.async_finish_pairing(pin)
    finally:
        remote.disconnect()

    print(f"Pairing complete. Certificate saved to {cert_path} and key saved to {key_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
