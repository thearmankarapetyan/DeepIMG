"""Fetch pinned sources and apply the DeepIMG changes in a fresh checkout."""
import argparse
from pathlib import Path
import subprocess
import shutil

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "ddiff": ("SoniaMinseoKim/ddiff-cvpr", "ae3ce1f0b282b5c9c7a884795a80754aedc7eb7c"),
    "daps": ("zhangbingliang2019/DAPS", "0b182726f84df1ad26fde4dccebefda4747b82d8"),
    "blinddps": ("BlindDPS/blind-dps", "4c0af9176592655d95b7b935c969df940804291b"),
    "bkse": ("VinAIResearch/blur-kernel-space-exploring", "f2fe73e5d4e0d32ae9b6d34207a57bef0d3255c0"),
    "motionblur": ("LeviBorodenko/motionblur", "578137887b2067c532bd4e422ff5afdcabfccebf"),
}


def checkout(name, dest):
    remote, commit = PINS[name]
    dest.mkdir(parents=True, exist_ok=False)

    def git(*args):
        subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=dest, check=True)

    git("init", "-q")
    git("remote", "add", "origin", "https://github.com/" + remote + ".git")
    git("fetch", "--depth=1", "origin", commit)
    git("checkout", "--detach", commit)

    def patch(file, *args):
        git("apply", *args, str(ROOT / "methods" / name / (file + ".patch")))

    if name == "ddiff":
        patch("resize")
        patch("hdr")
        shutil.copyfile(dest / "ddiff_sample.py", dest / "ddiff_hdr.py")
        patch("hdr", "--reverse")
        patch("box")
    elif name == "daps":
        patch("compatibility")
    elif name == "blinddps":
        checkout("motionblur", dest / "motionblur")
    if name in ("ddiff", "blinddps"):
        checkout("bkse", dest / "bkse")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["ddiff", "daps", "blinddps"])
    method = parser.parse_args().method
    target = ROOT / "vendor" / method
    if target.exists():
        parser.error(f"Refusing to overwrite {target}. Use a fresh checkout.")
    checkout(method, target)
