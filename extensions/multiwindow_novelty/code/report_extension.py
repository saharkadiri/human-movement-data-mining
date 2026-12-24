from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
REPORT = BASE / "REPORT.md"


def main():
    if not REPORT.exists():
        raise RuntimeError("REPORT.md must be maintained in the extension folder")


if __name__ == "__main__":
    main()
