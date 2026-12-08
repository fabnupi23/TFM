import importlib.util
import platform
import sys

REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "sklearn",
    "joblib",
    "matplotlib",
    "PIL",
    "fastapi",
    "uvicorn",
    "pydantic",
    "streamlit",
    "requests",
    "pytest",
]

OPTIONAL_PACKAGES = ["tensorflow"]


def check():
    print(f"Python: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"Arch: {'64-bit' if sys.maxsize > 2**32 else '32-bit'}")
    print()

    all_ok = True
    for pkg in REQUIRED_PACKAGES:
        spec = importlib.util.find_spec(pkg)
        if spec is not None:
            try:
                mod = importlib.import_module(pkg)
                ver = getattr(mod, "__version__", "ok")
                print(f"  [OK] {pkg} ({ver})")
            except Exception:
                print(f"  [OK] {pkg}")
        else:
            print(f"  [FAIL] {pkg} not found")
            all_ok = False

    for pkg in OPTIONAL_PACKAGES:
        spec = importlib.util.find_spec(pkg)
        if spec is not None:
            print(f"  [OK] {pkg} (optional)")
        else:
            print(f"  [WARN] {pkg} not found (optional)")

    if all_ok:
        print("\nAll required packages are available.")
    else:
        print("\nSome required packages are missing.")
        sys.exit(1)


if __name__ == "__main__":
    check()
