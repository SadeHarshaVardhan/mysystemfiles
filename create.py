"""
AURA project structure setup script.
Run this from D:\aura (or wherever the project root is).
Creates new folders and empty placeholder files for the unified structure.

Safe to run multiple times — never overwrites existing files.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent if __name__ == "__main__" else Path.cwd()

# Folders to create (relative to root)
FOLDERS = [
    "services/camera",
]

# Files to create empty (relative paths)
NEW_FILES = [
    # Packages
    "services/__init__.py",
    "services/camera/__init__.py",
    # Platform detection
    "services/platform_detect.py",
    # Camera backends
    "services/camera/base.py",
    "services/camera/opencv_camera.py",
    "services/camera/picamera_backend.py",
    "services/camera/stereo_camera.py",  # optional but harmless
    # ESP32 service
    "services/esp32_service.py",
    # Root config files
    "run.sh",
    "pyproject.toml",
    "requirements-laptop.txt",
    "requirements-pi.txt",
]

# Files that must be created but should warn user (they exist already)
EXISTING_FILES_TO_WARN = [
    "requirements.txt",
    ".env.example",
    "app.py",
]


def main():
    print(f"Project root: {ROOT}\n")
    if not (ROOT / "app.py").exists():
        print("❌ app.py not found — run this from the AURA project root")
        sys.exit(1)
    
    created_dirs = []
    created_files = []
    skipped_files = []
    
    # Create folders
    for folder in FOLDERS:
        p = ROOT / folder
        if p.exists():
            print(f"[exists] {folder}/")
        else:
            p.mkdir(parents=True, exist_ok=True)
            print(f"[created] {folder}/")
            created_dirs.append(folder)
    
    # Create files
    for fpath in NEW_FILES:
        p = ROOT / fpath
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            print(f"[exists] {fpath}")
            skipped_files.append(fpath)
        else:
            p.touch()
            print(f"[created] {fpath}")
            created_files.append(fpath)
    
    # Warn about existing files that need editing
    print("\n⚠️  These files already exist and need manual edits:")
    for fpath in EXISTING_FILES_TO_WARN:
        p = ROOT / fpath
        if p.exists():
            print(f"   - {fpath}")
    
    # Summary
    print(f"\n✅ Done. {len(created_dirs)} dirs + {len(created_files)} files created.")
    print(f"   Skipped {len(skipped_files)} existing files.")
    
    # Next steps
    print("\n📋 Next steps:")
    print("   1. Fill in services/platform_detect.py (contents in earlier message)")
    print("   2. Fill in services/camera/*.py (contents in earlier message)")
    print("   3. Fill in services/esp32_service.py (contents in earlier message)")
    print("   4. Edit app.py, camera_service.py, voice_service.py, simulation_service.py")
    print("   5. Edit templates/base.html, static/js/assistant.js, static/js/vision.js")
    print("   6. Run: python -m venv venv && pip install -r requirements-laptop.txt")


if __name__ == "__main__":
    main()