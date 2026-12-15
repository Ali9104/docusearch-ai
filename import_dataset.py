
from pathlib import Path

from backend.services import (
    initialize_application,
    import_document,
    get_statistics,
)
from backend.repository import DuplicateDocumentError

initialize_application()

success = 0
duplicates = 0
errors = 0

for path in sorted(Path("dataset").rglob("*")):

    if path.suffix.lower() not in (".pdf", ".txt"):
        continue

    try:
        result = import_document(
            file_bytes=path.read_bytes(),
            filename=path.name,
            category=path.parent.name,
        )

        success += 1

        print(
            f"[OK] {path.name} | "
            f"{result['word_count']} mots | "
            f"{result['chunk_count']} passages"
        )

    except DuplicateDocumentError:
        duplicates += 1
        print(f"[DOUBLON] {path.name}")

    except Exception as exc:
        errors += 1
        print(f"[ERREUR] {path.name}: {exc}")

print("\n=== BILAN ===")
print("Documents importes :", success)
print("Doublons :", duplicates)
print("Erreurs :", errors)
print(get_statistics())
