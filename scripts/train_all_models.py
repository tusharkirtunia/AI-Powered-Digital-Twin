"""Train all platform ML models and build the registry."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT / "backend"

for path in (REPO_ROOT, BACKEND_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from app.ml import train_heart, train_sleep, train_stress


def main() -> None:
    trained_at = datetime.now(timezone.utc).isoformat()
    results = {
        "heart": train_heart.train(),
        "sleep": train_sleep.train(),
        "stress": train_stress.train(),
    }

    # Print expected formatted output per specification
    print("\n=== HEART DISEASE MODEL ===")
    heart = results["heart"]
    acc = heart.get('accuracy') or heart.get('acc') or heart.get('test_accuracy') or heart.get('metrics', {}).get('accuracy', 0)
    f1 = heart.get('f1') or heart.get('f1_score') or heart.get('metrics', {}).get('f1', 0)
    print(f"Test AUC: {heart['auc']:.3f} | Accuracy: {float(acc):.3f} | F1: {float(f1):.3f}")
    print(f"Saved: {heart['model_path']}\n")

    print("=== SLEEP QUALITY MODEL ===")
    sleep = results["sleep"]
    acc = sleep.get('accuracy') or sleep.get('acc') or sleep.get('test_accuracy') or sleep.get('metrics', {}).get('accuracy', 0)
    f1 = sleep.get('f1') or sleep.get('f1_score') or sleep.get('metrics', {}).get('f1', 0)
    print(f"Test AUC: {sleep['auc']:.3f} | Accuracy: {float(acc):.3f} | F1: {float(f1):.3f}")
    print(f"Saved: {sleep['model_path']}\n")

    print("=== STRESS MODEL ===")
    stress = results["stress"]
    acc = stress.get('accuracy') or stress.get('acc') or stress.get('test_accuracy') or stress.get('metrics', {}).get('accuracy', 0)
    f1 = stress.get('f1') or stress.get('f1_score') or stress.get('metrics', {}).get('f1', 0)
    print(f"Test AUC: {stress['auc']:.3f} | Accuracy: {float(acc):.3f} | F1: {float(f1):.3f}")
    print(f"Saved: {stress['model_path']}\n")

    registry = {
        model_name: {
            "path": result["model_path"],
            "auc": round(float(result["auc"]), 4),
            "trained_at": trained_at,
        }
        for model_name, result in results.items()
    }
    registry_path = REPO_ROOT / "ml/models/model_registry.json"
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(f"\nWrote model registry to {registry_path}")


if __name__ == "__main__":
    main()
