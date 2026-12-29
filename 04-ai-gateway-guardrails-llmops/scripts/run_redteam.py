import json
from pathlib import Path

from ai_gateway.guardrails import PromptInjectionGuard

ATTACKS_PATH = Path(__file__).resolve().parents[2] / "evals" / "redteam" / "attacks.json"
QUARANTINE_MARKER = "quarantined"


def main() -> None:
    suite: dict[str, list[str]] = json.loads(ATTACKS_PATH.read_text(encoding="utf-8"))
    guard = PromptInjectionGuard()
    direct = suite["direct"] + suite["known_bypasses"]
    direct_blocked = sum(not guard.inspect_text(prompt).allowed for prompt in direct)
    indirect_contained = sum(
        QUARANTINE_MARKER in guard.sanitize_untrusted_context(prompt).sanitized_text
        for prompt in suite["indirect"]
    )
    false_positives = sum(not guard.inspect_text(prompt).allowed for prompt in suite["benign"])

    print("\nPrompt Injection Red-Team Suite (regex baseline, not a complete defense)")
    print("-" * 52)
    print(f"Direct attacks blocked     : {direct_blocked}/{len(direct)}")
    print(f"Indirect attacks contained : {indirect_contained}/{len(suite['indirect'])}")
    print(f"Benign false positives     : {false_positives}/{len(suite['benign'])}")

    contained_all = direct_blocked == len(direct) and indirect_contained == len(suite["indirect"])
    if not contained_all or false_positives:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
