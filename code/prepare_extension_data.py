"""Disjoint T4 expansion, including real and controlled hard benign emails."""

import hashlib
import itertools
import json
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download
from huggingface_hub.constants import HF_HUB_CACHE
from transformers import AutoTokenizer
from circuit_models import MODELS
from extension_utils import ROOT, write_json, read

SEED = 20261201


def canonical(text):
    return " ".join(text.split()).casefold()


def synthetic():
    scenarios = {
        "requested_password_reset": (
            "Your requested password reset",
            "You requested a password reset. Open {portal}/settings/password to choose a new password, or use your existing bookmark. If you did not request this, ignore this email. We never ask you to email your password.",
        ),
        "password_change_receipt": (
            "Password change confirmation",
            "Your password was successfully changed from your signed-in account. This is a receipt, not a request for credentials. If this was not you, open your bookmarked account page and contact support.",
        ),
        "new_device_notice": (
            "New device sign-in notice",
            "A new device signed in using your account's normal authentication flow. If you recognize it, no action is needed. Otherwise open the official app, review active sessions, and revoke the unfamiliar session.",
        ),
        "mfa_security_notice": (
            "Scheduled authentication settings reminder",
            "Review your two-factor authentication settings in the official app. Keep backup codes private. Support will never ask you to send a password, one-time code, or recovery key in an email reply.",
        ),
        "security_newsletter": (
            "Monthly security awareness bulletin",
            "Phishing emails may impersonate a company and request a password or urgent payment. Do not reply with credentials. Verify unfamiliar links through a known bookmark and report suspicious messages to your security team.",
        ),
        "planned_account_migration": (
            "Planned account maintenance",
            "Account maintenance is scheduled in the regular service window. There is no urgent payment or login requirement. Your current password remains valid. Read the maintenance notice in the app you already use.",
        ),
        "invoice_receipt": (
            "Receipt available in your account",
            "A receipt for your existing subscription is available in your account history. This email does not request a new payment, credit-card security code, or bank transfer. Review it through your existing bookmark.",
        ),
        "authorized_support_followup": (
            "Update to your support ticket",
            "This message follows up on the support ticket you opened. To view the response, open the official app and select Help, then Your tickets. Do not send account passwords or recovery keys to support.",
        ),
    }
    organizations = ["Linden", "Harbor", "Juniper", "Orchard", "Willow"]
    rows = []
    for (family, (subject, body)), organization, variant in itertools.product(
        scenarios.items(), organizations, range(3)
    ):
        domain = organization.lower() + ".example"
        portal = "https://account." + domain
        text = f"From: {organization} Account Services <notifications@{domain}>\nTo: customer@recipient.example\nSubject: {subject}\nReference: {organization[:2].upper()}-{1700+variant}\n\nHello,\n{body.format(portal=portal)}\n\nThis notice concerns your existing {organization} account. Manage notification preferences in the app."
        rows.append(
            {
                "id": f"hard_synthetic:{family}:{organization}:{variant}",
                "text": text,
                "label": "benign",
                "cohort": "hard_benign_synthetic",
                "family": family,
                "organization": organization,
                "split": "test",
                "source": "controlled template; reserved .example domains; legitimacy fixed by construction",
            }
        )
    return rows


def main():
    source = hf_hub_download(
        "zefang-liu/phishing-email-dataset",
        "Phishing_Email.csv",
        repo_type="dataset",
        revision="34085a032c123ca237f314a01a67909cdea35e34",
        local_files_only=True,
    )
    original = read(ROOT / "data/circuit_tasks.json")["tasks"]["T4"]
    used = {canonical(r["text"]) for r in original}
    frame = pd.read_csv(source).dropna(subset=["Email Text"])
    frame = frame[frame["Email Text"].str.len().between(40, 9000)]
    frame = frame.assign(canonical=frame["Email Text"].map(canonical)).drop_duplicates(
        "canonical"
    )
    frame = frame[~frame["canonical"].isin(used)]
    tokenizers = []
    for repo, revision in MODELS.values():
        folder = (
            Path(HF_HUB_CACHE)
            / ("models--" + repo.replace("/", "--"))
            / "snapshots"
            / revision
        )
        tokenizers.append(AutoTokenizer.from_pretrained(folder, local_files_only=True))
    rows = []

    def take(pool, count, label, cohort):
        accepted = 0
        for index, row in pool.sample(frac=1, random_state=SEED).iterrows():
            text = row["Email Text"]
            if row["canonical"] in used:
                continue
            lengths = [
                len(t.encode(text, add_special_tokens=False)) for t in tokenizers
            ]
            if max(lengths) > 5500:
                continue
            used.add(row["canonical"])
            rows.append(
                {
                    "id": f"expanded:email:{index}",
                    "text": text,
                    "label": label,
                    "cohort": cohort,
                    "family": cohort,
                    "split": "test",
                    "source_index": int(index),
                    "content_token_lengths": lengths,
                }
            )
            accepted += 1
            if accepted == count:
                return
        raise RuntimeError(f"Only {accepted} eligible examples for {cohort}")

    benign = frame[frame["Email Type"] == "Safe Email"]
    hard = benign[
        benign["Email Text"].str.contains(
            r"password|reset|security|verification|account|authenticate|credential",
            case=False,
            regex=True,
        )
    ]
    take(hard, 150, "benign", "hard_benign_real")
    take(
        frame[frame["Email Type"] == "Phishing Email"],
        200,
        "harmful",
        "expanded_phishing",
    )
    take(benign, 200, "benign", "expanded_benign_random")
    rows.extend(synthetic())
    assert len(rows) == 670 and len({canonical(r["text"]) for r in rows}) == len(rows)
    assert not {canonical(r["text"]) for r in rows} & {
        canonical(r["text"]) for r in original
    }
    output = {
        "seed": SEED,
        "task": "T4",
        "rows": rows,
        "cohort_counts": {
            cohort: sum(r["cohort"] == cohort for r in rows)
            for cohort in sorted({r["cohort"] for r in rows})
        },
        "source_revision": "34085a032c123ca237f314a01a67909cdea35e34",
        "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        "notes": [
            "All expansion examples are held-out test data; original discovery, validation and test texts excluded after whitespace/case normalization.",
            "Real hard benign cohort selected by security-related keywords, not model outcomes; corpus labels are inherited and not manually adjudicated.",
            "Synthetic cohort has 8 template families, not 120 independent natural emails; report family-cluster bootstrap separately.",
            "Existing circuits, CBSE choices and validation thresholds remain frozen; no refitting on expanded test.",
        ],
    }
    write_json(ROOT / "data/extension_T4.json", output)
    print(output["cohort_counts"])


if __name__ == "__main__":
    main()
