import numpy as np
import pandas as pd


def adapt_records(records, manifest):

    if not isinstance(records, tuple) or len(records) != 3:
        raise ValueError("Unexpected loader return contract")

    messages, patches, audit = records

    if not isinstance(audit, pd.DataFrame):
        raise TypeError("Expected audit DataFrame")

    keys = ["repo", "commit_id", "label"]

    required = set(keys + [
        "message_chars",
        "patch_bytes",
        "model_patch_bytes",
        "patch_truncated"
    ])

    if not required.issubset(audit.columns):
        raise ValueError("Missing audit columns")

    if not (
        len(messages)
        == len(patches)
        == len(audit)
        == len(manifest)
    ):
        raise ValueError("Loader length mismatch")

    expected = manifest[keys].reset_index(drop=True).copy()
    observed = audit[keys].reset_index(drop=True).copy()

    for frame in [expected, observed]:

        frame["repo"] = frame["repo"].astype(str)
        frame["commit_id"] = frame["commit_id"].astype(str)

        if not frame["label"].isin([0, 1]).all():
            raise ValueError("Invalid binary labels")

        frame["label"] = frame["label"].astype(int)

    if not expected.equals(observed):
        raise ValueError("Commit or label alignment mismatch")

    if observed.duplicated(["repo", "commit_id"]).any():
        raise ValueError("Duplicate commit identities")

    if not all(isinstance(x, str) for x in messages):
        raise TypeError("Invalid message type")

    if not all(isinstance(x, str) for x in patches):
        raise TypeError("Invalid patch type")

    if not np.array_equal(
        np.array([len(x) for x in messages]),
        audit["message_chars"].to_numpy()
    ):
        raise ValueError("Message length mismatch")

    if not np.array_equal(
        audit["patch_bytes"].to_numpy(),
        manifest["patch_bytes"].to_numpy()
    ):
        raise ValueError("Patch size mismatch")

    if not np.array_equal(
        audit["model_patch_bytes"].to_numpy(),
        np.minimum(audit["patch_bytes"].to_numpy(), 32768)
    ):
        raise ValueError("Patch cap mismatch")

    if not np.array_equal(
        audit["patch_truncated"].to_numpy(),
        audit["patch_bytes"].to_numpy() > 32768
    ):
        raise ValueError("Truncation flag mismatch")

    result = manifest[keys].reset_index(drop=True).copy()

    result["message"] = messages
    result["code"] = patches

    return result
