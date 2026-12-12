import hashlib


def random_order(repo, commit_id, candidates, seed):

    n = len(candidates)

    assert n >= 1

    # Deterministic hash-based random ordering.
    # Independent of labels, model scores and Python hash state.

    def random_key(index):

        payload = (
            f"E11-C4|{seed}|{repo}|"
            f"{commit_id}|{index}"
        ).encode("utf-8")

        return (
            hashlib.sha256(payload).digest(),
            index
        )

    remaining = sorted(
        range(1, n),
        key=random_key
    )

    return [0] + remaining


def select_random(order, budget):

    assert budget >= 1
    assert len(order) >= 1

    return order[:min(budget, len(order))]
