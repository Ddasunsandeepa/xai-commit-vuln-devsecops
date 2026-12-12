from bisect import bisect_left, bisect_right


def interval_mask(start, end):

    assert 0 <= start <= end

    return ((1 << (end - start)) - 1) << start


def build_candidate_memberships(
    lines,
    mapped,
    candidates
):

    assert len(lines) == len(mapped)
    assert len(candidates) >= 1

    starts = [start for start, _ in candidates]
    ends = [end for _, end in candidates]

    assert starts == sorted(starts)
    assert ends == sorted(ends)

    line_masks = [0] * len(candidates)
    hunk_masks = [0] * len(candidates)
    file_masks = [0] * len(candidates)

    hunk_ids = {}
    file_ids = {}

    for line_id, (line, indices) in enumerate(
        zip(lines, mapped)
    ):

        if len(indices) == 0:
            continue

        hunk_key = (
            line.file_index,
            line.hunk_index
        )

        if hunk_key not in hunk_ids:
            hunk_ids[hunk_key] = len(hunk_ids)

        if line.file_index not in file_ids:
            file_ids[line.file_index] = len(file_ids)

        line_bit = 1 << line_id

        hunk_bit = 1 << hunk_ids[hunk_key]

        file_bit = 1 << file_ids[line.file_index]

        # Identify candidate windows containing
        # at least one mapped token from this line.

        reached = set()

        for raw_index in indices:

            token_index = int(raw_index)

            left = bisect_right(
                ends,
                token_index
            )

            right = bisect_right(
                starts,
                token_index
            )

            for candidate_id in range(left, right):

                reached.add(candidate_id)

        for candidate_id in reached:

            line_masks[candidate_id] |= line_bit

            hunk_masks[candidate_id] |= hunk_bit

            file_masks[candidate_id] |= file_bit

    return line_masks, hunk_masks, file_masks


def new_token_count(
    start,
    end,
    selected_intervals
):

    remaining = end - start

    for left, right in selected_intervals:

        overlap = max(
            0,
            min(end, right) - max(start, left)
        )

        remaining -= overlap

    assert remaining >= 0

    return remaining


def merge_intervals(intervals):

    merged = []

    for start, end in sorted(intervals, key=lambda interval: (interval[0], interval[1])):

        if not merged or start > merged[-1][1]:

            merged.append([start, end])

        else:

            merged[-1][1] = max(
                merged[-1][1],
                end
            )

    return merged


def greedy_order(
    candidates,
    line_masks,
    hunk_masks,
    file_masks,
    max_budget=64
):

    n = len(candidates)

    assert n >= 1
    assert max_budget >= 1

    assert len(line_masks) == n
    assert len(hunk_masks) == n
    assert len(file_masks) == n

    target = min(max_budget, n)

    # Shared prefix anchor.
    selected = [0]

    remaining = set(range(1, n))

    covered_lines = line_masks[0]
    covered_hunks = hunk_masks[0]
    covered_files = file_masks[0]

    intervals = merge_intervals(
        [candidates[0]]
    )

    trace = [{
        "rank": 0,
        "candidate_index": 0,
        "new_lines": covered_lines.bit_count(),
        "new_hunks": covered_hunks.bit_count(),
        "new_files": covered_files.bit_count(),
        "new_tokens":
            candidates[0][1] - candidates[0][0]
    }]

    while len(selected) < target:

        best_index = None
        best_score = None

        for index in remaining:

            new_lines = (
                line_masks[index] & ~covered_lines
            ).bit_count()

            new_hunks = (
                hunk_masks[index] & ~covered_hunks
            ).bit_count()

            new_files = (
                file_masks[index] & ~covered_files
            ).bit_count()

            structural_score = (
                new_lines,
                new_hunks,
                new_files
            )

            # Skip token calculations when a candidate
            # cannot beat the structural objective.

            if (
                best_score is not None
                and structural_score < best_score[:3]
            ):
                continue

            start, end = candidates[index]

            new_tokens = new_token_count(
                start,
                end,
                intervals
            )

            score = (
                new_lines,
                new_hunks,
                new_files,
                new_tokens,
                -index
            )

            if best_score is None or score > best_score:

                best_score = score
                best_index = index

        assert best_index is not None

        trace.append({
            "rank": len(selected),
            "candidate_index": best_index,
            "new_lines": best_score[0],
            "new_hunks": best_score[1],
            "new_files": best_score[2],
            "new_tokens": best_score[3]
        })

        selected.append(best_index)

        remaining.remove(best_index)

        covered_lines |= line_masks[best_index]
        covered_hunks |= hunk_masks[best_index]
        covered_files |= file_masks[best_index]

        intervals = merge_intervals(
            intervals + [candidates[best_index]]
        )

    assert len(selected) == target
    assert len(set(selected)) == target

    return selected, trace
