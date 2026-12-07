"""Restrict voluntary rejection without changing the action-space width."""


def limit_optional_reject(mask, candidate_count, disabled):
    if candidate_count < 0 or candidate_count > mask.numel() - 1:
        raise ValueError("candidate count outside the declared action mask")
    if candidate_count and not bool(mask[:candidate_count].all()):
        raise ValueError("a declared candidate is not executable")
    if not bool(mask[-1]):
        raise ValueError("reject must be legal before optional-reject restriction")
    if disabled and candidate_count:
        mask = mask.clone()
        mask[-1] = False
    return mask
