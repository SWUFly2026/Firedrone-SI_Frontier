"""Known matrix success acknowledgements; reject errors and ambiguous replies."""


def matrix_ack_ok(response):
    if not isinstance(response,str):
        return False
    normalized=' '.join(response.strip().lower().split())
    # Actual TT hardware in this project returns 'matrix ok'. Retain the
    # previously supported 'mled ok' variant, but never substring-match errors.
    return normalized in {'matrix ok','mled ok'}
