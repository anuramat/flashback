check: lint test

lint:
    ruff check
    pyright

test *args:
    pytest {{ args }}

format:
    nix fmt
