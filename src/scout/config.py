"""Environment loading, model factory (primary + fallback) and shared constants.

Why: one place reads env vars and fails with a readable message (never a stack trace)
when a key is missing, so every other module can assume a valid configuration."""
