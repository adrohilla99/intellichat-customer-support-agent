# TDD Workflow

IntelliChat was built using test-driven development. This document describes how TDD was applied and how to maintain it.

## The Cycle

For every meaningful feature:

1. **Write failing tests first.** The test describes the expected behaviour. Running it should fail with an ImportError or AssertionError — not a syntax error.

2. **Confirm the failure.** Actually run `pytest` and observe the failure. This verifies the test is real.

3. **Implement the minimum code to pass.** No gold-plating. Just enough to make the test green.

4. **Refactor.** Clean up the implementation without breaking tests.

5. **Commit in chunks.** At least one commit that is primarily tests, and one that is primarily implementation.

## Test Layout

```
tests/
  unit/          # Fast tests for pure logic (no I/O, no DB, no model)
  integration/   # Tests that use real SQLite or real FastAPI test client
  e2e/           # End-to-end smoke tests covering a full user flow
  conftest.py    # Shared fixtures
```

## Mocking Policy

- ML model: always mocked in API and chat service tests. TF inference is slow and requires an artifact on disk. Tests should not depend on a trained model existing.
- Database: isolated in-memory SQLite using `StaticPool`. Each test fixture gets its own fresh database.
- NLTK: real NLTK is used in preprocessing tests. `scripts/download_nltk_data.py` must be run once before the test suite.

## Running Tests

```bash
# All tests
make test

# Specific suite
pytest tests/unit -q
pytest tests/integration -q
pytest tests/e2e -q  # requires trained artifact

# With coverage
make test-cov
```

## What Is Not Tested

- The Streamlit demo UI (no headless browser testing setup)
- TF training convergence (training is verified manually)
- NLTK downloads (download script is run separately)

These exclusions are intentional — testing them would add fragility without meaningful protection.
