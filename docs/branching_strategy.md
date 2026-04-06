# Branching Strategy

IntelliChat uses a trunk-based development approach with short-lived feature branches.

## Permanent Branches

- **main**: stable, release-ready code only. Tagged with version numbers.
- **develop**: integration branch. All feature work merges here first.

## Working Branch Naming

| Prefix | Use |
|--------|-----|
| `feature/` | New functionality |
| `chore/` | Tooling, config, infrastructure |
| `fix/` | Bug fixes discovered after merge |
| `docs/` | Documentation-only changes |

## Workflow

1. Branch from `develop`:
   ```bash
   git checkout develop
   git checkout -b feature/my-feature
   ```

2. Work in small commits using [Conventional Commits](https://www.conventionalcommits.org/).

3. Run quality gates before merging:
   ```bash
   make format
   make lint
   make typecheck
   make test
   ```

4. Merge back into `develop` with `--no-ff`:
   ```bash
   git checkout develop
   git merge --no-ff feature/my-feature -m "feat: merge my-feature into develop"
   git branch -d feature/my-feature
   ```

5. When develop is stable, merge into main and tag:
   ```bash
   git checkout main
   git merge --no-ff develop -m "release: v1.0.0"
   git tag v1.0.0
   ```

## Commit Message Convention

```
<type>: <short description>

Types: feat, fix, test, refactor, docs, chore, ci
```

Each commit should have a single clear purpose. A TDD workflow produces a natural commit sequence: test → implementation → refactor.
