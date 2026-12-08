## What and why

<!-- One or two sentences: what changes and what problem it solves. -->

## Checks

- [ ] `ruff check pathwiser tests` and `ruff format --check pathwiser tests` pass
- [ ] `python -m unittest discover -s tests -t .` passes
- [ ] New behaviour has tests; a model or data change names the dataset version and shows the measurement
- [ ] `CHANGELOG.md` has an entry under *Unreleased* for anything a user can see
- [ ] No raw third-party data, model weights or secrets are committed
- [ ] Commits follow `type: summary` (see CONTRIBUTING.md)
