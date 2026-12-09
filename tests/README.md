# Tests

## Snapshot tests

`test_snapshots.py` pins what every parser emits, so that any change under
`dwdparse/` that alters parser output fails the suite.

- Small fixtures (`tests/data/`): the full output of each parser is compared
  with a snapshot. Radar grids are summarised (shape, value range, hash).
- Large files: real, full-size DWD files, frozen in the release assets of
  [dwdparse-testdata](https://github.com/Hochfrequenz/dwdparse-testdata/releases/tag/v1.0.0)
  (release `v1.0.0`) and pinned by SHA-256 in `testdata_manifest.json`. For each file the
  snapshot holds a digest: record count, one hash over all records, a
  per-field summary and the first and last records. These tests use the
  frozen real DWD station list instead of the five-station mock.
- Coverage guards: every parser class needs a small and a large case (or a
  stated exemption), and every frozen file must be used.

## Running

    uv sync --all-extras       # once: create .venv with the locked dev tools
    uv run pytest              # everything, large files included
    uv run pytest -m "not large"   # leave out the tests marked `large`

The pytest marker `large` marks every test that needs a frozen real file.

The large files are downloaded once (about 154 MB), verified against the
manifest and cached in `.cache/testdata/`. Set `DWDPARSE_TESTDATA_DIR` to use
another directory. A missing or corrupt file makes the tests fail. They are
never skipped.

## Updating snapshots

Only when a change in parser output is intended:

    uv run pytest --snapshot-update

Then review the diff of `tests/__snapshots__/` before committing.

## Adding or replacing a frozen file

Released files are never replaced. Download the new file set with
`tools/freeze.py` in the data repo, publish it as a new release tag there,
then update `base_url` and the file entries in `testdata_manifest.json`, the
large cases in `test_snapshots.py`, and regenerate the snapshots.

## Source and licence

The large test files come from Deutscher Wetterdienst (DWD) and are used
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), see the
[DWD legal notice](https://www.dwd.de/copyright) and the
[data repository](https://github.com/Hochfrequenz/dwdparse-testdata).

For the snapshots in `tests/__snapshots__/`:
Based on data from Deutscher Wetterdienst, parsed and summarised.
In the large-file digests, the free-text fields of the official warnings
(headline, description, instruction) appear only as hashes.
