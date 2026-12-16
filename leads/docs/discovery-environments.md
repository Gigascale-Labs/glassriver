# Discovery: Environments

Collect releases that run several language model agents together, such as social simulations, games, markets and communication testbeds. The GlassBay `catalogs/spec.json` defines the fields and the public metadata sources. The collector records paper, repository and collection leads for later review. Human sources such as AI Village stay in the coverage report for manual inspection.

Run collection from Glassriver with a separate GlassBay staging checkout that contains the Environments spec:

```sh
GLASSBAY_DIR=/path/to/glassbay-staging python3 leads/catalog_collect.py \
  leads/research/catalog-ledgers --catalog environments --backfill --force
```

Use `--limit 5` for a sample and `--source` to select a source. The command writes `environments.json` in the ledger directory. Read the coverage record before using the shortlist. Source errors and empty responses leave no evidence of absence. Paper titles and abstracts need an environment topic signal. Existing release keys, screening and ranking rules apply.

Environments is still planned. Only an explicit `--catalog environments` collects it. Gate the resulting candidates in W4 after the local model is selected. A release should let researchers run several agents or build a setting for them. A paper without a public runnable release, static logs, or single-agent tasks do not meet that scope.
