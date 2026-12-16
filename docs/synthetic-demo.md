# Synthetic demo

A procedural example using fixed seeds, with no benchmark data, real GT or
real RGB. Its reference is **not** benchmark GT, and results obtained on it
are not official. The demo allows the full submission path to be exercised
without source data, in the base environment (`numpy` only).
Array definitions: [`docs/spec.md`](spec.md).

Run every command from the repository root through uv. `$D` is the demo's
scratch directory, matching `$D` in step 2 of the root README:

```bash
cd /path/to/egohoir-eval
D=/tmp/egohoir-demo && mkdir -p $D/predictions $D/predictions_hoi

# 1) generate everything
uv run egohoir-demo --output $D/syn
```

The command writes:

- `$D/syn/ground_truth.npz` — synthetic reference
- `$D/syn/prediction.npz` — hand–object track
- `$D/syn/prediction_hand_only.npz` — hand-only track
- `$D/syn/demo_manifest.tsv` — the `demo` clip (150 frames) with the Source Manifest columns
- `$D/syn/reference.jsonl` — the pair for `egohoir-evaluate-benchmark`

## Validate predictions and build a submission

```bash
# 2) one <slice_id>.npz per clip, named as the manifest's slice_id
cp $D/syn/prediction_hand_only.npz $D/predictions/demo.npz        # hand-only track
cp $D/syn/prediction.npz $D/predictions_hoi/demo.npz             # hand–object track

# 3) format check (no GT needed)
uv run egohoir-validate-predictions --predictions $D/predictions \
    --manifest $D/syn/demo_manifest.tsv --benchmark egohoir-v1-native-hand

# 4) training-data declaration — copy the template and fill it in truthfully;
#    the packager refuses it unfilled and never fills anything in
cp src/egohoir_eval/schemas/declaration.example.json $D/declaration.json

# 5) build the submission (validates first, re-verifies the archive),
#    then run the bundle gate on the finished ZIP
uv run egohoir-pack --predictions $D/predictions \
    --manifest $D/syn/demo_manifest.tsv --benchmark egohoir-v1-native-hand \
    --method-name "my-method" --contact "me@example.org" \
    --declaration $D/declaration.json --output $D/submission_hand.zip
uv run egohoir-validate-submission $D/submission_hand.zip \
    --manifest $D/syn/demo_manifest.tsv
```

The hand–object track is the same three commands with `$D/predictions_hoi`
and `egohoir-v1-native-hoi`:

```bash
uv run egohoir-validate-predictions --predictions $D/predictions_hoi \
    --manifest $D/syn/demo_manifest.tsv --benchmark egohoir-v1-native-hoi
uv run egohoir-pack --predictions $D/predictions_hoi \
    --manifest $D/syn/demo_manifest.tsv --benchmark egohoir-v1-native-hoi \
    --method-name "my-method" --contact "me@example.org" \
    --declaration $D/declaration.json --output $D/submission_hoi.zip
uv run egohoir-validate-submission $D/submission_hoi.zip \
    --manifest $D/syn/demo_manifest.tsv
```

Both tools enforce the track contract: a hand-only file under the
hand–object benchmark is rejected with exit code 1:

```bash
uv run egohoir-validate-predictions --predictions $D/predictions \
    --manifest $D/syn/demo_manifest.tsv --benchmark egohoir-v1-native-hoi
```

## Optional: local evaluation (evaluation environment)

This is not a participation step; it runs the evaluator on the demo pair.
The prediction is the reference plus two known errors: the hands shifted by
8 mm, and the object pose turned by 0.03 rad and shifted by 4 mm.

```bash
uv run --group eval egohoir-evaluate $D/syn/prediction.npz $D/syn/ground_truth.npz --output $D/report.json
uv run --group eval egohoir-evaluate-benchmark --benchmark egohoir-v1-native-hoi \
    --manifest $D/syn/reference.jsonl --predictions $D/predictions_hoi --output $D/results
```

`$D/report.json` holds the results of the one clip; `$D/results/summary.json`
holds the score over the demo population.
