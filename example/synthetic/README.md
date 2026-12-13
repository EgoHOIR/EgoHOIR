# Synthetic demo

A procedural example — fixed seeds, no benchmark data, no real ground
truth, no real RGB. Its reference is **not** benchmark GT and nothing run
on it is an official result; it exists so the whole submission path can be
exercised without any source data, in the base environment (`numpy` only).
Array definitions: [`SPEC.md`](../../SPEC.md).

`$EVAL` is the package root. Work in a scratch directory:

```bash
EVAL=/path/to/egohoir-eval
mkdir -p demo && cd demo

# 1) generate everything
python $EVAL/example/synthetic/generate_demo.py --output ./syn
```

Writes `syn/ground_truth.npz` (synthetic reference), `syn/prediction.npz`
(hand–object track), `syn/prediction_hand_only.npz` (hand-only track),
`syn/demo_manifest.tsv` (the clip `demo`, 150 frames, in the Source
Manifest's columns — so the same tools run on it unchanged) and
`syn/reference.jsonl` (the pair, for `evaluate_benchmark.py`).

## Validate predictions and build a submission

```bash
# 2) one <slice_id>.npz per clip, named as the manifest's slice_id
mkdir -p predictions predictions_hoi
cp syn/prediction_hand_only.npz predictions/demo.npz        # hand-only track
cp syn/prediction.npz predictions_hoi/demo.npz             # hand–object track

# 3) format check (no GT needed)
python $EVAL/tools/validate_predictions.py --predictions ./predictions \
    --manifest syn/demo_manifest.tsv --benchmark egohoir-v1-native-hand

# 4) your training-data declaration — copy the template and fill it in truthfully;
#    the packager refuses it unfilled and never fills anything in for you
cp $EVAL/schemas/declaration.example.json declaration.json

# 5) build the submission (validates first, re-verifies the archive),
#    then run the bundle gate on the finished ZIP
python $EVAL/tools/pack_submission.py --predictions ./predictions \
    --manifest syn/demo_manifest.tsv --benchmark egohoir-v1-native-hand \
    --method-name "my-method" --contact "me@example.org" \
    --declaration declaration.json --output submission.zip
python $EVAL/tools/validate_submission.py submission.zip \
    --manifest syn/demo_manifest.tsv
```

The hand–object track is the same three commands with `./predictions_hoi`
and `egohoir-v1-native-hoi`:

```bash
python $EVAL/tools/validate_predictions.py --predictions ./predictions_hoi \
    --manifest syn/demo_manifest.tsv --benchmark egohoir-v1-native-hoi
python $EVAL/tools/pack_submission.py --predictions ./predictions_hoi \
    --manifest syn/demo_manifest.tsv --benchmark egohoir-v1-native-hoi \
    --method-name "my-method" --contact "me@example.org" \
    --declaration declaration.json --output submission_hoi.zip
python $EVAL/tools/validate_submission.py submission_hoi.zip \
    --manifest syn/demo_manifest.tsv
```

The track contract is enforced by both tools — a hand-only file under the
hand–object benchmark is refused (exit 1):

```bash
python $EVAL/tools/validate_predictions.py --predictions ./predictions \
    --manifest syn/demo_manifest.tsv --benchmark egohoir-v1-native-hoi
```

## Optional: local evaluation (evaluation environment)

Not a participation step — it runs the evaluator on the demo pair. The
prediction is the reference plus two known errors: the hands shifted by
8 mm, the object pose turned by 0.03 rad and shifted by 4 mm.

```bash
python $EVAL/evaluate.py syn/prediction.npz syn/ground_truth.npz --output report.json
python $EVAL/evaluate_benchmark.py --benchmark egohoir-v1-native-hoi --manifest syn/reference.jsonl \
    --predictions ./predictions_hoi --track hand_object --output ./results
```

`report.json` holds the results of the one clip; `results/summary.json`
holds the score over the demo population.
