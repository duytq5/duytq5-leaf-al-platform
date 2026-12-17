# leaf-al-platform

Proof-of-concept active-learning (AL) MLOps platform for leaf-disease image
classification (RoCoLe coffee and a Vietnamese durian dataset; DeiT-Tiny by
default, any timm model works).
AWS orchestrates and stores, a local RTX 5070 trains and scores, and a mobile app
uploads images and downloads ONNX models.

## Layout

| Path | What lives there |
| --- | --- |
| `common/` | Shared Pydantic models: SQS job messages, Edge API bodies, model manifest, training config, S3 key layout |
| `db/` | Postgres schema (`db/migrations/*.sql`), migration runner, dataset seed script |
| `selection/` | Selection strategy registry (`@register("name")`) and the built-in strategies |
| `worker/` | GPU worker: the agent long-polls SQS and runs each `train` / `score` / `export` job in its worker image (`worker/Dockerfile`) |
| `api/` | Edge and Admin API: one FastAPI Lambda behind the HTTP API (`/v1/me`, public `/v1/crops` and `/v1/devices/config`, uploads through `/v1/captures`; read-only `/v1/rounds/...` for labelers and admins, `/v1/datasets/{name}/versions` for admins) |
| `lambdas/` | Lambda handlers: the `al-round` steps (`round.py`), the label step and Label Studio webhook (`labeling.py`, `label_studio_hook.py`), upload validation (`upload.py`), the `model-release` steps (`release.py`) |
| `infra/` | AWS CDK app (Python), one stack: `LeafAlPlatform` |
| `deploy/ec2/` | Docker Compose for the single EC2 instance: Postgres, MLflow, Label Studio behind Caddy and oauth2-proxy |
| `cli/` | Operator CLI `al` |
| `configs/datasets/` | YAML dataset configs: the class list (code + display name) and the fixed train/val/test split |
| `recipes/` | Training recipes: a registered `TrainRecipe` with its `Params` per model family (`al recipes`) |
| `configs/examples/` | An example round config; real round files live in the ops repo's `configs/rounds/` |
| `tests/` | Unit tests |

## Development

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra infra        # core + dev tools + CDK
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Extras: `worker` (torch, timm, mlflow, onnx), `lambdas` (boto3), `infra` (aws-cdk-lib).
`uv sync --extra worker` runs the train, score and export tests on the CPU.
On the GPU machine the jobs run in the worker image (`worker/Dockerfile`);
the agent itself needs no extra (docs/aws-setup.md, "Run the worker").

No AWS credentials are needed to build, lint or test. CDK synth also runs
offline: `source .venv/bin/activate && npx aws-cdk synth`.

### Local services

```bash
cd deploy/ec2
cp .env.example .env         # local values only; never commit .env
./make-tls.sh                # self-signed Postgres certificate in ./tls (gitignored)
docker compose up -d
```

Postgres only accepts network connections over TLS, MLflow's included. To run
the database tests against it:

```bash
. deploy/ec2/.env
export TEST_DATABASE_URL="postgresql://al:$POSTGRES_PASSWORD@127.0.0.1:5432/al?sslmode=verify-full&sslrootcert=deploy/ec2/tls/ca.crt"
uv run pytest                # without TEST_DATABASE_URL the database tests are skipped
```

### Database and seed data

```bash
export DATABASE_URL=...      # as above, or the EC2 one from docs/aws-setup.md
uv run al db migrate         # create or update the tables; safe to re-run
uv run al seed configs/datasets/rocole.yaml <image-dir> --dry-run   # show the split
uv run al seed configs/datasets/rocole.yaml <image-dir> --bucket <data-bucket>
```

`<image-dir>` has one sub-folder of JPEGs per class, named by the class code in the dataset
config. The seed uploads each image to `raw/<dataset>/<sha256>.jpg`, then records
it with a split that is stratified per class and fixed by the split seed.
With `split.group_pattern` (RoCoLe: `^(C\d+P\d+)`), all images of one plant
land in the same split, so views of one leaf never sit in both train and test.
Byte-identical copies count once, and an image filed under two classes is left
out entirely (RoCoLe has 12 such pairs; the research code drops them too).
Re-running it skips what is already there, and an image keeps its first split.
The dataset config names its crop (`crop: coffee`); the seed adds or renames the
crops listed in `configs/crops.yaml` and fails on an unknown crop code.
Train images become the AL pool (`unlabeled`), with their ground truth only in
`oracle_labels`, except a small initial set (`split.initial_labeled`, 10 % of
each class's train images for RoCoLe) that is labeled at seeding. Val and test
images are `labeled` and can never enter the pool (a database constraint
enforces it). The seed also creates dataset version v0 (the seed labels: val,
test and the initial train set), which the first round trains on. Each round's merge step makes
the next version, and `labels` is append-only, so any version can be rebuilt or
rolled back to.

### AWS

Nothing is deployed from this repo automatically. The owner runs the AWS
steps by hand; the exact commands are in [docs/aws-setup.md](docs/aws-setup.md).

## Choosing training and selection per round

Neither training nor selection is hardcoded. Before each round you look at the
data and the latest scores, then write a round config:

```yaml
dataset: rocole
train: {recipe: timm_classifier, params: {epochs: 20}}   # base_model: models:/<name>@champion
selection: {strategy: random, params: {}, k: 50, seed: 42}
```

```bash
uv run al recipes                                      # training recipes and their parameters
uv run al strategies                                   # names, required inputs, parameters
uv run al check-round configs/examples/round.yaml      # validate before starting
```

Unknown recipes or strategies, misspelled parameters and invalid k are
rejected. The chosen values are stored on the round's row and its model
version, so every round can be reproduced. A round starts when its config
merges to `main` of the ops repo.

## Rules

- POC scope: no services or features beyond the design doc without the owner's say.
- Jobs and Lambdas are retry-safe (SQS can deliver twice; the app retries uploads).
- Test-split images never enter the AL pool or Label Studio.
- One class list per dataset (machine `code` + readable `display_name`); the order of the codes is the model's output order and is copied into the manifest.
- Buckets are private, uploads land in `incoming/` first, secrets live in SSM Parameter Store and are never committed.
- Cost: the EC2 instance is the only always-on resource; stop it when idle. Lambdas that use Postgres run in a private subnet with no NAT gateway (S3 through a free gateway endpoint).

## Roadmap

1. **AL loop** (production only): a merged round config trains on the GPU worker, selects k images and waits for the expert's labels in Label Studio.
2. **Labeling and edge upload**: an app-uploaded image is labeled in Label Studio in the next round and used in training.
3. **Model update to mobile**: merging a release file makes the app download the new model; reverting it restores the previous one.
