# Deployment and releases

## Launch the web app

On Linux (amd64), with Docker running, Docker access without `sudo`, and `curl`
installed, deploy without cloning the repository:

```sh
curl -fsSLO https://raw.githubusercontent.com/autoaihub/BioAutoML-FAST/main/run-docker.sh &&
bash run-docker.sh
```

On first interactive setup the launcher prompts for optional API keys. Press Enter to skip either service.
When the previous deployment’s web container still exists, the launcher asks `Reuse credentials and settings from the previous deployment? [y/n] (default y):`. Press Enter to reuse its API credentials, mounts, signing configuration, published address and port, and sample-limit setting. This skips the dataset download. Explicit path, address, port, and API-key environment settings take precedence on reuse, including an empty API key to disable a service. Enter `n` to go through setup again. After `--delete`, enter any API keys again on the next setup.
The launcher creates persistent directories under `App/` beside the script.
Datasets and pretrained models are optional; the Model Repository displays a warning
until its data is supplied. You can inspect `run-docker.sh` before executing it.
Later, run `bash run-docker.sh` again from this directory to pull and deploy updates.

From a repository checkout, start a local instance with:

```sh
./run-docker.sh
```

## Install the model repository

Interactive yes/no prompts accept lowercase `y`, lowercase `n`, or Enter for the displayed default. During setup the launcher asks:

```text
Download and configure model repository now? [y/n] (default n):
```

Enter `y` to download and install the model-repository data automatically,
or press Enter to skip. No flag is needed. Non-interactive launches skip this step.
Choosing `y` downloads `datasets_run1_complete.tar.zst` from Zenodo, verifies
its SHA-256 checksum, and extracts it into `App/datasets` (or `DATASETS_DIR`).
It uses the reviewed version linked from the [all-versions DOI](https://doi.org/10.5281/zenodo.20349210),
with the record and checksum pinned in `deployment/install_datasets.py`.
Allow about **113 GiB free**: the download is 9.44 GiB and extraction is about
100 GiB. The archive is cached under `${XDG_CACHE_HOME:-$HOME/.cache}/bioautoml-fast/datasets`;
set `DATASETS_CACHE_DIR` to change that location. Interrupted downloads resume on
the next launch when you enter `y` again. Installation preserves identical existing files and stops on
conflicting files; use a separate `DATASETS_DIR` in that case. Completed installations
are reused when you enter `y` again.
Download, installation, or signing failure stops deployment before existing containers are stopped.
The installer runs inside the image, so host Python and Zstandard are not required.
Use an image built after this option was added, or use `--build` from this checkout.
After installation, the launcher automatically signs the 64 Run 1 models with your deployment key before starting the app. An offline container checks each model against the release manifest and verifies its contents without loading the estimator. On repeat setup it verifies existing trusted signatures and signs any remaining unsigned release models. The cached Zenodo archive stays unchanged.

## Configure the sample limit

The next prompt is `Keep the 5,000-sample limit per set? [y/n] (default y):`. Press Enter on a fresh deployment to keep the limit, or answer **n** to disable it. Training and test/prediction sets each have their own allowance of 5,000 FASTA sequences or CSV data rows across all files. Repository predictions use the same limit. This choice affects only the web sample count. Upload size limits, input validation, and job timeouts still apply.

The launcher saves the choice in `STATE_DIR/sample-limit`. On later deployments Enter keeps the saved choice, and an interactive answer can change it. Non-interactive launches use the saved choice or enable the limit on first setup.

## Update or remove a deployment

Open `http://localhost:8501`. The script pulls `ghcr.io/autoaihub/bioautoml-fast:latest`
and replaces both containers; running jobs are interrupted. Jobs and database
files remain in local bind-mounted directories. A failed download leaves the
existing containers running. Local source code does not override the published image.
See `./run-docker.sh --help` for options.

Use `IMAGE_NAME=ghcr.io/autoaihub/bioautoml-fast:sha-<full-commit> ./run-docker.sh`
to select a particular build, or specify an image digest for an exact deployment.
With a full repository checkout, build locally using `./run-docker.sh --build`. For local UI development
with source mounts and live reload, use `./run-docker.sh --dev`.

To stop and remove both application containers and the image without rebuilding:

```sh
./run-docker.sh --delete
```

Running container jobs are interrupted. Local jobs, database files, datasets,
and signing keys are preserved. If you used custom `CONTAINER_NAME` or
`IMAGE_NAME` values, supply the same values when deleting the deployment.
For the default local-build image, use `./run-docker.sh --build --delete`.

## Optional service credentials

During fresh interactive setup, the launcher prompts for the Blablador and Mailgun API
keys with hidden input. Press Enter or enter only whitespace to skip a service.
Your answers replace any inherited API-key values, so a blank answer always
means no key. Entered values are not written to a configuration file or shell
history.

For automated launches without a terminal on standard input, no prompts are
shown; export `BLABLADOR_API_KEY` and `MAILGUN_API_KEY` beforehand if needed.

## Model signing and verification

The launcher asks for an optional Ed25519 private-key file. Press Enter to reuse
or create `./.bioautoml/signing.pem` under your **current working directory**.
This is the only file stored in `.bioautoml/` and the only secret to back up.
Existing deployments keep their mounted key directory unless you explicitly
select another key or `MODEL_KEYS_DIR`. Supplied keys are copied into the protected
key directory; existing private keys are never overwritten. Incomplete or
mismatched key sets stop startup before any running containers are replaced.
Key setup runs through Docker. The offline setup container and the training
worker receive the signing key through read-only mounts. The web container
receives the public verification keys.

To use a different directory or restore keys from another machine:

```sh
MODEL_KEYS_DIR=/absolute/private/location/bioautoml-keys ./run-docker.sh
# Non-interactive import into a new directory:
MODEL_SIGNING_KEY=/private/signing.pem MODEL_KEYS_DIR=/private/new-keys ./run-docker.sh
```

To create keys manually from a clone with the project environment installed:

```sh
pixi run keys-create
pixi run keys-delete
```

`keys-create` creates `.bioautoml/signing.pem`, asking for confirmation before
replacing an existing private key. It automatically adds the matching public key
to `deployment/official_public_keys.json`, retaining previous public keys so
previously signed models remain verifiable. Explicit revocations are preserved.
Commit the public-key file and rebuild/publish the
image to distribute the updated trust; restart deployments to use the new key.
Never commit the private key. `keys-delete` confirms before deleting
only `signing.pem`; public keys and existing model trust are unchanged.
Revoke a compromised key explicitly using the public-key file's `revoked` list.
Back up the private key first:
replacement and deletion cannot be undone without a backup.

Normal launcher runs never replace existing keys or edit the bundled public keys. Pass
`MODEL_TRUSTED_KEYS=/path/to/previous/trusted_keys.json` on the first launch to retain
the previous public keys for existing models. Additional trust is persisted in the
automatically managed public verification configuration under
`${XDG_CONFIG_HOME:-$HOME/.config}/bioautoml-fast/verification/<container>/`.
It contains no private key and is mounted read-only. The public key and signer ID
are derived from `signing.pem`; they need no separate files. Custom trust/revocation
settings should also be backed up if you configure them.
The bundled `deployment/official_public_keys.json` and local public keys are merged
for verification on each launch; revocations take precedence. Local keys are **not**
automatically trusted by other deployments or the official server unless their
public keys are distributed there. Creating keys does not sign existing unsigned models.

Back up `signing.pem` securely. `.bioautoml/` is excluded from Git and Docker
builds; private files use owner-only permissions. Never publish private keys.
CLI training does not require signing keys. `App/datasets/references.bib` is included in the repository;
trained model files must be supplied separately for the model repository.
The launcher resolves `App/datasets` and mounts the whole directory read-only
at `/app/App/datasets`. Set `DATASETS_DIR` to use a different repository directory.
Unsigned CLI benchmark artifacts still require trusted signing before web
loading; linking them does not bypass model verification.

## Continuous integration

GitHub Actions checks pull requests and pushes to the default branch by running
`run-docker.sh --build` with isolated containers and temporary data. It checks
Streamlit, Redis, both workers, CLI startup, and the interface in Chromium, then
trains a small example through the normal job queue with tuning enabled.

Before publishing, add the private PEM file as the repository Actions secret
`EXAMPLE_MODEL_SIGNING_KEY` (Settings → Secrets and variables → Actions). It must
match a trusted public key in `deployment/official_public_keys.json`. Only
default-branch pushes receive this secret; pull requests use disposable keys.
CI mounts the private key for signing. The published image contains only public
verification material and the signed example.

The published image includes the signed example results. On startup they are
installed into the persistent jobs directory and registered for the **Example**
button in Jobs. **Home → Use example** loads the same signed Model 22 and its
labeled test FASTAs, including on installations without Zenodo datasets. With the
model repository installed, **Model Repository → Use example** offers matching
prediction FASTAs for Models 2, 55, and 60. The bundled job is exempt from
automatic expiry. CI tests installation on empty storage, prediction, and restart
without a private key.

Successful default-branch pushes publish the same tested image to GitHub Container
Registry as `ghcr.io/autoaihub/bioautoml-fast:latest` and `:sha-<full-commit>`.
Pull requests only build and test; they never publish. Publication uses GitHub's
automatic `GITHUB_TOKEN`, not a personal token. After the first publication, set
the package visibility to **Public** in GitHub Packages to allow downloads without
logging in. Until an image is published, use `./run-docker.sh --build`.
Images are built for Linux amd64; other architectures require a local build with
compatible dependencies. Publishing does not restart deployed applications:
run the launcher on the deployment machine when you are ready to update.
