"""
Submits the SLM pretraining job to Vertex AI as a Custom Job on 4x L4 Spot VMs.
"""

from google.cloud import aiplatform
from google.cloud import secretmanager
from google.cloud.aiplatform_v1.types import custom_job as gca_custom_job_compat

# --- Fill these in for your project ---
PROJECT_ID = "project-f1adb067-041d-43f6-8a2"
REGION = "us-central1"                          # must have L4 (g2-standard) quota/availability
# switch region to us-east4 for lower prices
STAGING_BUCKET = "gs://staging_bkt_pretrain"     # used for job staging, not training data
IMAGE_URI = "us-docker.pkg.dev/project-f1adb067-041d-43f6-8a2/slm-v1/model:latest"
SERVICE_ACCOUNT = "411913577608-compute@developer.gserviceaccount.com"
WANDB_SECRET_NAME = "projects/project-f1adb067-041d-43f6-8a2/secrets/wandb-api-key/versions/latest"


# --- Hyperparameters -> mapped 1:1 to training_script.py's argparse flags ---
HYPERPARAMS = {
    "lr": 0.0004,
    "accumulation_steps": 2,    # Attempting to line this up the batch size
    "max_steps": 10000,
    "batch_size": 8,      # Increased from 2
    "eval_iter": 100,
    "eval_freq_steps": 250,
    "save_freq_steps": 1000,
    "training_data_bucket": "smollm_datasets",
    "save_model_to_bucket": "model_chkpts",
    "context_length": 1152,
    "num_gpu_workers": 4,
    "resume_from": None,           # set to a gs:// checkpoint path to resume manually
    "warmup_steps": 200,
    "decay_steps": 1000,
    "min_lr_ratio": 0.1,
    "decay_style": "linear",
}

def fetch_wandb_api_key(secret_version_name: str) -> str:
    """Reads the WANDB_API_KEY from Secret Manager at submit time."""
    client = secretmanager.SecretManagerServiceClient()
    response = client.access_secret_version(name=secret_version_name)
    wandb_secret = response.payload.data.decode("UTF-8")
    print("Successfully retrieved wandb api key from secret manager")
    return wandb_secret

def build_args(hyperparams: dict) -> list:
    """Flattens the hyperparameter dict into CLI args for argparse."""
    args = []
    for key, value in hyperparams.items():
        if value is None:
            continue  # skip args left at None (e.g. resume_from when starting fresh)
        args.append(f"--{key}")
        args.append(str(value))
    return args


def main():
    aiplatform.init(project=PROJECT_ID, location=REGION, staging_bucket=STAGING_BUCKET)

    worker_pool_specs = [
        {
            "machine_spec": {
                "machine_type": "g2-standard-48",   # the whole machine, not per-GPU: 48 vCPU / 192GB / 4x L4
                "accelerator_type": "NVIDIA_L4",
                "accelerator_count": 4,
            },
            "replica_count": 1,
            "container_spec": {
                "image_uri": IMAGE_URI,
                # No "command" here -- leaving it unset means Vertex uses the image's own
                # ENTRYPOINT (torchrun --nproc_per_node=4 training_script.py), and "args"
                # below gets appended after it, same as `docker run image ARGS...`.
                "args": build_args(HYPERPARAMS),
                "env": [
                    {"name": "WANDB_API_KEY", "value": fetch_wandb_api_key(WANDB_SECRET_NAME)},
                ],
            },
        }
    ]

    job = aiplatform.CustomJob(
        # display_name="slm-pretrain-spot-4xl4",
        display_name="slm-pretrain-4xl4",
        worker_pool_specs=worker_pool_specs,
        staging_bucket=STAGING_BUCKET,
    )

    job.run(
        service_account=SERVICE_ACCOUNT,
        #scheduling_strategy=gca_custom_job_compat.Scheduling.Strategy.SPOT,
        restart_job_on_worker_restart=True,  # required for DDP: restart ALL workers together, not just one
        timeout=7 * 24 * 60 * 60,            # optional: max total job wall-clock time in seconds (7 days is already the default)
        sync=False,                          # False = submit and return immediately; True = block and stream logs
    )

    job.wait_for_resource_creation()
    print(f"Submitted job: {job.resource_name}")


if __name__ == "__main__":
    main()
