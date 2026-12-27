"""Runnable Python SDK example (offline, CPU-only, zero downloads)."""

from pathlib import Path

from bitvigil import BaselineConfig, CampaignConfig, Experiment, MissionProfile


def main() -> None:
    cfg = CampaignConfig(
        campaign_id="sdk-offline-demo",
        baseline=BaselineConfig(
            experiment_name="sdk-demo-base",
            model_name="mobilenet_v3_small",
            weights_source="none",
            dataset_kind="synthetic",
            batch_size=2,
            max_samples=2,
            seed=42,
        ),
        strategy="stratified_by_layer",
        num_trials=2,
        values_per_trial=1,
        bits_per_value=1,
        bit_field="sign",
        target_tensors=["features.0.0.weight", "classifier.3.weight"],
        seed=42,
        bootstrap_resamples=200,
    )
    exp = Experiment.from_config(cfg)
    result = exp.run(output_dir=Path(".bitvigil/runs/sdk-offline-demo"))
    profile = MissionProfile(
        profile_id="demo-research",
        name="Demo Research Profile",
        intended_application="Offline SDK verification (not safety certification)",
        min_completed_trials=2,
    )
    gate = exp.evaluate_gate(profile)
    print(f"Campaign status: {result.status} | Gate outcome: {gate.overall_outcome}")


if __name__ == "__main__":
    main()
