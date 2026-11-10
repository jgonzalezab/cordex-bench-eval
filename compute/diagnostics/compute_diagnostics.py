from cordex_bench_eval import (
    SubmissionCatalog,
    Evaluator,
)

from cordex_bench_eval.config import load_config_file

########################################################################################
# CONFIGURATION

CONFIG_PATH = "/lustre/gmeteo/WORK/abadj/cordex-bench-eval/configs/config.json"
METRICS_PATH = "/lustre/gmeteo/WORK/abadj/cordex-bench-eval/configs/metrics.json"

DOMAINS = ["ALPS_Domain", "NZ_Domain", "SA_Domain"]

# Evaluation experiments for each training experiment based on the benchmark specification
EVALUATION_EXPERIMENTS = {
    "ESD_pseudo_reality": [
        "Perfect_cross_validation",
        "Imperfect_cross_validation",
        "Perfect_extrapolation",
        "Imperfect_extrapolation",
        "Perfect_extrapolation_GCM_transferability",
    ],
    "Emulator_hist_future": [
        "Perfect_cross_validation",
        "Imperfect_cross_validation",
        "Perfect_interpolation",
        "Imperfect_interpolation",
        "Perfect_interpolation_GCM_transferability",
        "Imperfect_interpolation_GCM_transferability",
    ],
}

METRICS_BY_VARIABLE = {
    "pr": [
        "rmse",
        "mean_bias",
        "sdii_bias",
        "rx1day_bias",
        "lag1_corr_bias",
        "ralsd",
        "lhd",
    ],
    "tasmax": [
        "rmse",
        "mean_bias",
        "txx_bias",
        "lag1_corr_bias",
        "ralsd",
        "perkins_skill_score",
        "interannual_var_bias",
    ],
}

# Set to True to recompute metrics even if they already exist
RECOMPUTE_EXISTING = True

# Models to compute diagnostics for
models_to_evaluate = ["ULL_SDXL"]

########################################################################################
# LOAD CONFIGURATION AND CATALOG

config = load_config_file(CONFIG_PATH)
catalog = SubmissionCatalog(config.catalog_path)

# COMPUTE DIAGNOSTICS

evaluator = Evaluator(config=config,
                      catalog=catalog,
                      metrics_registry_path=METRICS_PATH,
                      ml_benchmark_path=config.mlbenchmark_path)

for training_experiment, evaluation_experiments in EVALUATION_EXPERIMENTS.items():
    for variable, metrics in METRICS_BY_VARIABLE.items():
        evaluation_report = evaluator.evaluate_multiple(
            submission_names=models_to_evaluate,
            domain=DOMAINS,
            training_experiment=training_experiment,
            evaluation_experiment=evaluation_experiments,
            variable=variable,
            metrics=metrics,
            recompute_existing=RECOMPUTE_EXISTING,
        )
        print(f"[{variable}|{training_experiment}] {evaluation_report}")
