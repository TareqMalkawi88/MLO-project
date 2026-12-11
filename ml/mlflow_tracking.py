"""Run model training and track the experiment with MLflow Tracing."""

import os

import mlflow
import mlflow.sklearn
from mlflow.entities import SpanType

from train import run_training, save_artifacts
from promotion_gate import check_promotion


TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000",
)
EXPERIMENT_ID = os.getenv("MLFLOW_EXPERIMENT_ID", "1")


def run_tracked_training():
    """Configure the existing experiment before starting the trace."""

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(experiment_id=EXPERIMENT_ID)

    return _run_tracked_training()


@mlflow.trace(name="run_tracked_training", span_type=SpanType.CHAIN)
def _run_tracked_training():
    """Train, evaluate, promote, and log the model."""

    with mlflow.start_run(run_name="model-training") as run:

        with mlflow.start_span(
            name="train_candidate_model",
            span_type=SpanType.CHAIN,
        ) as span:
            span.set_inputs({"task": "breast_cancer_classification"})

            result = run_training()

            span.set_outputs({
                "best_model": result["best_model"],
                "cv_f1": result["cv_f1"],
                "test_metrics": result["metrics"],
            })

        promotion = check_promotion(result["metrics"]["f1"])

        mlflow.set_tag("promotion_status", promotion["status"])
        mlflow.set_tag("promoted", str(promotion["promoted"]).lower())
        mlflow.log_metric("candidate_f1", result["metrics"]["f1"])

        if promotion["previous_f1"] is not None:
            mlflow.log_metric(
                "previous_production_f1",
                promotion["previous_f1"],
            )

        mlflow.log_params(result["params"])
        mlflow.log_param("best_model", result["best_model"])
        mlflow.log_param("cv_folds", 5)

        for model_name, score in result["cv_f1"].items():
            mlflow.log_metric(f"cv_f1_{model_name}", score)

        mlflow.log_metrics(result["metrics"])

        
        mlflow.sklearn.log_model(
            sk_model=result["model"],
            name="model",
        )

        
        if promotion["promoted"]:
            save_artifacts(result)

            mlflow.log_artifact("ml/artifacts/metrics.json")
            mlflow.log_artifact("ml/artifacts/feature_schema.json")

            print("New model promoted successfully!")

        else:
            print(
                "Model rejected. "
                "Previous production model is preserved."
            )

        
        mlflow.log_artifact(
            "ml/artifacts/production_baseline.json"
        )

        print("\nMLflow run completed.")
        print(f"Run ID: {run.info.run_id}")
        print(f"Best model: {result['best_model']}")
        print(f"Test metrics: {result['metrics']}")
        print(f"Promotion status: {promotion['status']}")

        return run.info.run_id


if __name__ == "__main__":
    run_id = run_tracked_training()

    trace_id = mlflow.get_last_active_trace_id()

    if trace_id is None:
        raise RuntimeError("MLflow did not produce a trace.")

    mlflow.flush_trace_async_logging()
    trace = mlflow.get_trace(trace_id)

    if trace.info.experiment_id != EXPERIMENT_ID:
        raise RuntimeError(
            f"Trace was sent to unexpected experiment: "
            f"{trace.info.experiment_id}"
        )

    if not trace.data.spans:
        raise RuntimeError("The persisted trace contains no spans.")

    print("\nTrace verification successful.")
    print(f"Run ID: {run_id}")
    print(f"Trace ID: {trace_id}")
    print(f"Experiment ID: {trace.info.experiment_id}")
    print(f"Number of spans: {len(trace.data.spans)}")
