"""Flask REST API for AAVAIL 30-day revenue forecasting.

Endpoints:
    POST /train
    POST /predict           JSON body: {"country": "all", "date": "YYYY-MM-DD"}
    GET  /logs/<filename>   Whitelisted log files only (blocks path traversal)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, request

from logger import ALLOWED_LOG_FILES, resolve_safe_log_path
from model import DEFAULT_DATA_DIR, DEFAULT_MODEL_DIR, model_load, model_predict, model_train


def create_app(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    model_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    test_mode: bool = False,
) -> Flask:
    """Create and configure the Flask application."""
    flask_app = Flask(__name__)
    flask_app.config["DATA_DIR"] = Path(data_dir)
    flask_app.config["MODEL_DIR"] = Path(model_dir) if model_dir is not None else None
    flask_app.config["LOG_DIR"] = Path(log_dir) if log_dir is not None else None
    flask_app.config["TEST_MODE"] = bool(test_mode)
    flask_app.config["MODEL_CACHE"] = {}

    def _get_loaded_models(use_test: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        cache_key = (
            str(flask_app.config["MODEL_DIR"] or (DEFAULT_MODEL_DIR if not use_test else "models_test")),
            use_test,
        )
        if cache_key not in flask_app.config["MODEL_CACHE"]:
            all_data, all_models = model_load(
                model_dir=flask_app.config["MODEL_DIR"],
                test=use_test,
            )
            flask_app.config["MODEL_CACHE"][cache_key] = (all_data, all_models)
        return flask_app.config["MODEL_CACHE"][cache_key]

    @flask_app.route("/health", methods=["GET"])
    def health() -> tuple[Response, int]:
        return jsonify({"status": "ok"}), 200

    @flask_app.route("/train", methods=["POST"])
    def train_endpoint() -> tuple[Response, int]:
        payload = request.get_json(silent=True)
        if payload is not None and not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400

        payload = payload or {}
        use_test = bool(payload.get("test", flask_app.config["TEST_MODE"]))
        data_path = flask_app.config["DATA_DIR"]

        try:
            meta = model_train(
                data_dir=data_path,
                test=use_test,
                model_dir=flask_app.config["MODEL_DIR"],
                log_dir=flask_app.config["LOG_DIR"],
            )
            # Clear cache so subsequent /predict loads freshly trained models
            flask_app.config["MODEL_CACHE"].clear()
        except (ValueError, FileNotFoundError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": f"Training failed: {exc}"}), 500

        return (
            jsonify(
                {
                    "status": "trained",
                    "test": use_test,
                    "model_version": meta["model_version"],
                    "countries": meta["countries"],
                    "selected_by_country": meta["selected_by_country"],
                    "data_date_range": meta["data_date_range"],
                    "runtime_sec": meta["runtime_sec"],
                }
            ),
            200,
        )

    @flask_app.route("/predict", methods=["POST"])
    def predict_endpoint() -> tuple[Response, int]:
        if not request.data:
            return jsonify({"error": "Request body is empty. Expected JSON with 'country' and 'date'."}), 400

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON body. Expected JSON object with 'country' and 'date'."}), 400

        country = payload.get("country")
        date_str = payload.get("date")
        if not country or not isinstance(country, str):
            return jsonify({"error": "Missing or invalid 'country' field."}), 400
        if not date_str or not isinstance(date_str, str):
            return jsonify({"error": "Missing or invalid 'date' field (expected 'YYYY-MM-DD')."}), 400

        use_test = bool(payload.get("test", flask_app.config["TEST_MODE"]))

        try:
            all_data, all_models = _get_loaded_models(use_test=use_test)
            result = model_predict(
                country=country,
                date_str=date_str,
                all_models=all_models,
                all_data=all_data,
                test=use_test,
                model_dir=flask_app.config["MODEL_DIR"],
                log_dir=flask_app.config["LOG_DIR"],
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": f"Prediction failed: {exc}"}), 500

        return jsonify(result), 200

    @flask_app.route("/logs/<path:filename>", methods=["GET"])
    def logs_endpoint(filename: str) -> tuple[Response, int]:
        try:
            safe_path = resolve_safe_log_path(
                filename=filename,
                log_dir=flask_app.config["LOG_DIR"],
            )
        except ValueError as exc:
            return (
                jsonify(
                    {
                        "error": str(exc),
                        "allowed_files": sorted(ALLOWED_LOG_FILES),
                    }
                ),
                400,
            )

        if not safe_path.is_file():
            return jsonify({"error": f"Log file '{filename}' does not exist yet."}), 404

        content = safe_path.read_text(encoding="utf-8")
        return Response(content, status=200, mimetype="text/plain; charset=utf-8"), 200

    return flask_app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=False)
