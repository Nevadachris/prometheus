"""FastAPI server and API routes."""

from prometheus.api.server import create_app, PrometheusApp

__all__ = ["create_app", "PrometheusApp"]
