# Architecture

```
Client (curl / Swagger) -> localhost:8000 -> kubectl port-forward -> svc/breast-cancer-api-svc (:80) -> deployment/breast-cancer-api -> Pods (:8000, FastAPI + ml/artifacts/model.joblib)
```

- **Image:** Built via `Dockerfile` (`backend/` + `ml/artifacts/model.joblib`).
- **Deployment (`k8s/deployment.yaml`):** Runs API pods on port `8000` with `/health` probes.
- **Service (`k8s/service.yaml`):** Exposes port `80` targeting pod port `8000`.
