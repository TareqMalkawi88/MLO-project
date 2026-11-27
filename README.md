# Breast Cancer Classification API (MLOps)

FastAPI inference service serving `ml/artifacts/model.joblib` with Kubernetes manifests in `k8s/`.

## Endpoints
- `GET /health` — Health check
- `POST /predict` — Breast cancer classification inference
- `GET /docs` — Interactive OpenAPI docs

## Minikube Deployment
```bash
minikube image build -t mlo-project:local .
kubectl apply -f k8s/
kubectl set image deployment/breast-cancer-api api=docker.io/library/mlo-project:local
kubectl patch deployment breast-cancer-api -p '{"spec":{"template":{"spec":{"containers":[{"name":"api","imagePullPolicy":"IfNotPresent"}]}}}}'
kubectl get pods
kubectl port-forward svc/breast-cancer-api-svc 8000:80
```
