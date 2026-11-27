# Operations Runbook

## Check Pods & Logs
```bash
kubectl get pods -l app=breast-cancer-api
kubectl logs -l app=breast-cancer-api --tail=50
kubectl get events --sort-by=.lastTimestamp | tail -n 15
```

## Local Image Build (When GHCR Returns 401/403)
```bash
minikube image build -t mlo-project:local .
kubectl set image deployment/breast-cancer-api api=docker.io/library/mlo-project:local
kubectl patch deployment breast-cancer-api -p '{"spec":{"template":{"spec":{"containers":[{"name":"api","imagePullPolicy":"IfNotPresent"}]}}}}'
```

## Rollout Restart
```bash
kubectl rollout restart deployment/breast-cancer-api
```
