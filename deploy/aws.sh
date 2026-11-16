#!/usr/bin/env bash
# The demo on AWS, step by step (deploy/README.md). Run from anywhere:
#   deploy/aws.sh plan      what Terraform would create (nothing is created)
#   deploy/aws.sh apply     create it (the service starts stopped)
#   deploy/aws.sh push      build the image (UI included) and push it to ECR
#   deploy/aws.sh db        run `db.py bootstrap` then `db.py migrate` as one-off tasks
#   deploy/aws.sh start     run one task of the service and print its address
#   deploy/aws.sh url       print the address again
#   deploy/aws.sh logs      follow the service's logs
#   deploy/aws.sh destroy   remove everything
# Secrets come from .env and go to Terraform as TF_VAR_* variables; nothing is printed.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TF="$ROOT/deploy/terraform"
export AWS_REGION="${AWS_REGION:-us-east-2}"

tf() { terraform -chdir="$TF" "$@"; }
out() { tf output -raw "$1"; }

terraform_vars() {
  # Only the two keys Terraform needs, read without echoing them.
  DUFFEL_ACCESS_TOKEN="$(grep -E '^DUFFEL_ACCESS_TOKEN=' "$ROOT/.env" | cut -d= -f2- || true)"
  TYPESAFE_API_KEY="$(grep -E '^TYPESAFE_API_KEY=' "$ROOT/.env" | cut -d= -f2- || true)"
  [ -n "$DUFFEL_ACCESS_TOKEN" ] || { echo "DUFFEL_ACCESS_TOKEN is not set in .env" >&2; exit 2; }
  export TF_VAR_duffel_access_token="$DUFFEL_ACCESS_TOKEN" TF_VAR_typesafe_api_key="$TYPESAFE_API_KEY"
  # The one address allowed in: this machine's public IP. Run plan/apply again if it changes.
  export TF_VAR_allowed_cidr="$(curl -fsS https://checkip.amazonaws.com | tr -d '[:space:]')/32"
  echo "allowed in: $TF_VAR_allowed_cidr"
}

run_once() { # run the db-admin task with a command, wait, and fail if it failed
  local command="$1"
  local task
  task="$(aws ecs run-task --cluster "$(out cluster)" --task-definition "$(out db_admin_task)" --launch-type FARGATE \
    --network-configuration "awsvpcConfiguration={subnets=[$(out subnets)],securityGroups=[$(out api_security_group)],assignPublicIp=ENABLED}" \
    --overrides "{\"containerOverrides\":[{\"name\":\"db-admin\",\"command\":[\"python\",\"db.py\",\"$command\"]}]}" \
    --query 'tasks[0].taskArn' --output text)"
  echo "db.py $command: $task"
  aws ecs wait tasks-stopped --cluster "$(out cluster)" --tasks "$task"
  local code
  code="$(aws ecs describe-tasks --cluster "$(out cluster)" --tasks "$task" --query 'tasks[0].containers[0].exitCode' --output text)"
  aws logs tail travelagent-api --since 15m --log-stream-name-prefix "ecs/db-admin/${task##*/}" --format short || true
  [ "$code" = "0" ] || { echo "db.py $command exited $code" >&2; exit 1; }
}

address() {
  local task eni ip
  task="$(aws ecs list-tasks --cluster "$(out cluster)" --service-name "$(out service)" --desired-status RUNNING --query 'taskArns[0]' --output text)"
  [ "$task" != "None" ] || { echo "no task is running (deploy/aws.sh start)" >&2; exit 1; }
  eni="$(aws ecs describe-tasks --cluster "$(out cluster)" --tasks "$task" \
    --query "tasks[0].attachments[0].details[?name=='networkInterfaceId'].value" --output text)"
  ip="$(aws ec2 describe-network-interfaces --network-interface-ids "$eni" --query 'NetworkInterfaces[0].Association.PublicIp' --output text)"
  echo "http://$ip:8080"
}

case "${1:-}" in
  plan) terraform_vars; tf init -input=false >/dev/null; tf plan -input=false ;;
  apply) terraform_vars; tf init -input=false >/dev/null; tf apply "${@:2}" ;; # e.g. apply -auto-approve
  push)
    repo="$(out ecr_repository_url)"
    aws ecr get-login-password | docker login --username AWS --password-stdin "${repo%%/*}"
    docker build --platform linux/arm64 -t "$repo:latest" "$ROOT"
    docker push "$repo:latest"
    ;;
  db) run_once bootstrap; run_once migrate ;;
  start)
    aws ecs update-service --cluster "$(out cluster)" --service "$(out service)" --desired-count 1 --force-new-deployment >/dev/null
    echo "waiting for the service to settle (a few minutes)..."
    aws ecs wait services-stable --cluster "$(out cluster)" --services "$(out service)"
    address
    ;;
  url) address ;;
  logs) aws logs tail travelagent-api --follow --log-stream-name-prefix ecs/api --format short ;;
  destroy) terraform_vars; tf destroy "${@:2}" ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
