# The demo on AWS

The trip service and its UI on ECS Fargate, Postgres on RDS, the model on Bedrock. Built to see
it work, then destroyed. Region us-east-2, every name `travelagent-*`.

```
your browser (one IP) --HTTP:8080--> Fargate task: travelagent-api (the service + the built UI)
                                          |-- RDS Postgres 17: travelagent-db (verify-full TLS)
                                          |-- Secrets Manager: travelagent-app
                                          |-- Bedrock (task role), Duffel, TypeSafe
```

## Steps
```
deploy/aws.sh plan      # what would be created; nothing is
deploy/aws.sh apply     # about 10 minutes, mostly RDS; the service starts stopped
deploy/aws.sh push      # build the image (UI included) for ARM64 and push it
deploy/aws.sh db        # db.py bootstrap, then db.py migrate, as one-off tasks
deploy/aws.sh start     # one task; prints http://<ip>:8080
deploy/aws.sh destroy   # everything, including the images and the secret
```
After a code change: `push`, then `start` again (and `db` if there is a new migration).
`deploy/aws.sh logs` follows the service's logs.

## What it costs
Roughly: RDS db.t4g.micro about $0.02 an hour, the task (0.5 vCPU, 1 GB, ARM64) about $0.03 an
hour, a public IPv4 address $0.005 an hour, and Bedrock per request. A few dollars for a day.
Nothing is free while it exists, so destroy it.

## Shortcuts (demo only)
- Plain HTTP to the task's public IP: no load balancer, no TLS. Only your IP gets in
  (`allowed_cidr`, this machine's public IP at `plan`/`apply` time; run `apply` again if it changes).
- Demo sign-in (`DEMO_SIGN_IN=on`, `api.py`): anyone who reaches the service can sign in as any
  seed worker. Real fix: OIDC with Workday.
- Local Terraform state, which holds the generated passwords (gitignored). Real fix: S3 backend.
- No backups, no deletion protection, one task, one secret for every value (each container is
  given only the keys it names).
- The task's address changes on every `start`.

## GitHub Actions
- `.github/workflows/ci.yml` runs on every push and pull request: Python tests, then the web build, lint and tests.
- `.github/workflows/deploy.yml` runs CI, builds the ARM64 image, pushes it to ECR (`:<sha>` and `:latest`) and rolls the ECS service. It runs on a push to `master` when the repo variable `DEPLOY_ENABLED` is `true`, or by hand ("Run workflow").
- AWS access is GitHub OIDC (`deploy/terraform/github.tf`): the role `travelagent-github-deploy` can be assumed only by this repo's `master` branch, and may only push to the one ECR repository and roll the one service. No AWS keys are stored in GitHub; the role ARN is the repo variable `AWS_DEPLOY_ROLE_ARN`.
- Migrations stay manual (`deploy/aws.sh db`). Before `destroy`, set `DEPLOY_ENABLED` to `false` (`gh variable set DEPLOY_ENABLED --body false`) so pushes to `master` stop trying to deploy.
