# The trip service on AWS, for a demo that is destroyed after use (deploy/README.md).
# One Fargate task with a public IP in the default VPC, reachable from one IP address only;
# Postgres on RDS, reachable from that task only; secrets in Secrets Manager; the model on Bedrock
# through the task's role. Every name starts with travelagent-.
#
# SHORTCUT: plain HTTP to the task's public IP, no load balancer, no TLS. Acceptable only because
# ingress is one IP address (allowed_cidr), the data is seed data, and the stack is destroyed the
# same day. Real fix: a load balancer with an ACM certificate on a domain.
# SHORTCUT: local Terraform state, which holds the generated passwords. Real fix: an S3 backend
# with encryption and locking.

terraform {
  required_version = ">= 1.10"
  required_providers {
    aws    = { source = "hashicorp/aws", version = "~> 6.0" }
    random = { source = "hashicorp/random", version = "~> 3.6" }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { Project = "travelagent" }
  }
}

data "aws_caller_identity" "me" {}

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
  filter {
    name   = "default-for-az"
    values = ["true"]
  }
}

# ------------------------------------------------------------ image and logs
resource "aws_ecr_repository" "api" {
  name         = "travelagent-api"
  force_delete = true # destroy removes the images too
}

resource "aws_cloudwatch_log_group" "api" {
  name              = "travelagent-api"
  retention_in_days = 7
}

# ------------------------------------------------------------ network
resource "aws_security_group" "api" {
  name        = "travelagent-api"
  description = "The trip service: port 8080 from one IP address"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "The demo browser, one IP address"
    from_port   = 8080
    to_port     = 8080
    protocol    = "tcp"
    cidr_blocks = [var.allowed_cidr]
  }
  egress {
    description = "ECR, Secrets Manager, Bedrock, Duffel, TypeSafe, RDS"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_security_group" "db" {
  name        = "travelagent-db"
  description = "Postgres: from the trip service only"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description     = "The trip service and its one-off database tasks"
    from_port       = 5432
    to_port         = 5432
    protocol        = "tcp"
    security_groups = [aws_security_group.api.id]
  }
}

# ------------------------------------------------------------ database
resource "random_password" "master" {
  length  = 32
  special = false # they go into URLs unescaped
}

resource "random_password" "owner" {
  length  = 32
  special = false
}

resource "random_password" "app" {
  length  = 32
  special = false
}

resource "random_password" "auth_token_secret" {
  length  = 48
  special = false
}

resource "aws_db_subnet_group" "db" {
  name       = "travelagent-db"
  subnet_ids = data.aws_subnets.default.ids
}

resource "aws_db_instance" "db" {
  identifier             = "travelagent-db"
  engine                 = "postgres"
  engine_version         = "17"
  instance_class         = "db.t4g.micro"
  allocated_storage      = 20
  storage_type           = "gp3"
  storage_encrypted      = true
  db_name                = "travelagent"
  username               = "travelagent_master"
  password               = random_password.master.result
  db_subnet_group_name   = aws_db_subnet_group.db.name
  vpc_security_group_ids = [aws_security_group.db.id]
  publicly_accessible    = false
  # A demo: nothing to keep, and destroy must not stop on a snapshot or a protection flag.
  backup_retention_period = 0
  skip_final_snapshot     = true
  deletion_protection     = false
  apply_immediately       = true
}

locals {
  # verify-full: the certificate is checked against the RDS authorities the image ships
  # (Dockerfile, /app/rds-ca.pem), and that it is for this host. db.checked_url requires it.
  db_at = "${aws_db_instance.db.address}:${aws_db_instance.db.port}/travelagent?sslmode=verify-full&sslrootcert=/app/rds-ca.pem"
  app_secret = {
    DATABASE_MASTER_URL     = "postgresql://travelagent_master:${random_password.master.result}@${local.db_at}"
    DATABASE_OWNER_URL      = "postgresql://travelagent_owner:${random_password.owner.result}@${local.db_at}"
    DATABASE_URL            = "postgresql://travelagent_app:${random_password.app.result}@${local.db_at}"
    DATABASE_OWNER_PASSWORD = random_password.owner.result
    DATABASE_APP_PASSWORD   = random_password.app.result
    AUTH_TOKEN_SECRET       = random_password.auth_token_secret.result
    DUFFEL_ACCESS_TOKEN     = var.duffel_access_token
    TYPESAFE_API_KEY        = var.typesafe_api_key
  }
}

# ------------------------------------------------------------ secrets
# One secret with every value. A container is given only the keys it names (valueFrom ...:KEY::),
# so the service never sees the master or owner URL.
resource "aws_secretsmanager_secret" "app" {
  name                    = "travelagent-app"
  recovery_window_in_days = 0 # deleted at once on destroy, so the name can be reused
}

resource "aws_secretsmanager_secret_version" "app" {
  secret_id     = aws_secretsmanager_secret.app.id
  secret_string = jsonencode(local.app_secret)
}

# ------------------------------------------------------------ roles
data "aws_iam_policy_document" "ecs_tasks_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

# What ECS itself uses to start a task: pull the image, write logs, read the secret.
resource "aws_iam_role" "execution" {
  name               = "travelagent-ecs-execution"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_assume.json
}

resource "aws_iam_role_policy_attachment" "execution" {
  role       = aws_iam_role.execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

resource "aws_iam_role_policy" "execution_secret" {
  name = "travelagent-read-app-secret"
  role = aws_iam_role.execution.id
  policy = jsonencode({
    Version   = "2012-10-17"
    Statement = [{ Effect = "Allow", Action = "secretsmanager:GetSecretValue", Resource = aws_secretsmanager_secret.app.arn }]
  })
}

# What the service's code may do: call models on Bedrock, and nothing else.
resource "aws_iam_role" "api_task" {
  name               = "travelagent-api-task"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_assume.json
}

resource "aws_iam_role_policy" "api_bedrock" {
  name = "travelagent-bedrock-invoke"
  role = aws_iam_role.api_task.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
      # A cross-region inference profile (us.*) routes to a foundation model in another US region.
      Resource = [
        "arn:aws:bedrock:*::foundation-model/*",
        "arn:aws:bedrock:*:${data.aws_caller_identity.me.account_id}:inference-profile/*",
      ]
    }]
  })
}

# ------------------------------------------------------------ the service
resource "aws_ecs_cluster" "main" {
  name = "travelagent"
}

locals {
  image  = "${aws_ecr_repository.api.repository_url}:latest"
  secret = aws_secretsmanager_secret.app.arn
  logs = {
    logDriver = "awslogs"
    options = {
      awslogs-group         = aws_cloudwatch_log_group.api.name
      awslogs-region        = var.region
      awslogs-stream-prefix = "ecs"
    }
  }
  # Built on an Apple-silicon Mac: ARM64 needs no cross-build, and Graviton costs less.
  platform = { operatingSystemFamily = "LINUX", cpuArchitecture = "ARM64" }
}

resource "aws_ecs_task_definition" "api" {
  family                   = "travelagent-api"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 512
  memory                   = 1024
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.api_task.arn
  runtime_platform {
    operating_system_family = local.platform.operatingSystemFamily
    cpu_architecture        = local.platform.cpuArchitecture
  }
  container_definitions = jsonencode([{
    name         = "api"
    image        = local.image
    essential    = true
    portMappings = [{ containerPort = 8080, protocol = "tcp" }]
    environment = [
      { name = "DEMO_SIGN_IN", value = "on" },
      { name = "UI_DIST", value = "/app/web-dist" },
      { name = "LANGSMITH_TRACING", value = "false" },
    ]
    secrets = [for key in ["DATABASE_URL", "AUTH_TOKEN_SECRET", "DUFFEL_ACCESS_TOKEN", "TYPESAFE_API_KEY"] :
      { name = key, valueFrom = "${local.secret}:${key}::" }
    ]
    logConfiguration = local.logs
  }])
}

# The one-off database steps, same image: run with the command `python db.py bootstrap` or
# `python db.py migrate` (deploy/aws.sh db).
resource "aws_ecs_task_definition" "db_admin" {
  family                   = "travelagent-db-admin"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 256
  memory                   = 512
  execution_role_arn       = aws_iam_role.execution.arn
  runtime_platform {
    operating_system_family = local.platform.operatingSystemFamily
    cpu_architecture        = local.platform.cpuArchitecture
  }
  container_definitions = jsonencode([{
    name      = "db-admin"
    image     = local.image
    essential = true
    command   = ["python", "db.py", "status"]
    secrets = [for key in ["DATABASE_MASTER_URL", "DATABASE_OWNER_URL", "DATABASE_OWNER_PASSWORD", "DATABASE_APP_PASSWORD"] :
      { name = key, valueFrom = "${local.secret}:${key}::" }
    ]
    logConfiguration = local.logs
  }])
}

resource "aws_ecs_service" "api" {
  name            = "travelagent-api"
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.api.arn
  launch_type     = "FARGATE"
  # Created stopped: the image is pushed and the database set up first, then deploy/aws.sh start
  # sets it to 1. Terraform leaves the count alone after that.
  desired_count = 0
  # One task at a time: a new deployment stops the old task before starting the new one.
  deployment_minimum_healthy_percent = 0
  deployment_maximum_percent         = 100
  network_configuration {
    subnets          = data.aws_subnets.default.ids
    security_groups  = [aws_security_group.api.id]
    assign_public_ip = true # no NAT gateway: the task reaches ECR and the internet itself
  }
  lifecycle {
    ignore_changes = [desired_count]
  }
}
