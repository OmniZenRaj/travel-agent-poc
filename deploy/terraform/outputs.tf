# Read by deploy/aws.sh.
output "ecr_repository_url" { value = aws_ecr_repository.api.repository_url }
output "cluster" { value = aws_ecs_cluster.main.name }
output "service" { value = aws_ecs_service.api.name }
output "db_admin_task" { value = aws_ecs_task_definition.db_admin.family }
output "subnets" { value = join(",", data.aws_subnets.default.ids) }
output "api_security_group" { value = aws_security_group.api.id }
