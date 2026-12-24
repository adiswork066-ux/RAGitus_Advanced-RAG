output "ecr_repository_url" {
  description = "Private Amazon ECR repository URL"
  value       = aws_ecr_repository.ragitus.repository_url
}

output "s3_backup_bucket" {
  description = "Private encrypted S3 bucket for backups"
  value       = aws_s3_bucket.backups.bucket
}

output "ec2_instance_id" {
  description = "EC2 instance ID for AWS SSM deployment"
  value       = aws_instance.ragitus_server.id
}

output "ec2_public_ip" {
  description = "Public IPv4 address of RAGitus server"
  value       = aws_instance.ragitus_server.public_ip
}

output "iam_role_arn" {
  description = "Least-privilege IAM role ARN attached to EC2"
  value       = aws_iam_role.ragitus_ec2.arn
}
