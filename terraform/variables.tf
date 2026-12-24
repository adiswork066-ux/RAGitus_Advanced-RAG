variable "aws_region" {
  description = "AWS region for RAGitus infrastructure"
  type        = string
  default     = "ap-south-1"
}

variable "ecr_repository_name" {
  description = "Private Amazon ECR repository name"
  type        = string
  default     = "ragitus"
}

variable "backup_bucket_name" {
  description = "Globally unique S3 bucket name for encrypted RAGitus backups"
  type        = string
  default     = "ragitus-backup-example-2026"
}

variable "instance_type" {
  description = "EC2 instance size for RAGitus Docker Compose host"
  type        = string
  default     = "t3.small"
}

variable "key_name" {
  description = "Optional EC2 SSH key pair name (empty by default; access uses AWS SSM Session Manager)"
  type        = string
  default     = ""
}

variable "root_volume_size_gb" {
  description = "Root gp3 EBS disk size in GiB"
  type        = number
  default     = 20
}
