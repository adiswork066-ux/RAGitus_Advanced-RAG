data "aws_vpc" "default" {
  default = true
}

data "aws_ami" "ubuntu_24_04" {
  most_recent = true
  owners      = ["099720109477"] # Canonical

  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

resource "aws_security_group" "ragitus_web" {
  name        = "ragitus-web-sg"
  description = "Allow HTTP (ACME redirect) and HTTPS only; no SSH port 22 exposed"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "HTTP for Let's Encrypt TLS challenge and HTTPS redirect"
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    description = "HTTPS traffic to Caddy reverse proxy"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    description = "Outbound HTTPS for ECR pulls, SSM, Groq/OpenRouter APIs, Let's Encrypt, and DuckDNS"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    #trivy:ignore:AVD-AWS-0104 Outbound 443 required for dynamic CDN APIs (Groq, OpenRouter, Let's Encrypt, DuckDNS)
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    description = "Outbound HTTP for Ubuntu apt package updates"
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    #trivy:ignore:AVD-AWS-0104 Outbound 80 required for Ubuntu apt security mirrors
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    description = "Outbound DNS resolution"
    from_port   = 53
    to_port     = 53
    protocol    = "udp"
    #trivy:ignore:AVD-AWS-0104 Outbound UDP 53 required for DNS lookups
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "ragitus_server" {
  ami                         = data.aws_ami.ubuntu_24_04.id
  instance_type               = var.instance_type
  key_name                    = var.key_name != "" ? var.key_name : null
  vpc_security_group_ids      = [aws_security_group.ragitus_web.id]
  iam_instance_profile        = aws_iam_instance_profile.ragitus_ec2.name
  associate_public_ip_address = true
  ebs_optimized               = true
  user_data_replace_on_change = false

  user_data = <<-EOF
              #!/usr/bin/env bash
              set -euo pipefail
              apt-get update
              apt-get install -y docker.io docker-compose-v2
              snap install aws-cli --classic
              systemctl enable --now docker
              usermod -aG docker ubuntu
              EOF

  credit_specification {
    cpu_credits = "standard"
  }

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required" # Enforce IMDSv2
    http_put_response_hop_limit = 1
  }

  root_block_device {
    volume_size = var.root_volume_size_gb
    volume_type = "gp3"
    encrypted   = true
  }

  tags = {
    Name = "ragitus-server"
  }
}
