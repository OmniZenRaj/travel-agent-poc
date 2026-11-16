variable "region" {
  type    = string
  default = "us-east-2"
}

variable "allowed_cidr" {
  description = "The one address allowed to reach the service, as a /32 (deploy/aws.sh fills in this machine's public IP)"
  type        = string
  validation {
    condition     = can(cidrhost(var.allowed_cidr, 0)) && endswith(var.allowed_cidr, "/32")
    error_message = "allowed_cidr must be a single address, a.b.c.d/32."
  }
}

variable "duffel_access_token" {
  description = "Duffel test-mode token (from .env)"
  type        = string
  sensitive   = true
}

variable "typesafe_api_key" {
  description = "TypeSafe key for the verifier's judge (from .env); empty means the judge reports not run"
  type        = string
  sensitive   = true
  default     = ""
}
