# The API on Azure Container Apps: one small container that sleeps while nobody calls it.
#
#   az login
#   export ARM_SUBSCRIPTION_ID=$(az account show --query id --output tsv)
#   terraform init && terraform apply
#
# `terraform destroy` removes everything.

terraform {
  required_version = ">= 1.9"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 5.0"
    }
  }
}

provider "azurerm" {
  features {}
}

variable "image" {
  description = "Public image with the API and its plan"
  type        = string
  default     = "ghcr.io/miikoolaj/demand-forecasting:latest"
}

variable "region" {
  type    = string
  default = "polandcentral"
}

resource "azurerm_resource_group" "api" {
  name     = "demand-forecasting"
  location = var.region
}

resource "azurerm_container_app_environment" "api" {
  name                = "demand-forecasting"
  location            = azurerm_resource_group.api.location
  resource_group_name = azurerm_resource_group.api.name
}

resource "azurerm_container_app" "api" {
  name                         = "demand-forecasting"
  resource_group_name          = azurerm_resource_group.api.name
  container_app_environment_id = azurerm_container_app_environment.api.id
  revision_mode                = "Single"

  template {
    min_replicas = 0 # no calls, no container, no cost
    max_replicas = 1 # a demo should not grow into a bill

    container {
      name   = "api"
      image  = var.image
      cpu    = 0.25
      memory = "0.5Gi"

      startup_probe {
        transport = "HTTP"
        port      = 8000
        path      = "/health"
      }
    }
  }

  ingress {
    external_enabled = true
    target_port      = 8000
    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }
}

output "url" {
  value = "https://${azurerm_container_app.api.ingress[0].fqdn}/docs"
}
