# `terraform test`: a dry run against an imitation of Azure, so it needs no account.

mock_provider "azurerm" {
  mock_resource "azurerm_container_app_environment" {
    defaults = {
      id = "/subscriptions/00000000-0000-0000-0000-000000000000/resourceGroups/demand-forecasting/providers/Microsoft.App/managedEnvironments/demand-forecasting"
    }
  }
  mock_resource "azurerm_container_app" {
    defaults = { ingress = { fqdn = "api.example" } }
  }
}

run "small_container_that_can_sleep" {
  assert {
    condition     = azurerm_container_app.api.template[0].min_replicas == 0
    error_message = "The container must stop when nobody calls it"
  }
  assert {
    condition     = output.url == "https://api.example/docs"
    error_message = "The output should lead to the API docs"
  }
}
