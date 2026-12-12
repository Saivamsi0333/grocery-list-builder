#!/usr/bin/env bash
# Delete every stack (reverse order) so nothing keeps billing.
# Usage: ./infra/teardown.sh [project-name] [region]
set -euo pipefail
PROJECT="${1:-grocery}"
REGION="${2:-${AWS_REGION:-us-east-1}}"

for stack in "$PROJECT-compute" "$PROJECT-database" "$PROJECT-network"; do
  echo ">>> Deleting $stack"
  aws cloudformation delete-stack --region "$REGION" --stack-name "$stack"
  aws cloudformation wait stack-delete-complete --region "$REGION" --stack-name "$stack"
done
echo "All stacks deleted. Secrets are scheduled for deletion (7-30 day recovery window)."
