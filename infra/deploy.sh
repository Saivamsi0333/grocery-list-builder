#!/usr/bin/env bash
# Deploy (or update) all three CloudFormation stacks in order.
# Usage: ./infra/deploy.sh [project-name] [region]
set -euo pipefail
PROJECT="${1:-grocery}"
REGION="${2:-${AWS_REGION:-us-east-1}}"
DIR="$(cd "$(dirname "$0")/cloudformation" && pwd)"

deploy() {
  local stack="$1" file="$2"; shift 2
  echo ">>> Deploying $stack"
  aws cloudformation deploy --region "$REGION" \
    --stack-name "$stack" --template-file "$DIR/$file" \
    --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset \
    --parameter-overrides ProjectName="$PROJECT" "$@"
}

deploy "$PROJECT-network"  01-network.yaml
deploy "$PROJECT-database" 02-database.yaml
deploy "$PROJECT-compute"  03-compute.yaml

aws cloudformation describe-stacks --region "$REGION" --stack-name "$PROJECT-compute" \
  --query "Stacks[0].Outputs" --output table
