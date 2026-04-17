#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# ASCOE — Deployment Script
#
# Builds the Docker image, pushes to ECR, and deploys the
# CloudFormation stack.
#
# Prerequisites:
#   - AWS CLI v2 configured with appropriate credentials
#   - Docker running
#
# Usage:
#   ./deploy/deploy.sh [STACK_NAME] [AWS_REGION]
# ─────────────────────────────────────────────────────────────
set -euo pipefail

STACK_NAME="${1:-ascoe-stack}"
REGION="${2:-us-east-1}"
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
ECR_REPO="ascoe-lambda"
IMAGE_TAG="latest"
ECR_URI="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com/${ECR_REPO}"

echo "═══════════════════════════════════════════════════"
echo "  ASCOE Deployment"
echo "  Stack:   ${STACK_NAME}"
echo "  Region:  ${REGION}"
echo "  Account: ${ACCOUNT_ID}"
echo "═══════════════════════════════════════════════════"

# ─────────────────────────────────────────────────────────────
# 1. Create ECR repository (idempotent)
# ─────────────────────────────────────────────────────────────
echo ""
echo "▸ Step 1/4: Creating ECR repository..."
aws ecr describe-repositories --repository-names "${ECR_REPO}" --region "${REGION}" 2>/dev/null \
  || aws ecr create-repository \
       --repository-name "${ECR_REPO}" \
       --region "${REGION}" \
       --image-scanning-configuration scanOnPush=true

# ─────────────────────────────────────────────────────────────
# 2. Build Docker image
# ─────────────────────────────────────────────────────────────
echo ""
echo "▸ Step 2/4: Building Docker image..."
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"

docker build -t "${ECR_REPO}:${IMAGE_TAG}" "${PROJECT_ROOT}"

# ─────────────────────────────────────────────────────────────
# 3. Push to ECR
# ─────────────────────────────────────────────────────────────
echo ""
echo "▸ Step 3/4: Pushing to ECR..."
aws ecr get-login-password --region "${REGION}" \
  | docker login --username AWS --password-stdin "${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com"

docker tag "${ECR_REPO}:${IMAGE_TAG}" "${ECR_URI}:${IMAGE_TAG}"
docker push "${ECR_URI}:${IMAGE_TAG}"

# ─────────────────────────────────────────────────────────────
# 4. Deploy CloudFormation stack
# ─────────────────────────────────────────────────────────────
echo ""
echo "▸ Step 4/4: Deploying CloudFormation stack..."
aws cloudformation deploy \
  --template-file "${SCRIPT_DIR}/cloudformation.yaml" \
  --stack-name "${STACK_NAME}" \
  --region "${REGION}" \
  --capabilities CAPABILITY_NAMED_IAM \
  --parameter-overrides \
      "ECRImageUri=${ECR_URI}:${IMAGE_TAG}" \
      "ProvisionedConcurrentExecutions=2" \
      "LambdaMemoryMB=3008" \
  --no-fail-on-empty-changeset

echo ""
echo "═══════════════════════════════════════════════════"
echo "  ✅ Deployment complete!"
echo ""
echo "  Stack outputs:"
aws cloudformation describe-stacks \
  --stack-name "${STACK_NAME}" \
  --region "${REGION}" \
  --query "Stacks[0].Outputs" \
  --output table
echo "═══════════════════════════════════════════════════"
