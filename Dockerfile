# ─────────────────────────────────────────────────────────────
# ASCOE — Docker image for AWS Lambda
#
# Uses the official AWS Lambda Python base image which includes
# the Lambda Runtime Interface Client (RIC).
#
# Build:
#   docker build -t ascoe-lambda .
#
# Test locally with RIE:
#   docker run -p 9000:8080 ascoe-lambda
#   curl -X POST "http://localhost:9000/2015-03-31/functions/function/invocations" \
#        -d '{"Records":[{"s3":{"bucket":{"name":"test"},"object":{"key":"data/forecasts.csv"}}}]}'
# ─────────────────────────────────────────────────────────────

FROM public.ecr.aws/lambda/python:3.11 AS builder

# Install build dependencies for numpy/scipy wheels
RUN dnf install -y gcc gcc-c++ && dnf clean all

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ─────────────────────────────────────────────────────────────
# Final stage — slim runtime image
# ─────────────────────────────────────────────────────────────
FROM public.ecr.aws/lambda/python:3.11

# Copy installed packages from builder
COPY --from=builder /var/lang/lib/python3.11/site-packages \
     /var/lang/lib/python3.11/site-packages

# Copy application code
COPY src/ ${LAMBDA_TASK_ROOT}/src/

# Lambda looks for module.handler — our handler is src.lambda_handler.lambda_handler
CMD ["src.lambda_handler.lambda_handler"]
